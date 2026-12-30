import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import CLASSES, IMAGE_SIZE


@dataclass(frozen=True)
class Item:
    path: Path
    label: int
    split: str

    @property
    def name(self):
        return f"{self.split}/{CLASSES[self.label]}/{self.path.name}"


def scan(root):
    items = []
    for split in ("train", "test"):
        for label, cls in enumerate(CLASSES):
            folder = Path(root) / split / cls
            files = sorted(folder.glob("*.jpg"))
            if not files:
                raise FileNotFoundError(f"no images in {folder}")
            items += [Item(f, label, split) for f in files]
    return items


def pixel_hash(image):
    return hashlib.sha256(np.asarray(image.convert("RGB")).tobytes()).hexdigest()


def dhash(image, size=16):
    gray = np.asarray(image.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    return (gray[:, 1:] > gray[:, :-1]).flatten()


def orientations(image):
    for base in (image, image.transpose(Image.FLIP_LEFT_RIGHT)):
        for angle in (0, 90, 180, 270):
            yield base.rotate(angle, expand=True)


def thumbnail(image, size=32):
    values = np.asarray(image.convert("L").resize((size, size), Image.BOX), dtype=np.float32).flatten()
    values -= values.mean()
    return values / (np.linalg.norm(values) + 1e-6)


def find_pairs(items, max_bits=60, min_correlation=0.97):
    """Pairs of images that look the same, also when rotated or mirrored."""
    exact, base, thumbs, variants, variant_thumbs = [], [], [], [], []
    for item in items:
        with Image.open(item.path) as image:
            image = image.convert("RGB")
            exact.append(pixel_hash(image))
            turned = list(orientations(image))
        variants.append([dhash(t) for t in turned])
        variant_thumbs.append([thumbnail(t) for t in turned])
        base.append(variants[-1][0])
        thumbs.append(variant_thumbs[-1][0])
    base, thumbs = np.stack(base), np.stack(thumbs)
    pairs = []
    for i in range(len(items)):
        rest = slice(i + 1, None)
        if i + 1 == len(items):
            break
        bits = np.stack([(base[rest] != v).sum(1) for v in variants[i]])
        corr = np.stack([thumbs[rest] @ v for v in variant_thumbs[i]])
        hit = (bits <= max_bits) & (corr >= min_correlation)
        for j in np.flatnonzero(hit.any(0)):
            k = int(np.argmin(np.where(hit[:, j], bits[:, j], 999)))
            other = i + 1 + int(j)
            pairs.append({
                "a": i, "b": other, "exact": exact[i] == exact[other],
                "bits": int(bits[k, j]), "correlation": round(float(corr[k, j]), 4),
            })
    return pairs


def groups_from_pairs(count, pairs):
    parent = list(range(count))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        parent[find(p["a"])] = find(p["b"])
    return [find(i) for i in range(count)]


def split_items(items, groups, val_fraction=0.2, seed=2022):
    """Keeps the 2022 test set, drops its lookalikes from training, holds out whole groups."""
    test = [i for i, it in enumerate(items) if it.split == "test"]
    test_groups = {groups[i] for i in test}
    pool = [i for i, it in enumerate(items) if it.split == "train"]
    leaked = [i for i in pool if groups[i] in test_groups]
    clean = defaultdict(list)
    for i in pool:
        if groups[i] not in test_groups:
            clean[groups[i]].append(i)
    rng = random.Random(seed)
    train, val = [], []
    for label in range(len(CLASSES)):
        members = [g for g in clean.values() if items[g[0]].label == label]
        rng.shuffle(members)
        target = round(sum(map(len, members)) * val_fraction)
        taken = 0
        for g in members:
            if taken < target:
                val += g
                taken += len(g)
            else:
                train += g
    return {"train": sorted(train), "val": sorted(val), "test": test, "leaked": leaked}


def load_uint8(items):
    out = torch.empty((len(items), 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.uint8)
    for i, item in enumerate(items):
        with Image.open(item.path) as image:
            image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BOX)
            out[i] = torch.from_numpy(np.array(image)).permute(2, 0, 1)
    return out, torch.tensor([it.label for it in items])
