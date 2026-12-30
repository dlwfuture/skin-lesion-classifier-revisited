"""Finds photos of the same lesion: a pretrained network proposes, geometry decides."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

# all 42 pairs from 6 to 17 or newly mirrored were checked by eye: from 8 up they show the same lesion,
# at 6 two of five only share a ruler. A wrong pair costs a training image, a missed one leaks.
MIN_MATCHES = 6
MIN_SIMILARITY = 0.5
MIRROR_SIMILARITY = 0.75


@torch.no_grad()
def similarity(images, device, pretrained=True):
    """Highest similarity over the 8 flips and quarter turns, ignoring colour."""
    from .models import build

    net = build("convnext_tiny", pretrained).to(device).eval()
    views = []
    for k in range(8):
        out = []
        for i in range(0, len(images), 128):
            x = images[i:i + 128].to(device).float().mean(1, keepdim=True)
            x = (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 1e-2)
            x = torch.rot90(x.flip(-1) if k > 3 else x, k % 4, (-2, -1)).expand(-1, 3, -1, -1).contiguous()
            with torch.autocast(device, enabled=device == "cuda"):
                out.append(net.avgpool(net.features(x)).flatten(1).float())
        views.append(torch.cat(out))
    center = views[0].mean(0)
    views = [torch.nn.functional.normalize(v - center, dim=1) for v in views]
    best = torch.stack([v @ views[0].T for v in views]).amax(0).cpu().numpy()
    return np.maximum(best, best.T)


def keypoints(path, mirror=False):
    gray = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (224, 224))
    gray = cv2.createCLAHE(3, (8, 8)).apply(gray[:, ::-1].copy() if mirror else gray)
    y, x = np.mgrid[:224, :224]
    # the round frame of the dermatoscope would match between any two photos
    mask = ((y - 112) ** 2 + (x - 112) ** 2 < 104**2).astype(np.uint8) * 255
    points, features = cv2.SIFT_create(600, contrastThreshold=0.02).detectAndCompute(gray, mask)
    return np.float32([p.pt for p in points]).reshape(-1, 2), features


def matches(a, b):
    """Number of distinct details that fit one rotation, scale and shift."""
    (pa, fa), (pb, fb) = a, b
    if len(pa) < 4 or len(pb) < 4:
        return 0
    found = [m[0] for m in cv2.BFMatcher().knnMatch(fa, fb, k=2)
             if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(found) < 4:
        return 0
    source = pa[[m.queryIdx for m in found]]
    target = pb[[m.trainIdx for m in found]]
    model, inliers = cv2.estimateAffinePartial2D(source, target, ransacReprojThreshold=4)
    return 0 if model is None else len(np.unique(target[inliers.ravel() > 0].round(), axis=0))


def verify(items, candidates, similarities):
    """Returns the match count of each candidate pair."""
    with ThreadPoolExecutor(12) as pool:
        ids = sorted({i for pair in candidates for i in pair})
        plain = dict(zip(ids, pool.map(lambda i: keypoints(items[i].path), ids)))
        mirrored = dict(zip(ids, pool.map(lambda i: keypoints(items[i].path, True), ids)))

        def check(entry):
            (a, b), value = entry
            count = matches(plain[a], plain[b])
            if count < MIN_MATCHES and value > MIRROR_SIMILARITY:
                count = max(count, matches(plain[a], mirrored[b]))
            return count

        return list(pool.map(check, zip(candidates, similarities), chunksize=64))


def same_lesion_pairs(items, images, device, pretrained=True):
    values = np.triu(similarity(images, device, pretrained), 1)
    candidates = [tuple(map(int, p)) for p in np.argwhere(values > MIN_SIMILARITY)]
    similarities = [float(values[p]) for p in candidates]
    counts = verify(items, candidates, similarities)
    return [{"a": a, "b": b, "matches": n, "similarity": round(s, 4)}
            for (a, b), n, s in zip(candidates, counts, similarities) if n >= MIN_MATCHES]
