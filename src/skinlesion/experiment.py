"""Does the network read the lesion or the background?

python -m skinlesion.experiment preview | train | report
Uses training and validation photos only. The test set is never read.
"""
import argparse
import hashlib
import json
import time

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import cli
from .masks import grow, lesion_mask

NETWORK = "efficientnet_b0"
ARMS = ("background", "lesion", "silhouette")
LESION_MARGIN = 8
# wider, so that pigment left around the outline does not pass as background
BACKGROUND_MARGIN = 24
GRAY = 128

# fixed before the first run, see docs/EXPERIMENT_LESION_VS_BACKGROUND.md
SHORTCUT_AUC = 0.80
CHANCE_AUC = 0.60
EQUAL_MARGIN = 0.02


def home():
    return cli.RUNS / "lesion_vs_background"


def make_view(image, mask, arm):
    """What the network is allowed to see in each arm. Everything else is flat gray."""
    if arm == "silhouette":
        return np.where(grow(mask, LESION_MARGIN)[..., None], 255, 0).astype(np.uint8).repeat(3, 2)
    hidden = grow(mask, BACKGROUND_MARGIN) if arm == "background" else ~grow(mask, LESION_MARGIN)
    return np.where(hidden[..., None], GRAY, image).astype(np.uint8)


def photos(part):
    images, labels = cli.load_split(part)
    found = [lesion_mask(i) for i in images.permute(0, 2, 3, 1).numpy()]
    return images, labels, np.stack([m for m, _ in found]), np.array([ok for _, ok in found])


def views(images, masks, arm):
    pixels = images.permute(0, 2, 3, 1).numpy()
    return torch.from_numpy(np.stack([make_view(i, m, arm) for i, m in zip(pixels, masks)])).permute(0, 3, 1, 2).contiguous()


def recipe(args, masks):
    return {"epochs": args.epochs or cli.default_epochs(NETWORK), "pretrained": not args.no_pretrained,
            "masks": hashlib.sha256(np.packbits(masks).tobytes()).hexdigest()[:16],
            "margins": [LESION_MARGIN, BACKGROUND_MARGIN], **cli.current_inputs()}


def preview(args):
    images, labels, masks, _ = photos("val")
    chosen = np.random.default_rng(0).permutation(len(images))[:12]
    sheet = Image.new("RGB", (4 * 152, len(chosen) * 152), "white")
    for row, i in enumerate(chosen):
        pixels = images[i].permute(1, 2, 0).numpy()
        for column, tile in enumerate([pixels, *(make_view(pixels, masks[i], arm) for arm in ARMS)]):
            sheet.paste(Image.fromarray(tile).resize((150, 150)), (column * 152, row * 152))
    home().mkdir(parents=True, exist_ok=True)
    sheet.save(home() / "preview.png")


def train(args):
    x, y, masks, _ = photos("train")
    val_x, val_y, val_masks, _ = photos("val")
    settings = recipe(args, np.concatenate([masks, val_masks]))
    for arm in args.arms:
        train_set, val_set = (views(x, masks, arm), y), (views(val_x, val_masks, arm), val_y)
        for seed in range(args.seeds):
            out = home() / f"{arm}_{seed}"
            if (out / "val.json").exists():
                cli.check_recipe(out, settings)
                continue
            start = time.time()
            net, scaler, history = cli.fit(NETWORK, train_set, val_set, seed, cli.DEVICE, args.epochs,
                                           pretrained=not args.no_pretrained)
            scores = cli.predict(net, scaler, val_set[0], cli.DEVICE, flips=True)
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"net": net.state_dict(), "mean": scaler.mean.cpu(), "std": scaler.std.cpu()}, out / "model.pt")
            np.save(out / "val_scores.npy", scores)
            result = cli.report(val_y.numpy(), scores)
            cli.save(out / "val.json", {"recipe": settings, "history": history, "val": result})
            print(f"{arm} seed={seed} auc={result['auc']:.4f} {time.time() - start:.0f}s", flush=True)
            del net
            torch.cuda.empty_cache()


def same_format(names):
    """True when the file looks like the benign ones, which all share one resolution and JPEG table."""
    out = []
    for name in names:
        with Image.open(cli.DATA / name) as image:
            out.append(image.info.get("dpi") == (72, 72) and list(image.quantization[0][:3]) == [1, 1, 1])
    return np.array(out)


def lesion_groups(names):
    number = {n: i for i, n in enumerate(names)}
    pairs = [{"a": number[p["a"]], "b": number[p["b"]]} for p in cli.load(cli.RUNS / "audit.json")["pairs"]
             if p["a"] in number and p["b"] in number]
    return np.array(cli.groups_from_pairs(len(names), pairs))


def border_scores():
    """A model with no network, which sees only the colours of a 12 pixel frame."""
    def colours(images):
        frame = np.ones((224, 224), bool)
        frame[12:-12, 12:-12] = False
        edge = images.permute(0, 2, 3, 1).numpy()[:, frame] / 255
        return np.concatenate([edge.mean(1), edge.std(1), *np.percentile(edge, [5, 25, 50, 75, 95], axis=1)], 1)

    (x, y), (val_x, _) = cli.load_split("train"), cli.load_split("val")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(colours(x), y.numpy())
    return model.predict_proba(colours(val_x))[:, 1]


def bootstrap(labels, groups, scores, rounds=2000, seed=0):
    """Resamples whole lesions and training seeds. Returns one row of mean AUCs per round."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rows = []
    while len(rows) < rounds:
        chosen = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        if len(np.unique(labels[chosen])) < 2:
            continue
        rows.append([np.mean([roc_auc_score(labels[chosen], s[k][chosen])
                              for k in rng.integers(len(s), size=len(s))]) for s in scores])
    return np.array(rows)


def decide(full, background, lesion):
    if background >= SHORTCUT_AUC:
        return "shortcut"
    if background < CHANCE_AUC and full - lesion <= EQUAL_MARGIN:
        return "lesion explains the result"
    return "inconclusive"


def summarize(labels, groups, scores, rounds=2000):
    names = list(scores)
    draws = bootstrap(labels, groups, list(scores.values()), rounds)
    means = {n: float(np.mean([roc_auc_score(labels, s) for s in scores[n]])) for n in names}
    out = {n: {"auc": means[n], "ci95": np.percentile(draws[:, i], [2.5, 97.5]).tolist()} for i, n in enumerate(names)}
    for i, n in enumerate(names):
        if n != "full":
            gap = draws[:, names.index("full")] - draws[:, i]
            out[n]["full_minus_this"] = {"auc": means["full"] - means[n], "ci95": np.percentile(gap, [2.5, 97.5]).tolist()}
    return out


def missed_at(labels, scores, false_alarms):
    """Malignant photos missed when every model may raise the same number of false alarms."""
    healthy = np.sort(scores[labels == 0])[::-1]
    return int((scores[labels == 1] <= healthy[false_alarms]).sum())


def report(args):
    names = cli.load(cli.RUNS / "split.json")["val"]
    labels = np.array([int("malignant" in n) for n in names])
    folders = {"full": [cli.RUNS / "models" / f"{NETWORK}_{s}" for s in range(args.seeds)],
               **{arm: [home() / f"{arm}_{s}" for s in range(args.seeds)] for arm in ARMS}}
    for arm, paths in folders.items():
        first = cli.load(paths[0] / "val.json")["recipe"]
        for path in paths:
            cli.check_recipe(path, {**first, **cli.current_inputs()})
    recipes = [cli.load(paths[0] / "val.json")["recipe"] for paths in folders.values()]
    if len({(r["epochs"], r["pretrained"]) for r in recipes}) > 1 or len({r.get("masks") for r in recipes[1:]}) > 1:
        raise SystemExit("the arms were trained with different recipes")
    scores = {arm: np.stack([np.load(p / "val_scores.npy") for p in paths]) for arm, paths in folders.items()}
    scores["border colours"] = border_scores()[None]
    groups, plain = lesion_groups(names), same_format(names) | (labels == 0)
    main = summarize(labels[plain], groups[plain], {k: v[:, plain] for k, v in scores.items()}, args.rounds)
    result = {
        "same_format": main, "all": summarize(labels, groups, scores, args.rounds),
        "missed_malignant_with_40_false_alarms": {
            k: float(np.mean([missed_at(labels, s, min(40, int((labels == 0).sum()) - 1)) for s in v]))
            for k, v in scores.items()},
        "masks_replaced_by_ellipse": int((~photos("val")[3]).sum()),
        "decision": decide(*(main[k]["auc"] for k in ("full", "background", "lesion"))),
    }
    cli.save(home() / "results.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, run in (("preview", preview), ("train", train), ("report", report)):
        p = commands.add_parser(name)
        p.add_argument("--seeds", type=int, default=5)
        p.set_defaults(run=run)
        if name == "train":
            p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
            p.add_argument("--epochs", type=int)
            p.add_argument("--no-pretrained", action="store_true")
        if name == "report":
            p.add_argument("--rounds", type=int, default=2000)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
