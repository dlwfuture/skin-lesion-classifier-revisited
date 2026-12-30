"""Do the networks work on photos from another hospital?

python -m skinlesion.external preview | exam
The exam runs once and records its opening before the first prediction.
"""
import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from . import cli, experiment
from .config import IMAGE_SIZE, ROOT
from .masks import lesion_mask
from .metrics import report, threshold_for_sensitivity
from .models import PRETRAINED, build
from .train import Scaler

SOURCE = Path(os.environ.get("SKIN_EXTERNAL", ROOT / "data-external" / "hiba"))
CLASS = {"Benign": 0, "Malignant": 1, "Indeterminate": -1}
# name: network, folder, what it sees
ARMS = {
    "lesion": ("efficientnet_b0", "lesion_vs_background/lesion", "lesion"),
    "full": ("efficientnet_b0", "models/efficientnet_b0", None),
    "background": ("efficientnet_b0", "lesion_vs_background/background", "background"),
    "convnext_tiny": ("convnext_tiny", "models/convnext_tiny", None),
    "cnn2": ("cnn2", "models/cnn2", None),
}

# fixed before the exam, see docs/EXPERIMENT_EXTERNAL_EXAM.md
HOLDS_AUC, HOLDS_LOWER, HOLDS_CONFIRMED = 0.85, 0.80, 0.75
FAILS_AUC = 0.70
BACKGROUND_LOW, BACKGROUND_HIGH = 0.60, 0.70
FALSE_ALARM_RATE = 40 / 285
DARK, LENS_MARGIN = 70, 10


def home():
    return cli.RUNS / "external_hiba"


def read_rows():
    with open(SOURCE / "metadata.csv", encoding="utf-8-sig", newline="") as file:
        return [r for r in csv.DictReader(file) if r["image_type"] == "dermoscopic"]


def read_photo(row, crop=False):
    with Image.open(SOURCE / "images" / f"{row['isic_id']}.jpg") as image:
        image = image.convert("RGB")
        if crop:
            side = min(image.size)
            left, top = (image.width - side) // 2, (image.height - side) // 2
            image = image.crop((left, top, left + side, top + side))
        # same resize as data.load_uint8
        return np.array(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BOX))


def lens_area(image):
    """The round area seen through the lens, or the whole photo when no dark frame reaches a corner."""
    dark = (cv2.GaussianBlur(image, (0, 0), 3).max(2) < DARK).astype(np.uint8)
    _, parts = cv2.connectedComponents(dark)
    corners = {parts[y, x] for y in (0, -1) for x in (0, -1)} - {0}
    frame = np.isin(parts, list(corners))
    if frame.mean() < 0.01 or frame.mean() > 0.8:
        return np.ones(frame.shape, bool)
    points = np.argwhere(~frame)[:, ::-1].astype(np.int32)
    hull = cv2.fillConvexPoly(np.zeros_like(dark), cv2.convexHull(points), 1)
    padded = cv2.copyMakeBorder(hull, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * LENS_MARGIN + 1,) * 2)
    return cv2.erode(padded, disc)[1:-1, 1:-1] > 0


def outline(image):
    """The usual lesion search, with the frame of the lens painted in the colour of the skin beside it."""
    lens = lens_area(image)
    if lens.all():
        return lesion_mask(image)
    inner = cv2.erode(lens.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    skin = np.median(image[lens & ~inner], 0)
    mask, found = lesion_mask(np.where(lens[..., None], image, skin).astype(np.uint8))
    return mask & lens, found


def read_photos(rows, crop=False):
    with ThreadPoolExecutor(6) as pool:
        pixels = list(pool.map(lambda r: read_photo(r, crop), rows))
        found = list(pool.map(outline, pixels))
    images = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous()
    return images, np.stack([m for m, _ in found]), np.array([ok for _, ok in found])


def folders(arm, seeds):
    return [cli.RUNS / f"{ARMS[arm][1]}_{s}" for s in range(seeds)]


def ready(seeds):
    """Every model must be complete and comparable before the photos are touched."""
    masks = set()
    for arm, (_, _, view) in ARMS.items():
        missing = [str(f / n) for f in folders(arm, seeds) for n in ("model.pt", "val.json", "val_scores.npy")
                   if not (f / n).exists()]
        if missing:
            raise SystemExit(f"the exam stays closed, missing: {', '.join(missing)}")
        first = cli.load(folders(arm, seeds)[0] / "val.json")["recipe"]
        for folder in folders(arm, seeds):
            cli.check_recipe(folder, {**first, **cli.current_inputs()})
        if view:
            cli.check_recipe(folders(arm, seeds)[0], {"margins": [experiment.LESION_MARGIN, experiment.BACKGROUND_MARGIN]})
            masks.add(first["masks"])
    if len(masks) > 1:
        raise SystemExit("the arms were trained with different outlines")


def open_exam(again, seeds):
    log = home() / "openings.json"
    openings = cli.load(log) if log.exists() else []
    if openings and not again:
        raise SystemExit(f"the exam was already opened, see {log}")
    here = Path(__file__).parent
    openings.append({"opened_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seeds": seeds,
                     "metadata": cli.digest(SOURCE / "metadata.csv"),
                     "exam_code": cli.digest(*(here / f for f in ("external.py", "experiment.py", "masks.py", "metrics.py"))),
                     **cli.current_inputs()})
    cli.save(log, openings)
    folder = home() / f"exam_{len(openings)}"
    folder.mkdir()
    return folder


def score(arm, images, masks, seeds):
    name, _, view = ARMS[arm]
    seen = experiment.views(images, masks, view) if view else images
    out = []
    for folder in folders(arm, seeds):
        state = torch.load(folder / "model.pt", weights_only=True)
        net = build(name, pretrained=False)
        net.load_state_dict(state["net"])
        net.to(cli.DEVICE)
        scaler = Scaler(state["mean"].flatten().tolist(), state["std"].flatten().tolist(), cli.DEVICE)
        out.append(cli.predict(net, scaler, seen, cli.DEVICE, flips=name in PRETRAINED))
    return np.stack(out)


def mean_auc(labels, scores):
    return float(np.mean([roc_auc_score(labels, s) for s in scores]))


def compare(labels, patients, scores, rounds):
    """Mean AUC of each arm and the paired difference between lesion only and full photo."""
    names = list(scores)
    draws = experiment.bootstrap(labels, patients, list(scores.values()), rounds)
    interval = lambda values: np.percentile(values, [2.5, 97.5]).tolist()
    out = {n: {"auc": mean_auc(labels, scores[n]), "ci95": interval(draws[:, i])} for i, n in enumerate(names)}
    gap = draws[:, names.index("lesion")] - draws[:, names.index("full")]
    out["lesion_minus_full"] = {"auc": out["lesion"]["auc"] - out["full"]["auc"], "ci95": interval(gap)}
    return out


def decide(main, confirmed):
    lesion, gap, background = main["lesion"], main["lesion_minus_full"]["ci95"], main["background"]["auc"]
    if lesion["auc"] < FAILS_AUC:
        outside = "does not hold"
    elif (lesion["auc"] >= HOLDS_AUC and lesion["ci95"][0] >= HOLDS_LOWER
          and confirmed["lesion"]["auc"] >= HOLDS_CONFIRMED):
        outside = "holds in this hospital"
    else:
        outside = "holds in part"
    return {
        "outside": outside,
        "main_network": "full" if gap[1] < 0 else "lesion",
        "difference": "lesion better" if gap[0] > 0 else "full better" if gap[1] < 0 else "none shown",
        "background": ("belonged to the original sources" if background < BACKGROUND_LOW
                       else "partly valid outside" if background >= BACKGROUND_HIGH else "inconclusive"),
    }


def errors(arm, seeds, val_labels, labels, scores, diagnosis, skin, keratosis):
    """Mistakes with the threshold chosen on validation, averaged over the seeds."""
    cuts = [threshold_for_sensitivity(val_labels, np.load(f / "val_scores.npy")) for f in folders(arm, seeds)]
    runs = [report(labels, s, c) for s, c in zip(scores, cuts)]
    called = np.stack([s >= c for s, c in zip(scores, cuts)])
    alarms = round(FALSE_ALARM_RATE * int((labels == 0).sum()))
    average = lambda hit: float(called[:, hit].mean()) if hit.any() else None
    return {
        **{k: float(np.mean([r[k] for r in runs])) for k in ("sensitivity", "specificity", "missed_malignant", "false_alarms")},
        "false_alarms_allowed": alarms,
        "missed_at_equal_false_alarms": float(np.mean([experiment.missed_at(labels, s, alarms) for s in scores])),
        "found_by_diagnosis": {d: {"photos": int((diagnosis == d).sum()), "found": average(diagnosis == d)}
                               for d in sorted(set(diagnosis[labels == 1]))},
        "by_skin_type": {t or "not recorded": {
            "malignant": int(((skin == t) & (labels == 1)).sum()), "found": average((skin == t) & (labels == 1)),
            "benign": int(((skin == t) & (labels == 0)).sum()), "false_alarm_rate": average((skin == t) & (labels == 0)),
        } for t in sorted(set(skin))},
        "keratoses_called_malignant": float(np.mean([(s >= c).mean() for s, c in zip(keratosis, cuts)])),
    }


def exam(args):
    ready(args.seeds)
    rows = read_rows()
    images, masks, found = read_photos(rows)
    cropped, cropped_masks, _ = read_photos(rows, crop=True)
    val_labels = np.array([int("malignant" in n) for n in cli.load(cli.RUNS / "split.json")["val"]])
    target = open_exam(args.again, args.seeds)

    column = lambda name: np.array([r[name] for r in rows])
    classes = np.array([CLASS[r["diagnosis_1"]] for r in rows])
    use, confirmed = classes >= 0, (classes >= 0) & (column("diagnosis_confirm_type") == "histopathology")
    patients = np.unique(column("patient_id"), return_inverse=True)[1]
    scores = {arm: score(arm, images, masks, args.seeds) for arm in ARMS}
    np.savez(target / "scores.npz", isic_id=column("isic_id"), **scores)
    crops = {arm: score(arm, cropped, cropped_masks, args.seeds) for arm in ARMS}

    pick = lambda group: {arm: s[:, group] for arm, s in scores.items()}
    main_result = compare(classes[use], patients[use], pick(use), args.rounds)
    confirmed_result = compare(classes[confirmed], patients[confirmed], pick(confirmed), args.rounds)
    result = {
        "photos": {"benign": int((classes == 0).sum()), "malignant": int((classes == 1).sum()),
                   "keratosis": int((classes < 0).sum()), "confirmed_benign": int((confirmed & (classes == 0)).sum())},
        "all": main_result, "confirmed": confirmed_result,
        "decision": decide(main_result, confirmed_result),
        "errors": {arm: errors(arm, args.seeds, val_labels, classes[use], s[:, use], column("diagnosis")[use],
                               column("fitzpatrick_skin_type")[use], s[:, ~use]) for arm, s in scores.items()},
        "cropped_auc": {arm: mean_auc(classes[use], s[:, use]) for arm, s in crops.items()},
        "outlines_replaced_by_ellipse": int((~found).sum()),
    }
    cli.save(target / "results.json", result)
    print(json.dumps(result, indent=2))


def preview(args):
    rows = read_rows()
    chosen = np.random.default_rng(args.sample).permutation(len(rows))[:40]
    images, masks, found = read_photos([rows[i] for i in chosen])
    sheet = Image.new("RGB", (5 * 312, 8 * 152), "white")
    for n, (image, mask) in enumerate(zip(images.permute(0, 2, 3, 1).numpy(), masks)):
        for side, tile in enumerate((image, experiment.make_view(image, mask, "lesion"))):
            sheet.paste(Image.fromarray(tile).resize((150, 150)), (n % 5 * 312 + side * 151, n // 5 * 152))
    home().mkdir(parents=True, exist_ok=True)
    sheet.save(home() / f"preview_{args.sample}.png")
    print(f"{int((~found).sum())} of {len(found)} outlines replaced by the ellipse")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("preview")
    p.add_argument("--sample", type=int, default=0)
    p.set_defaults(run=preview)
    p = commands.add_parser("exam")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--rounds", type=int, default=2000)
    p.add_argument("--again", action="store_true")
    p.set_defaults(run=exam)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
