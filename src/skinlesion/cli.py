"""python -m skinlesion.cli audit | train | test"""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image

from .config import DATA, RUNS
from .data import find_pairs, groups_from_pairs, load_uint8, scan, split_items
from .duplicates import same_lesion_pairs
from .metrics import report, threshold_for_sensitivity
from .models import ORIGINAL, PRETRAINED
from .train import default_epochs, fit, predict

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # a file cut in half by an interruption must never look finished
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(json.dumps(value, indent=2), encoding="utf-8")
    partial.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(*paths):
    return hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in paths)).hexdigest()[:16]


def current_inputs():
    here = Path(__file__).parent
    return {"split": digest(RUNS / "split.json"), "code": digest(*(here / f for f in ("data.py", "models.py", "train.py")))}


def check_recipe(folder, expected):
    """Stops when a saved model was trained with another split, code or setting."""
    saved = load(folder / "val.json").get("recipe", {})
    different = [k for k, v in expected.items() if saved.get(k) != v]
    if different:
        raise SystemExit(f"{folder} was trained with a different {', '.join(different)}: move it away and train again")


def contact_sheet(items, pairs, path, limit=24):
    sheet = Image.new("RGB", (4 * 2 * 150 + 60, -(-min(len(pairs), limit) // 4) * 160), "white")
    for n, p in enumerate(pairs[:limit]):
        for side, key in enumerate("ab"):
            with Image.open(items[p[key]].path) as image:
                sheet.paste(image.convert("RGB").resize((148, 148)), ((n % 4) * 320 + side * 150, n // 4 * 160))
    sheet.save(path)


def audit(args):
    items = scan(DATA)
    copies = find_pairs(items)
    pairs = {(p["a"], p["b"]): p for p in same_lesion_pairs(items, load_uint8(items)[0], DEVICE, not args.no_pretrained)}
    for p in copies:
        pairs[p["a"], p["b"]] = {**pairs.get((p["a"], p["b"]), {}), **p}
    pairs = [pairs[k] for k in sorted(pairs)]
    split = split_items(items, groups_from_pairs(len(items), pairs))
    across = [p for p in pairs if items[p["a"]].split != items[p["b"]].split]
    conflict = [p for p in pairs if items[p["a"]].label != items[p["b"]].label]
    summary = {
        "images": len(items), "same_lesion_pairs": len(pairs), "near_identical_pairs": len(copies),
        "exact_pairs": sum(p["exact"] for p in copies),
        "pairs_across_train_and_test": len(across), "pairs_with_different_labels": len(conflict),
        "test_images_with_a_lookalike_in_train": len({i for p in across for i in (p["a"], p["b"])
                                                      if items[i].split == "test"}),
        **{f"{k}_size": len(v) for k, v in split.items()},
    }
    save(RUNS / "audit.json", {"summary": summary, "pairs": [
        {**p, "a": items[p["a"]].name, "b": items[p["b"]].name} for p in pairs]})
    save(RUNS / "split.json", {k: [items[i].name for i in v] for k, v in split.items()})
    for name, chosen in (("across", across), ("conflict", conflict),
                         ("weakest", sorted((p for p in pairs if "matches" in p), key=lambda p: p["matches"]))):
        if chosen:
            contact_sheet(items, chosen, RUNS / f"pairs_{name}.png")
    print(json.dumps(summary, indent=2))


def load_split(*parts):
    split = load(RUNS / "split.json")
    names = [n for part in parts for n in split[part]]
    by_name = {it.name: it for it in scan(DATA)}
    return load_uint8([by_name[n] for n in names])


def train(args):
    # --leaky puts the lookalikes back, to measure how much they help on the test set
    train_set, val_set = load_split("train", *(["leaked"] if args.leaky else [])), load_split("val")
    for name in args.models:
        recipe = {"epochs": args.epochs or default_epochs(name), "pretrained": not args.no_pretrained,
                  "leaky": args.leaky, **current_inputs()}
        for seed in range(args.seeds):
            out = RUNS / "models" / f"{name}{'-leaky' if args.leaky else ''}_{seed}"
            if (out / "val.json").exists():
                check_recipe(out, recipe)
                continue
            start = time.time()
            net, scaler, history = fit(name, train_set, val_set, seed, DEVICE, args.epochs,
                                       pretrained=not args.no_pretrained)
            flips = name in PRETRAINED
            scores = predict(net, scaler, val_set[0], DEVICE, flips=flips)
            cut = threshold_for_sensitivity(val_set[1].numpy(), scores)
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"net": net.state_dict(), "mean": scaler.mean.cpu(), "std": scaler.std.cpu()}, out / "model.pt")
            np.save(out / "val_scores.npy", scores)
            result = report(val_set[1].numpy(), scores)
            save(out / "val.json", {
                "recipe": recipe, "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__},
                "history": history, "val": result, "sensitive_threshold": cut})
            print(f"{name} seed={seed} val_acc={result['accuracy']:.4f} auc={result['auc']:.4f} "
                  f"sens={result['sensitivity']:.4f} {time.time() - start:.0f}s", flush=True)
            del net
            torch.cuda.empty_cache()


def ready_for_test(args):
    """Every model must be complete and comparable before the test set is touched."""
    for name in args.models:
        folders = [RUNS / "models" / f"{name}_{seed}" for seed in range(args.seeds)]
        missing = [str(f / n) for f in folders for n in ("model.pt", "val.json", "val_scores.npy")
                   if not (f / n).exists()]
        if missing:
            raise SystemExit(f"the test set stays closed, missing: {', '.join(missing)}")
        expected = {**load(folders[0] / "val.json").get("recipe", {}), **current_inputs()}
        for folder in folders:
            check_recipe(folder, expected)


def open_test(args):
    """Records the opening before any prediction, so a crash still counts as one."""
    log = RUNS / "test_openings.json"
    openings = load(log) if log.exists() else []
    if openings and not args.again:
        raise SystemExit(f"the test set was already opened, see {log}")
    openings.append({"opened_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "models": args.models, "seeds": args.seeds, **current_inputs()})
    save(log, openings)
    folder = RUNS / f"test_{len(openings)}"
    folder.mkdir()
    return folder


def test(args):
    """Opens the test set once. A second run needs --again and never replaces the first results."""
    from .models import build
    from .train import Scaler

    ready_for_test(args)
    target = open_test(args)
    images, labels = load_split("test")
    val_labels = load_split("val")[1].numpy()
    labels, results = labels.numpy(), {}
    for name in args.models:
        base, runs, scores, val_scores = name.removesuffix("-leaky"), [], [], []
        for seed in range(args.seeds):
            folder = RUNS / "models" / f"{name}_{seed}"
            state = torch.load(folder / "model.pt", weights_only=True)
            net = build(base, pretrained=False)
            net.load_state_dict(state["net"])
            net.to(DEVICE)
            scaler = Scaler(state["mean"].flatten().tolist(), state["std"].flatten().tolist(), DEVICE)
            cut = load(folder / "val.json")["sensitive_threshold"]
            values = predict(net, scaler, images, DEVICE, flips=base in PRETRAINED)
            scores.append(values)
            val_scores.append(np.load(folder / "val_scores.npy"))
            runs.append({"default": report(labels, values), "sensitive": report(labels, values, cut)})
        keys = ("accuracy", "sensitivity", "specificity", "missed_malignant", "false_alarms", "auc")
        results[name] = {"runs": runs, **{
            mode: {k: {"mean": float(np.mean([r[mode][k] for r in runs])),
                       "std": float(np.std([r[mode][k] for r in runs]))} for k in keys}
            for mode in ("default", "sensitive")}}
        together = np.mean(scores, 0)
        cut = threshold_for_sensitivity(val_labels, np.mean(val_scores, 0))
        results[name]["ensemble"] = {"default": report(labels, together), "sensitive": report(labels, together, cut)}
        np.save(target / f"scores_{name}.npy", np.stack(scores))
    save(target / "results.json", results)
    for name in args.models:
        d = results[name]["default"]
        print(f"{name}: acc={d['accuracy']['mean']:.4f}+-{d['accuracy']['std']:.4f} "
              f"sens={d['sensitivity']['mean']:.4f} missed={d['missed_malignant']['mean']:.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    a = commands.add_parser("audit")
    a.add_argument("--no-pretrained", action="store_true")
    a.set_defaults(run=audit)
    for name, run in (("train", train), ("test", test)):
        p = commands.add_parser(name)
        p.add_argument("--models", nargs="+", default=[*ORIGINAL, *PRETRAINED])
        p.add_argument("--seeds", type=int, default=5)
        p.set_defaults(run=run)
        if name == "train":
            p.add_argument("--epochs", type=int)
            p.add_argument("--no-pretrained", action="store_true")
            p.add_argument("--leaky", action="store_true")
        else:
            p.add_argument("--again", action="store_true")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
