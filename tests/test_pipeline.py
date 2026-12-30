import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter

from skinlesion import cli
from skinlesion.data import find_pairs, groups_from_pairs, scan, split_items
from skinlesion.metrics import report, threshold_for_sensitivity
from skinlesion.models import ORIGINAL, PRETRAINED, build
from skinlesion.train import Scaler


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    for split, count in (("train", 20), ("test", 6)):
        for label, cls in enumerate(("benign", "malignant")):
            folder = tmp_path / split / cls
            folder.mkdir(parents=True)
            for n in range(count):
                noise = rng.integers(0, 150 + 100 * label, (12, 12, 3), dtype=np.uint8)
                image = Image.fromarray(noise).resize((224, 224), Image.BICUBIC)
                image.filter(ImageFilter.GaussianBlur(3)).save(folder / f"{n}.jpg", quality=95)
    with Image.open(tmp_path / "test/benign/0.jpg") as image:
        image.transpose(Image.ROTATE_90).save(tmp_path / "train/benign/copy.jpg", quality=90)
    return tmp_path


def test_rotated_copy_is_found_and_leaves_training(dataset):
    items = scan(dataset)
    pairs = find_pairs(items)
    assert [{items[p["a"]].name, items[p["b"]].name} for p in pairs] == [{"train/benign/copy.jpg", "test/benign/0.jpg"}]
    split = split_items(items, groups_from_pairs(len(items), pairs))
    assert [items[i].name for i in split["leaked"]] == ["train/benign/copy.jpg"]
    assert len(split["test"]) == 12
    parts = [set(split[k]) for k in ("train", "val", "test", "leaked")]
    assert sum(map(len, parts)) == len(set.union(*parts)) == len(items)


def test_groups_never_cross_train_and_validation(dataset):
    items = scan(dataset)
    groups = [i // 2 for i in range(len(items))]
    split = split_items(items, groups)
    assert not {groups[i] for i in split["train"]} & {groups[i] for i in split["val"]}


def test_report_counts_missed_cases():
    r = report([0, 0, 1, 1, 1], [0.1, 0.9, 0.9, 0.2, 0.8])
    assert (r["missed_malignant"], r["false_alarms"], r["accuracy"]) == (1, 1, 0.6)


def test_threshold_keeps_target_sensitivity():
    labels, scores = np.ones(100), np.linspace(0, 1, 100)
    cut = threshold_for_sensitivity(labels, scores, 0.95)
    assert (scores >= cut).mean() == 0.95


@pytest.mark.parametrize("name", [*ORIGINAL, *PRETRAINED])
def test_models_have_two_outputs(name):
    assert build(name, pretrained=False).eval()(torch.zeros(1, 3, 224, 224)).shape == (1, 2)


@pytest.fixture
def run(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DATA", dataset)
    monkeypatch.setattr(cli, "RUNS", tmp_path / "runs")

    def call(*args):
        monkeypatch.setattr(sys, "argv", ["cli", *args])
        cli.main()

    return call


@pytest.fixture
def quick(run, tmp_path, monkeypatch):
    """A ready split and a training step that takes no time."""
    items = scan(cli.DATA)
    split = split_items(items, list(range(len(items))))
    cli.save(tmp_path / "runs/split.json", {k: [items[i].name for i in v] for k, v in split.items()})
    monkeypatch.setattr(cli, "fit", lambda name, *a, **k: (build(name, False), Scaler([0.5], [0.2], cli.DEVICE), []))
    monkeypatch.setattr(cli, "predict", lambda net, scaler, images, *a, **k: np.linspace(0, 1, len(images)))
    return run


def test_full_run_and_locked_test_set(run, tmp_path):
    run("audit", "--no-pretrained")
    run("train", "--models", "cnn2", "efficientnet_b0", "--seeds", "1", "--epochs", "2", "--no-pretrained")
    run("train", "--models", "cnn2", "--seeds", "1", "--epochs", "1", "--leaky")
    run("test", "--models", "cnn2", "cnn2-leaky", "efficientnet_b0", "--seeds", "1")
    results = json.loads((tmp_path / "runs/test_1/results.json").read_text())
    assert set(results) == {"cnn2", "cnn2-leaky", "efficientnet_b0"}
    with pytest.raises(SystemExit, match="already opened"):
        run("test", "--models", "cnn2", "--seeds", "1")


def test_missing_model_keeps_the_test_set_closed(quick, tmp_path, capsys):
    quick("train", "--models", "efficientnet_b0", "--seeds", "1")
    capsys.readouterr()
    with pytest.raises(SystemExit, match="stays closed"):
        quick("test", "--models", "efficientnet_b0", "convnext_tiny", "--seeds", "1")
    assert capsys.readouterr().out == ""
    assert not (tmp_path / "runs/test_openings.json").exists()


def test_crash_after_opening_still_counts(quick, tmp_path, monkeypatch):
    quick("train", "--models", "efficientnet_b0", "--seeds", "1")
    working = cli.predict

    def crash(*args, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(cli, "predict", crash)
    with pytest.raises(RuntimeError):
        quick("test", "--models", "efficientnet_b0", "--seeds", "1")
    monkeypatch.setattr(cli, "predict", working)
    with pytest.raises(SystemExit, match="already opened"):
        quick("test", "--models", "efficientnet_b0", "--seeds", "1")
    quick("test", "--models", "efficientnet_b0", "--seeds", "1", "--again")
    assert len(cli.load(tmp_path / "runs/test_openings.json")) == 2
    assert (tmp_path / "runs/test_2/results.json").exists()


def test_saved_model_from_another_recipe_or_split_is_refused(quick, tmp_path):
    quick("train", "--models", "efficientnet_b0", "--seeds", "1", "--epochs", "1")
    quick("train", "--models", "efficientnet_b0", "--seeds", "1", "--epochs", "1")
    with pytest.raises(SystemExit, match="different epochs"):
        quick("train", "--models", "efficientnet_b0", "--seeds", "1")
    split = cli.load(tmp_path / "runs/split.json")
    split["train"].pop()
    cli.save(tmp_path / "runs/split.json", split)
    with pytest.raises(SystemExit, match="different split"):
        quick("train", "--models", "efficientnet_b0", "--seeds", "1", "--epochs", "1")
    with pytest.raises(SystemExit, match="different split"):
        quick("test", "--models", "efficientnet_b0", "--seeds", "1")
    assert not (tmp_path / "runs/test_openings.json").exists()
