import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from skinlesion import cli, experiment
from skinlesion.masks import lesion_mask
from skinlesion.models import build
from skinlesion.train import Scaler


def skin(center=(112, 112), radius=40):
    y, x = np.mgrid[:224, :224]
    image = np.full((224, 224, 3), (225, 180, 165), np.uint8)
    spot = (y - center[0]) ** 2 + (x - center[1]) ** 2 < radius**2
    image[spot] = (90, 50, 40)
    return image, spot


def test_mask_covers_the_lesion():
    image, spot = skin((100, 130))
    mask, found = lesion_mask(image)
    assert found
    assert (mask & spot).sum() / (mask | spot).sum() > 0.85


def test_plain_skin_and_corner_spots_use_the_ellipse():
    assert not lesion_mask(skin(radius=0)[0])[1]
    assert not lesion_mask(skin((5, 5), 50)[0])[1]


def test_each_view_hides_what_it_should():
    image, spot = skin()
    mask, _ = lesion_mask(image)
    background, lesion, shape = (experiment.make_view(image, mask, arm) for arm in experiment.ARMS)
    assert (background[spot] == experiment.GRAY).all() and (background[0, 0] == image[0, 0]).all()
    assert (lesion[spot] == image[spot]).all() and (lesion[0, 0] == experiment.GRAY).all()
    assert set(np.unique(shape)) == {0, 255}


@pytest.mark.parametrize("values, expected", [
    ((0.94, 0.85, 0.94), "shortcut"),
    ((0.94, 0.55, 0.93), "lesion explains the result"),
    ((0.94, 0.55, 0.85), "inconclusive"),
    ((0.94, 0.70, 0.94), "inconclusive"),
])
def test_decision_follows_the_protocol(values, expected):
    assert experiment.decide(*values) == expected


def test_missed_cases_are_counted_at_equal_false_alarms():
    labels = np.array([0, 0, 0, 0, 1, 1, 1])
    scores = np.array([0.9, 0.6, 0.3, 0.1, 0.95, 0.7, 0.2])
    assert [experiment.missed_at(labels, scores, n) for n in (0, 1, 2, 3)] == [2, 1, 1, 0]


def test_report_runs_and_never_reads_the_test_set(tmp_path, monkeypatch):
    data, runs = tmp_path / "data", tmp_path / "runs"
    names = {part: [f"train/{c}/{part}{n}.jpg" for c in ("benign", "malignant") for n in range(8)] for part in ("train", "val")}
    for name in sum(names.values(), []):
        path = data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(skin(radius=50 if "malignant" in name else 25)[0]).save(path, dpi=(72, 72), quality=100)
    for cls in ("benign", "malignant"):
        (data / "test" / cls).mkdir(parents=True)
        (data / "test" / cls / "broken.jpg").write_text("reading this file fails")
    monkeypatch.setattr(cli, "DATA", data)
    monkeypatch.setattr(cli, "RUNS", runs)
    monkeypatch.setattr(cli, "DEVICE", "cpu")
    monkeypatch.setattr(cli, "fit", lambda name, *a, **k: (build(name, False), Scaler([0.5], [0.2], "cpu"), []))
    rng = np.random.default_rng(0)
    monkeypatch.setattr(cli, "predict", lambda net, scaler, images, *a, **k: rng.random(len(images)))
    cli.save(runs / "split.json", {**names, "leaked": [], "test": []})
    cli.save(runs / "audit.json", {"pairs": [{"a": names["val"][0], "b": names["val"][1]}]})

    def run(module, *args):
        monkeypatch.setattr(sys, "argv", ["x", *args])
        module.main()

    run(cli, "train", "--models", "efficientnet_b0", "--seeds", "2")
    run(experiment, "train", "--seeds", "2")
    run(experiment, "report", "--seeds", "2", "--rounds", "20")
    result = json.loads((runs / "lesion_vs_background/results.json").read_text())
    assert set(result["same_format"]) == {"full", *experiment.ARMS, "border colours"}
    with pytest.raises(SystemExit, match="different epochs"):
        run(experiment, "train", "--seeds", "1", "--epochs", "3")
