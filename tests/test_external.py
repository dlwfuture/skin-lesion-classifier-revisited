import csv
import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from skinlesion import cli, experiment, external
from skinlesion.data import Item, load_uint8


def result(lesion=0.9, lower=0.86, background=0.5, gap=(-0.01, 0.03)):
    return {"lesion": {"auc": lesion, "ci95": [lower, 0.95]}, "background": {"auc": background},
            "lesion_minus_full": {"ci95": list(gap)}}


@pytest.mark.parametrize("main, confirmed, expected", [
    (result(), 0.80, "holds in this hospital"),
    (result(), 0.74, "holds in part"),
    (result(lower=0.79), 0.80, "holds in part"),
    (result(lesion=0.84, lower=0.81), 0.80, "holds in part"),
    (result(lesion=0.69, lower=0.60), 0.80, "does not hold"),
])
def test_outside_decision_follows_the_protocol(main, confirmed, expected):
    assert external.decide(main, {"lesion": {"auc": confirmed}})["outside"] == expected


@pytest.mark.parametrize("gap, network, difference", [
    ((0.01, 0.05), "lesion", "lesion better"),
    ((-0.05, -0.01), "full", "full better"),
    ((-0.02, 0.02), "lesion", "none shown"),
])
def test_main_network_only_changes_when_full_is_better(gap, network, difference):
    decision = external.decide(result(gap=gap), {"lesion": {"auc": 0.8}})
    assert (decision["main_network"], decision["difference"]) == (network, difference)


@pytest.mark.parametrize("auc, expected", [
    (0.59, "belonged to the original sources"), (0.65, "inconclusive"), (0.70, "partly valid outside")])
def test_background_limits(auc, expected):
    assert external.decide(result(background=auc), {"lesion": {"auc": 0.8}})["background"] == expected


@pytest.fixture
def exam(tmp_path, monkeypatch):
    source, runs = tmp_path / "hiba", tmp_path / "runs"
    (source / "images").mkdir(parents=True)
    rng, rows = np.random.default_rng(0), []
    kinds = [("Benign", "nevus"), ("Malignant", "melanoma"), ("Indeterminate", "actinic keratosis")]
    for n in range(36):
        group, diagnosis = kinds[n % 3]
        rows.append({"isic_id": f"X{n}", "image_type": "dermoscopic", "diagnosis_1": group, "diagnosis": diagnosis,
                     "diagnosis_confirm_type": "histopathology" if n % 2 else "", "patient_id": f"P{n // 2}",
                     "fitzpatrick_skin_type": ["II", ""][n % 2]})
        noise = rng.integers(0, 255, (60, 90, 3), np.uint8)
        Image.fromarray(noise).save(source / "images" / f"X{n}.jpg")
    # a clinical photo with no file: reading it would fail
    rows.append({**rows[0], "isic_id": "clinical", "image_type": "clinical: overview"})
    with open(source / "metadata.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(external, "SOURCE", source)
    monkeypatch.setattr(cli, "RUNS", runs)
    monkeypatch.setattr(cli, "DEVICE", "cpu")
    cli.save(runs / "split.json", {"train": [], "val": [f"train/{c}/{n}.jpg" for c in ("benign", "malignant") for n in range(20)]})
    for arm, (_, _, view) in external.ARMS.items():
        for folder in external.folders(arm, 2):
            folder.mkdir(parents=True)
            torch.save({}, folder / "model.pt")
            np.save(folder / "val_scores.npy", np.linspace(0, 1, 40))
            extra = {"masks": "m", "margins": [experiment.LESION_MARGIN, experiment.BACKGROUND_MARGIN]} if view else {}
            cli.save(folder / "val.json", {"recipe": {"epochs": 1, **extra, **cli.current_inputs()}})
    monkeypatch.setattr(external, "score", lambda arm, images, masks, seeds: rng.random((seeds, len(images))))

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["x", "exam", "--seeds", "2", "--rounds", "20", *args])
        external.main()

    return runs, run


def test_exam_runs_once_and_keeps_the_first_result(exam):
    runs, run = exam
    run()
    first = json.loads((runs / "external_hiba/exam_1/results.json").read_text())
    assert first["photos"] == {"benign": 12, "malignant": 12, "keratosis": 12, "confirmed_benign": 6}
    assert set(first["errors"]) == set(external.ARMS)
    with pytest.raises(SystemExit, match="already opened"):
        run()
    run("--again")
    assert json.loads((runs / "external_hiba/exam_1/results.json").read_text()) == first


def test_a_crash_still_counts_as_an_opening(exam, monkeypatch):
    _, run = exam
    monkeypatch.setattr(external, "score", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run()
    with pytest.raises(SystemExit, match="already opened"):
        run()


def test_exam_stays_closed_without_every_model(exam):
    runs, run = exam
    (runs / "lesion_vs_background/lesion_1/model.pt").unlink()
    with pytest.raises(SystemExit, match="stays closed"):
        run()
    assert not (runs / "external_hiba/openings.json").exists()


def test_photos_are_read_like_the_training_ones(exam):
    path = external.SOURCE / "images" / "X0.jpg"
    expected = load_uint8([Item(path, 0, "train")])[0][0].permute(1, 2, 0).numpy()
    assert (external.read_photo({"isic_id": "X0"}) == expected).all()


def test_the_lens_frame_is_not_taken_for_the_lesion():
    y, x = np.mgrid[:224, :224]
    image = np.full((224, 224, 3), (225, 180, 165), np.uint8)
    spot = (y - 100) ** 2 + (x - 120) ** 2 < 25**2
    image[spot] = (110, 70, 60)
    assert external.lens_area(image).all()
    # off centre, so the frame is thick on one side
    image[(y - 90) ** 2 + (x - 112) ** 2 > 100**2] = 5
    mask, found = external.outline(image)
    assert found
    assert (mask & spot).sum() / (mask | spot).sum() > 0.85
