# Skin Lesion Classifier, Revisited

In 2022, my MBA final project trained small neural networks to classify photos of skin lesions as benign or malignant. The best one reached **84.24% accuracy** on 660 test images.

This repository reopens that project to ask two questions: can the result be improved, and could it be trusted in the first place?

> **Research only.** This is not a medical device and must not be used to diagnose anyone. If a spot on your skin worries you, see a dermatologist.

## Status

Work in progress. The networks were trained again on a corrected split and tested once on photos from another hospital. The next step is to train with photos from more than one source.

**The final test set is still closed**, so there is no new test result yet. The numbers below come from validation or from the external exam. The tests and decisions so far, including what did not work, are in the [experiment log](docs/EXPERIMENT_LOG.md).

## Results so far

AUC measures how well a network separates benign from malignant: 1.0 is perfect, 0.5 is chance. Averages of five training runs.

| Network | Accuracy, validation | AUC, validation | AUC, Argentina (95% interval) |
|---|---|---|---|
| Two-layer network from 2022, retrained | 83.0% | 0.921 | 0.392 (0.307 to 0.492) |
| EfficientNet-B0, full photo | 90.7% | 0.970 | 0.807 (0.753 to 0.849) |
| ConvNeXt-Tiny, full photo | 90.8% | 0.975 | 0.820 (0.755 to 0.874) |
| EfficientNet-B0, lesion only | 87.3% | 0.956 | 0.606 (0.528 to 0.673) |
| EfficientNet-B0, background only | 87.2% | 0.955 | 0.761 (0.705 to 0.804) |

- **The background alone is almost enough in validation.** With the lesion covered, the network still reaches 87% accuracy. [Protocol](docs/EXPERIMENT_LESION_VS_BACKGROUND.md).
- **No network is reliable outside its own dataset.** With false alarms on 14% of the benign photos, the full-photo EfficientNet misses 6% of the malignant ones in validation and 51% in Argentina. [Protocol](docs/EXPERIMENT_EXTERNAL_EXAM.md).
- **Showing only the lesion did not help.** It was expected to work better in another hospital, and it did worse.

## What the review has found so far

**The same lesion appears in training and test.** Of the 660 test images, 107 appear to show a lesion that is also in the training set: 92 of the 300 malignant images and 15 of the 360 benign ones. The new split removes the 134 training images involved.

**The two classes seem to come from different sources.** All 1,440 benign training files share the same recorded resolution, but only 546 of the 1,197 malignant files do. A simple model that sees only the colours along the border of each photo reaches 80% accuracy on validation. A network could score well by recognising where a photo came from, not what the lesion is. An [experiment](docs/EXPERIMENT_LESION_VS_BACKGROUND.md), with its decision limits written before the first run, confirmed a strong shortcut.

**The 2022 comparison was not fair.** The winning epoch was chosen on the test set, the networks did not receive the same input, and some of them continued a previous training run instead of starting from zero.

**Missed cancers were never measured.** Accuracy treats a missed malignant lesion and a false alarm as the same mistake. Here, missing a malignant lesion is considered worse, so sensitivity comes before accuracy, always reported next to its cost in false alarms.

## How the new evaluation works

- The same 660 test images as in 2022, used once, at the end. The opening is recorded before the first prediction, so a crash still counts.
- Photos that appear to show the same lesion are grouped and kept on the same side of the split. Borderline pairs were checked by eye.
- No network continues a previous experiment, and all of them receive the same photos.
- Five training runs per network, with different seeds.
- Every saved model records its settings, split and code version, and is refused if they no longer match.
- The best epoch and the decision threshold are chosen on validation, never on test.
- Photos from another hospital are used only as an external exam, run once, with its limits published first.
- Results include sensitivity, specificity, missed malignant images, false alarms and confidence intervals.

| Network | Origin |
|---|---|
| `fc`, `cnn1`, `cnn2` | The three networks from 2022, with a 2-way output |
| `efficientnet_b0`, `convnext_tiny` | Pretrained on ImageNet, then fine-tuned |

## Running it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). An NVIDIA GPU is recommended.

Download the [Skin Cancer: Malignant vs. Benign](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign) dataset and arrange it like this:

```text
data/
  train/benign/  train/malignant/
  test/benign/   test/malignant/
```

Then:

```bash
uv sync
uv run python -m skinlesion.cli audit   # find repeated lesions and create the split
uv run python -m skinlesion.cli train   # train the five networks, validation only
uv run python -m skinlesion.cli test    # open the test set, once
uv run pytest
```

The two experiments have their own commands, described in their protocols.

The commands need `src` on the Python path: `export PYTHONPATH=src`, or `$env:PYTHONPATH = "src"` in PowerShell.

## Project layout

| Path | Content |
|---|---|
| `src/skinlesion/` | Audit, training and evaluation code |
| `docs/` | Experiment log and the protocols written before each experiment |
| `tests/` | Tests, including the rules that keep the split clean |
| `.claude/skills/` | Four AI reviewers used to challenge the project: neural networks, skin cancer, scientific method and performance |

The 2022 notebook is not included, because its saved outputs show images from the dataset.

The reviewers are instructions for an AI assistant. They do not replace a dermatologist, a statistician or a peer reviewer.

## Known limits

- The dataset has no patient identifiers, so two photos of the same person can still be on both sides of the split.
- Repeated lesions are found by image matching, so some may have been missed.
- It gives only "benign" or "malignant". The original diagnoses and how they were confirmed are unknown.
- Skin tone, age and body site are not recorded.
- Almost half of the images are malignant, far more than in a real clinic.

## Data and credits

The images come from the [ISIC Archive](https://www.isic-archive.com/), through the Kaggle dataset by Claudio Fanconi. They are not distributed here, because the Kaggle page does not state a clear license.

The external exam uses [Skin Lesions Images (2019-2022)](https://doi.org/10.34970/587329), from Hospital Italiano de Buenos Aires, published in the ISIC Archive under CC BY.

## License

[Apache License 2.0](LICENSE). If you redistribute this code or something derived from it, keep the [NOTICE](NOTICE) file, with my name and the link to this repository.

**Daniel Wozniak** · [github.com/dlwfuture](https://github.com/dlwfuture)
