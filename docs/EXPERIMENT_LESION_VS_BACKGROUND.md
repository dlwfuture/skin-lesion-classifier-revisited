# Experiment: does the network read the lesion or the background?

This protocol is written before the first run. The limits below must not change after the results are seen.

## Why

In this dataset, a simple model that sees only the colours along the border of a photo separates benign from malignant images almost as well as the 2022 networks. EfficientNet-B0 does much better on validation, but that alone does not show that it looks at the lesion.

Covering parts of the photo for a network that was already trained did not settle the question: it failed both without the centre and without the border, probably because covered photos were unlike anything it had seen. Here, each network is trained on the covered photos from the start.

## Hypothesis

A relevant part of the performance comes from the background. It is refuted if a network trained only on the background performs close to chance.

## Design

| Arm | What the network sees |
|---|---|
| Full | The whole photo (the EfficientNet-B0 runs already in the main experiment) |
| Background | The photo with the lesion and a 24 pixel margin replaced by gray |
| Lesion | The lesion and an 8 pixel margin, with everything else gray |
| Silhouette | Only the shape and size of the lesion, in black and white |

- **Kept fixed:** split, network, training recipe, epochs and seeds (five per arm).
- **References:** the silhouette arm, because the outline of the gray area also gives clues, and the border colour model.
- **Data:** training and validation photos only. The test set stays closed.

## Main measure

ROC AUC, averaged over five seeds, in the validation photos whose files have the same format as the benign ones. All benign photos share one format and more than half of the malignant ones do not, so this group has fewer clues about the source.

The 95% intervals resample whole lesion groups and seeds.

**Also reported:** the same measure on all validation photos, the difference from the full photo, and the malignant photos missed when every model raises 40 false alarms.

## Decision

Checked in this order, using the average AUC:

| Result | Conclusion |
|---|---|
| Background at 0.80 or more | Strong shortcut. The lesion-only network becomes the main model, and this is reported |
| Background below 0.60, and lesion within 0.02 of the full photo | The lesion explains the result. Continue to the test set |
| Anything else | Inconclusive. No claim that the network recognises the disease. An external dataset comes first |

## Known limits

- The lesion is found by its contrast with the skin, not by an expert. In a first check of 128 photos, 2 outlines were clearly wrong. After that check, outlines far from the centre were replaced by a central ellipse. This now happens in 20 of the 2,503 training and validation photos.
- Some pigment can remain outside the hidden area, which favours the background arm.
- The lesion arm keeps the colour cast of the camera, so it does not remove every clue about the source.
- Few malignant photos share the benign file format, so the intervals will be wide.
- The validation set also chose the best epoch, so the values are optimistic in every arm.

## Commands

```bash
python -m skinlesion.experiment preview   # sample of the four views
python -m skinlesion.experiment train
python -m skinlesion.experiment report
```
