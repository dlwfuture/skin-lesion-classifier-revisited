# Experiment: do the networks work on photos from another hospital?

This protocol is written before any network sees these photos. The limits below must not change after the results are seen.

## Why

In the [previous experiment](EXPERIMENT_LESION_VS_BACKGROUND.md), a network that never saw the lesion still separated the classes with an AUC of 0.905. Validation photos come from the same sources as the training photos, so they cannot show whether the networks learned the disease or the source. Photos from another hospital can.

## Data

Dermoscopic photos from Hospital Italiano de Buenos Aires, Argentina, 2019 to 2022 ([10.34970/587329](https://doi.org/10.34970/587329), CC BY).

| Group | Photos | Role |
|---|---|---|
| Benign | 691, of which 201 confirmed by histopathology | Exam |
| Malignant | 533, all confirmed by histopathology | Exam |
| Actinic keratosis | 46 | Reported apart. It is a precursor, neither clearly benign nor malignant |

The 346 clinical photos are left out, because the networks were trained on dermoscopic ones.

**Already known before this protocol:** the counts above, the absence of repeated lesions, and that a simple model trained on the border colours of the current photos reaches an AUC of only 0.36 here (0.52 on confirmed cases). No network has made a prediction.

## Networks

No new training. Five seeds each, exactly as saved.

| Role | Network |
|---|---|
| Main | EfficientNet-B0 trained on the lesion only |
| Comparison | EfficientNet-B0 trained on the full photo |
| Diagnostic | EfficientNet-B0 trained on the background only |
| Reported only | ConvNeXt-Tiny and the two-layer network from 2022, full photo |

Photos are resized to 224 by 224 pixels without cropping, the same code used for the current dataset. The lesion is found by the same automatic method, with one extra step: the dark frame of the lens is ignored.

**Why the extra step:** in a first look at 80 outlines, about 4 followed the lens instead of the lesion and 11 fell back to the central ellipse. This was corrected before any prediction. In a new sample of 40, 2 outlines were clearly wrong and 1 used the ellipse. On the current validation photos, the new step changes the outline clearly in only 3 of 501.

## Main measure

ROC AUC on the 1,224 exam photos, averaged over five seeds. The 95% intervals resample whole patients and seeds.

## Decision

**1. Does the main network work outside its own dataset?** Checked in this order:

| Result of the lesion-only network | Conclusion |
|---|---|
| AUC below 0.70 | It does not hold |
| AUC of 0.85 or more, interval entirely at 0.80 or above, and AUC of 0.75 or more on confirmed cases | It holds in this hospital |
| Anything else | It holds in part |

The confirmed cases are a separate condition because this dataset has its own source clue. Their limit is lower because a benign lesion is usually biopsied when it looks suspicious, which makes the group harder.

**2. Lesion only or full photo?** Decided by the 95% interval of the difference between the two:

| Interval of lesion minus full | Conclusion |
|---|---|
| Entirely above zero | Hiding the background helps outside. The lesion-only network stays as the main one |
| Entirely below zero | The background carries useful information outside. The full-photo network becomes the main one |
| Includes zero | No difference shown. The lesion-only network stays as the main one |

**3. What was in the background?**

| AUC of the background-only network | Conclusion |
|---|---|
| Below 0.60 | Most of what it learned belonged to the original sources |
| 0.70 or more | Part of what it learned is also valid in another hospital |
| In between | Inconclusive |

The limits are judgement calls, not clinical standards. They were chosen to be clearly below the validation results (0.956 for lesion only) and clearly above chance.

## Also reported

- **Missed cancers and false alarms** with the threshold that found 95% of the malignant photos in validation, kept unchanged.
- **Missed cancers when every network raises 97 false alarms**, the same rate as the 40 used in validation (14%).
- Missed cancers by diagnosis and results by recorded skin type.
- How many actinic keratoses are called malignant.
- The AUC with photos cropped to a square instead of squeezed, to see if the choice matters. It does not change the decision.

## Rules

- The exam runs once. The opening is recorded before the first prediction, so a crash still counts.
- These photos never enter training and never choose an epoch or a threshold.
- The test set of 660 photos stays closed.
- If the main network fails, that is reported, and no limit is adjusted.

## Known limits

- A few outlines will still be wrong, which hurts the lesion-only and background-only networks but not the full-photo ones.
- One hospital, and mostly patients with skin types I to III. Holding here does not mean holding everywhere.
- Most benign photos were not biopsied.
- Photo size follows the class in this dataset, and squeezing a wide photo distorts the lesion. The networks never saw this clue in training, but it can still move the scores.
- 44% of the exam photos are malignant, far more than in a clinic.
- A good result would not make this a diagnostic tool.

## Commands

```bash
python -m skinlesion.external preview   # sample of the outlines, no predictions
python -m skinlesion.external exam      # runs once
```
