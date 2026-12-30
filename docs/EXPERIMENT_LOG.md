# Experiment log

The tests and decisions of the rebuild so far, including the ones that did not help.

**Rules**

- Each entry records the reason, what changed, the result and the decision.
- Expectations and success limits are written before the run. A result never rewrites them.
- Failed and inconclusive tests stay here.
- Unless stated otherwise, results come from validation. **The test set is still closed.**

**Terms:** *missed* is a malignant photo called benign. *False alarm* is a benign photo called malignant. AUC measures how well the classes are separated: 1.0 is perfect, 0.5 is chance.

## Summary

| # | Date | Test or decision | Outcome |
|---|---|---|---|
| 1 | 2022 | Original project | 84.24% on the test set, selected on that same set |
| 2 | 2026-12-30 | Four-reviewer audit | Photo source is mixed up with the diagnosis |
| 3 | 2026-12-30 | Prefer false alarms to missed cancers | Adopted as the selection criterion |
| 4 | 2026-12-30 | Stricter duplicate search | 107 of 660 test photos had a match in training |
| 5 | 2026-12-30 | Five networks, five seeds each, plus a leaky control | Pretrained networks lead: about 91% against 83% |
| 6 | 2026-12-30 | Combine EfficientNet and ConvNeXt | Almost no gain |
| 7 | 2026-12-30 | Add more layers | Not tested, low expectation |
| 8 | 2026-12-30 | Lesion versus background | Strong shortcut: the background alone reaches AUC 0.905 |
| 9 | 2026-12-30 | First check of the HIBA dataset | Useful as an exam, with limits. No repeated lesion found |
| 10 | 2026-12-30 | External exam on HIBA | The lesion-only network does not hold: AUC 0.606 |

## 1. The 2022 baseline

- **Result:** 84.24% accuracy, 556 of 660 test photos.
- **Problem:** it was the best of 10 epochs measured on the test set. The last epoch scored 83.64%.
- **Missed cancers:** never measured in 2022.

## 2. The audit

- **Why:** to look for reasons not to trust the numbers before opening the test set.
- **How:** four AI reviewers worked separately (neural networks, skin cancer, science, performance). The main findings were then checked with separate code.
- **Main finding:** a simple model that sees only the 12 pixel border of each photo reached 80.3% accuracy and AUC 0.898. The two-layer network trained on the border alone reached AUC 0.891 and 0.886.
- **Meaning:** benign and malignant photos seem to come from different sources, and a network can score well without looking at the lesion.
- **Note:** these numbers come from the first split, before entry 4.

## 3. Which mistake is worse

- **Decision by the author:** when in doubt, prefer a false alarm to a missed cancer.
- **Effect:** models are compared by missed cancers at the same number of false alarms. The cost in false alarms is always shown.

## 4. Repeated lesions

- **Why:** the audit found pairs of the same lesion that the first search had missed.
- **Change:** the minimum number of matching points went from 18 to 6, after looking at the 42 new pairs.
- **Result:** 478 pairs. In the test set, 107 of 660 photos had a match in training: 92 of 300 malignant and 15 of 360 benign.
- **Decision:** 134 photos left the training data. The new split has 2,002 training, 501 validation and the same 660 test photos. All models were trained again.

## 5. Main comparison

Validation: 501 photos, 216 malignant. Average of five seeds.

| Network | Accuracy | AUC | Missed | False alarms |
|---|---|---|---|---|
| Fully connected | 81.7% | 0.903 | 47 | 44 |
| One convolutional layer | 79.7% | 0.910 | 80 | 22 |
| Two convolutional layers | 83.0% | 0.921 | 50 | 35 |
| Two layers, with repeated lesions kept | 84.5% | 0.926 | 36 | 41 |
| EfficientNet-B0 | 90.7% | 0.970 | 27 | 19 |
| ConvNeXt-Tiny | 90.8% | 0.975 | 34 | 12 |

- **Learned:** pretraining and the modern recipe brought the largest gain. They changed together, so the gain cannot be credited to the architecture alone.
- **Caution:** the row with repeated lesions also has more training photos, so it does not isolate the effect of the leak.

## 6. Combining the two best networks

- **Why:** a question from the author: would both together do better?
- **How:** average of the scores. No new training. Exploratory, with no limit set in advance.

| Combination | Accuracy | AUC | Missed | False alarms | Missed at 20 false alarms | Missed at 40 false alarms |
|---|---|---|---|---|---|---|
| 5 EfficientNet | 91.2% | 0.976 | 27 | 17 | 23 | 11 |
| 5 ConvNeXt | 92.0% | 0.979 | 33 | 7 | 22 | 13 |
| All 10 | 90.8% | 0.981 | 35 | 11 | 21 | 11 |

- **Result:** a very small gain in AUC and none in accuracy.
- **Why so little:** 23 malignant photos are missed by both combined groups. Only 14 are missed by just one of them.
- **Decision:** do not mix the two networks for now.

## 7. More layers

- **Why:** a question from the author.
- **Status:** not tested. ConvNeXt-Tiny has about seven times more parameters than EfficientNet-B0 and nearly the same accuracy, which suggests that size is not the main limit.
- **Decision:** try at most one larger pretrained network, later, on validation only.

## 8. Lesion versus background

- **Why:** entry 2 shows that a shortcut exists. It does not show whether EfficientNet uses it.
- **Protocol and limits:** [EXPERIMENT_LESION_VS_BACKGROUND.md](EXPERIMENT_LESION_VS_BACKGROUND.md), written before the first run.
- **Result:** the background alone passed the 0.80 limit set for a strong shortcut.

| What the network saw | AUC, same file format (main measure) | 95% interval | AUC, all validation | Accuracy | Missed at 40 false alarms |
|---|---|---|---|---|---|
| Full photo | 0.941 | 0.911 to 0.965 | 0.970 | 90.7% | 12.8 |
| Background only | **0.905** | 0.871 to 0.937 | 0.955 | 87.2% | 25.4 |
| Lesion only | 0.920 | 0.890 to 0.947 | 0.956 | 87.3% | 24.4 |
| Outline only | 0.817 | 0.759 to 0.869 | 0.833 | 74.5% | 87.4 |
| Border colours, no network | 0.840 | 0.798 to 0.877 | 0.897 | not measured | 68.0 |

Averages of five seeds, 216 malignant photos in validation, 94 of them in the same-format group. All five background runs were between 0.895 and 0.913.

- **Meaning:** with the lesion hidden, a network still separates the classes almost as well as with the lesion alone. The difference between those two is 0.015 (-0.010 to 0.040), so it was not shown to exist.
- **Decision, as set in advance:** the lesion-only network becomes the main model. No claim is made that the network recognises the disease.
- **Cost of that decision:** at 40 false alarms, the lesion-only network misses about 24 malignant photos instead of 13.

**Limits found after the run**

- The outline alone reached 0.817, above the 0.80 limit. The background photos keep that outline as a gray hole, so the limit was too easy to reach. The conclusion does not depend on it alone: the background is 0.089 above the outline (0.042 to 0.136, computed after the run).
- The background may hold real signs of disease, such as sun damage, redness or pigment left outside the hidden area. The test does not separate those from clues about the source.
- It shows that the background is enough to score well. It does not measure how much the full-photo network depends on it.
- The lesion-only photos keep the colour cast of the camera, so that network can still use part of the shortcut.

**Next:** an exam on photos from another source, which is the direct test of these doubts.

## 9. First check of the HIBA dataset

- **Source:** Hospital Italiano de Buenos Aires, Argentina, 2019 to 2022. DOI [10.34970/587329](https://doi.org/10.34970/587329).
- **Download:** 2026-12-30, 543,316,528 bytes, SHA-256 `771f929e1b8495fd4869f1cc7aa64970ab2096e6829ed7a4515046b8f6748143`.
- **Licence:** CC BY, recorded for all 1,616 photos.

**Dermoscopic photos: 1,270, from 584 patients**

| Group | Photos | Confirmed by histopathology |
|---|---|---|
| Benign | 691 | 201 (29%) |
| Malignant | 533: 228 basal cell, 194 melanoma, 111 squamous cell | 533 (100%) |
| Actinic keratosis | 46 | 23 (50%) |

**Does this dataset have a source shortcut too?** Yes. A simple model that sees only the 12 pixel border, trained and checked inside HIBA with patients kept apart, reaches AUC 0.82 to 0.83. Photo size also follows the class: 326 of the 345 photos of 1920 by 1080 pixels are benign.

**Does the shortcut from the current dataset work here?** No. The same simple model, trained on the current photos:

| Measured on | AUC, two simple models |
|---|---|
| Current validation photos | 0.90 and 0.89 |
| HIBA, benign and malignant | 0.36 and 0.36 (95% intervals from 0.29 to 0.44) |
| HIBA, only cases confirmed by histopathology | 0.52 and 0.54 |

- **Meaning:** a network that relies on this border clue should do badly here. A good result in HIBA could not be explained by it.
- **Decision:** HIBA stays out of training. Using it there would teach its own shortcut.
- **Limits:**
  - Most benign photos have no biopsy. The result must also be reported on confirmed cases only.
  - Nearly all patients with a recorded skin type are types I to III. Only 25 of these photos are type IV, none are V or VI.
  - The border model can see part of large lesions.
- **Not done:** no network has made predictions on HIBA. The limits come first.

**Repeated lesions:** none found between the 1,270 dermoscopic photos and all 3,297 current ones, test set included.

- Same method as entry 4, with each new photo resized in two ways (squashed and cropped to a square).
- 142,473 candidate pairs were compared. None reached the cutoff of 6 matching points.
- The two pairs with 5 points and the 14 most similar pairs were checked by eye. All show different lesions.
- The 346 clinical photos were not searched, because they are not part of the exam.

## 10. External exam on HIBA

- **Why:** entry 8 leaves open whether the networks learned the disease or the source of the photos.
- **Protocol and limits:** [EXPERIMENT_EXTERNAL_EXAM.md](EXPERIMENT_EXTERNAL_EXAM.md).
- **Problem found while preparing it:** the outline method took the dark frame of the lens for the lesion in about 4 of 80 photos and fell back to the central ellipse in 11. It now ignores the frame. A new sample of 40 had 2 clearly wrong outlines.
- **Run:** once, on 2026-12-30 at 18:19 UTC, after the protocol was published. The main numbers were recomputed separately from the saved scores and match.

| Network | AUC in validation | AUC in Argentina | 95% interval | Confirmed cases only |
|---|---|---|---|---|
| EfficientNet-B0, lesion only (main) | 0.956 | **0.606** | 0.528 to 0.673 | 0.564 |
| EfficientNet-B0, full photo | 0.970 | 0.807 | 0.753 to 0.849 | 0.679 |
| EfficientNet-B0, background only | 0.955 | 0.761 | 0.705 to 0.804 | 0.657 |
| ConvNeXt-Tiny, full photo | 0.975 | 0.820 | 0.755 to 0.874 | 0.688 |
| Two-layer network from 2022, retrained | 0.921 | 0.392 | 0.307 to 0.492 | 0.516 |

**Decisions, as set in advance**

1. **Outside its own dataset, the main network does not hold.** Its AUC is below 0.70.
2. **The full-photo network becomes the main one.** It is 0.201 better (0.126 to 0.286).
3. **Part of what the background network learned is also valid in another hospital.** Its AUC is above 0.70.

**Mistakes, out of 533 malignant and 691 benign photos**

| Network | Missed, threshold from validation | False alarms, same threshold | Missed when 97 false alarms are allowed |
|---|---|---|---|
| Lesion only | 26 | 634 | 383 |
| Full photo | 20 | 447 | 273 |
| Background only | 17 | 565 | 296 |
| ConvNeXt-Tiny | 21 | 400 | 264 |
| Two-layer network from 2022 | 43 | 668 | 490 |

- With the threshold from validation, few cancers are missed, but only because most benign photos raise an alarm: 65% for the full-photo network.
- At the false alarm rate used in validation (14%), the full-photo network misses 51% of the malignant photos, against 6% in validation.
- Cropping the photos instead of squeezing them changes little: 0.599 for lesion only and 0.787 for the full photo.
- Between 92% and 98% of the 46 actinic keratoses are called malignant.
- 19 of the 1,270 outlines used the central ellipse.

**What this does not settle**

- The background result has two possible explanations: real signs around the lesion, or a source clue that both datasets share. Entry 9 shows that HIBA has a source clue of its own.
- The lesion-only network depends on automatic outlines and on photos with a flat gray background. Its failure does not prove that the lesion itself carries little information.
- The lower results on confirmed cases may come from harder benign lesions, not only from worse networks.
- The full-photo network was not judged by the limits of decision 1, which were set for the main network.

**After the exam:** heat maps (activation times gradient) of four photos were made for illustration, with the full-photo and the 2022 networks. They did not inform any decision.

**Expectation that was wrong:** entry 8 made the lesion-only network the main model to avoid the shortcut. It did not make the model more general. It made it worse outside.

**Next:** train with photos from more than one source. The plan and its limits will be added here before that training.
