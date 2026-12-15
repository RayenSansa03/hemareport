# HemaReport v2 - design

Date: 2026-12-11. Status: draft, waiting for approval.

## Intent and why

v1 reaches 94.3 % (EN) on the BloodMNIST test set but only 3/10 (EN) and 4/10 (FR) on
10 Raabin-WBC images, and it never says "I do not know". v2 must (a) generalise better to a
different stain/acquisition and (b) abstain instead of writing a confident report for the
wrong class. Both are measured on a real external set, not on 10 images.

## Goals

1. A larger external evaluation set (about 50 Raabin-WBC images per class, 5 classes, about 250 images).
2. Colour/acquisition augmentation at training time (v2 model).
3. Abstention: output `uncertain` when the model is not confident.
4. A fair v1 vs v2 comparison (same prompts, greedy decoding, 200 new tokens, paired McNemar, Wilson CIs).

## Non-goals

- No new training data (no Raabin or other external images in training).
- No new teacher reports (no Gemini quota needed).
- No change of base model, LoRA settings, epochs or learning rate.
- No claim about erythroblast, immature granulocyte, platelet on external data (Raabin has none).
- Nothing clinical.

## Anti-goals (a failure even if numbers look fine)

- Any tuning on the sealed external test split.
- An abstention rule that refuses almost everything (in-domain coverage must stay high).
- In-domain accuracy dropping beyond noise to buy external accuracy.
- Raabin (CC BY-NC 4.0) images leaking into the training set or the public repo.

## Constraints

- Free Kaggle T4, Unsloth + TRL, 224x224 images.
- External images stay in the private HF dataset `rayensn/hemareport-external`; only results are published.
- Single seed 42 for comparability with v1 (a second seed only if time allows, to gauge noise).
- The user runs git (add, commit, push) manually; nothing here touches git.

## Approaches considered

**Abstention**
- A. Post-hoc confidence threshold on the class tokens, no retraining. Cheap, works on v1 too,
  threshold calibrated on external calibration data. Weakness: the model's confidence may be
  poorly calibrated off-domain. **Chosen first.**
- B. Train an `uncertain` target using hard or out-of-domain examples. Needs OOD data we
  deliberately keep out of training, and changes the training target (confounds the
  augmentation comparison). Only if A is clearly insufficient.
- C. Both at once. Rejected: cannot tell which one helped.

**Augmentation**
- A. On-the-fly per-sample colour jitter, blur and noise, same number of examples as v1.
  Isolates the effect of augmentation. **Chosen.**
- B. Add augmented copies on top of v1's data (more steps). Confounds data volume with augmentation.
- C. Stain-normalisation or stain-transfer models. Heavier, extra dependency. Out of scope.

## Design

**External set.** About 250 images, 5 classes, split per class with seed 42 into
- calibration (about 20 per class): used only to choose the abstention threshold and look at errors;
- sealed test (about 30 per class, about 150 images): evaluated once per final model, never used to choose anything.
Plus a diagnostic set: the existing BloodMNIST test images with colour altered (hue/saturation/contrast),
to check whether stain shift explains the failures.

**Augmentation (training).** Seeded per-image perturbation of hue, saturation, brightness, contrast,
plus light blur and noise, applied with probability about 0.8. The number of examples,
languages, hyperparameters and seed are unchanged from v1.

**Abstention (inference wrapper).** Confidence = probability of the predicted class among the
8 class names at the label position, normalised across the 8 classes. Below a threshold the
output is a fixed `LABEL: uncertain` message (EN/FR) instead of a report. The threshold is
chosen on the calibration split so that in-domain (BloodMNIST validation) coverage stays at or above 90 %.

**Order of work**
1. Prepare the external splits, run v1 on them, and apply abstention to v1. This gives a baseline and tests abstention with no retraining.
2. Colour-shift diagnostic on BloodMNIST.
3. Train v2 with augmentation, evaluate in-domain and external.
4. Final evaluation of v1, v2, v1+abstention, v2+abstention on the sealed test.

**Metrics.** Accuracy and Wilson 95 % CI (in-domain and external, EN and FR); for abstention,
coverage, accuracy when answering, and the share of wrong answers that were caught; McNemar for v1 vs v2.

**Success criteria.**
- v2 better than v1 on the sealed external test (reported with CI, paired test).
- In-domain accuracy within about 2 points of v1 (94.3 % EN).
- Abstention: accuracy when answering above raw accuracy, with the coverage reported, and in-domain coverage at or above 90 %.
If these are not met, the result is reported as-is in the README.

## Testing

Unit tests (pytest, no GPU): split disjointness and per-class counts, augmentation determinism
under a seed, confidence score on the class names, threshold logic. Model runs happen in notebooks on Kaggle.

## Left to the builder (my calls, to check)

- Exact augmentation ranges and the per-image seeding scheme.
- How to compute the confidence for multi-token class names (for example `immature_granulocyte`).
- Where code lives: new `src/train/` and `src/eval/` modules rather than only notebooks.
- Whether to run a second seed.
- How `uncertain` is shown in the demo Space.

## Update 2026-12-11: first v1 results change the plan

v1 scored on the external set (notebook 11): sealed test 0.320 EN (48/150) and 0.373 FR (56/150),
barely above the 20 % chance level of 5 classes; BloodMNIST test 0.943 / 0.938 (unchanged).
The three colour shifts (per-channel gains) did **not** hurt v1 (0.94-0.95 on the shifted images),
so a global colour cast does not explain the failure. Looking at the images: in Raabin-WBC the cell
is much smaller in the frame (575 px images, many red cells around it) and the nuclei are magenta
rather than blue-violet.

Decision (user, 2026-12-11): before training v2, test the scale hypothesis with a zoom-out
diagnostic (`zoomout70`, `zoomout50`: the BloodMNIST image shrunk into the centre of the frame on a
flat background colour). If v1 drops on these, the v2 augmentation must include scale / zoom, not
only colour. The augmentation design (Design section) is on hold until that result is in.

## Update 2026-12-14: zoom-out result and final v2 augmentation

Zoom-out diagnostic on v1 (80 BloodMNIST test images per row, notebook 11):

| Shift | EN | FR |
|---|---|---|
| colour (warm / cool / magenta) | 0.94-0.95 | 0.95 |
| zoomout70 | 0.850 | 0.812 |
| zoomout50 | 0.713 | 0.700 |

Scale is a real weakness of v1 (about -10 to -14 points at 70 %, -24 points at 50 %; about +-10
points of uncertainty with 80 images), but it does not explain all of the 0.32 on Raabin-WBC.
Colour alone would not have fixed it.

Decision (user, 2026-12-14): v2 augmentation = zoom-out + colour. Each training image is
augmented once, deterministically (seed 42, key `<idx>:<lang>`):
- zoom-out with probability 0.7, scale drawn in [0.4, 1.0], flat plasma-coloured background
  (same function as the diagnostic, `src.train.augment.zoom_out`);
- colour / blur / noise with probability 0.8, hue range widened to +-30 degrees (my call: Raabin
  nuclei are magenta, BloodMNIST ones blue-violet; not a measured value).
Everything else in training is unchanged from v1.

Caveat: the training zoom-out is the same transform as the diagnostic zoom-out, so v2 will improve
on the diagnostic almost by construction. Only the sealed Raabin-WBC test counts to judge v2.

## Result 2026-12-15: v2 does not meet the criteria

Sealed Raabin test (150 images): v1 0.320 EN / 0.373 FR, v2 0.300 / 0.307 (McNemar EN p = 0.45,
FR p = 0.006 in favour of v1). BloodMNIST test: v1 0.943 / 0.938, v2 0.915 / 0.910 (EN p = 0.027,
FR p = 0.061). v2 fixes the zoom-out diagnostic (0.96 / 0.93-0.94) but not Raabin. v1 and v2 make
nearly the same errors (eosinophil to neutrophil, lymphocyte to platelet / erythroblast).
Criteria not met: v2 does not beat v1 externally, in-domain loss is about 3 points (limit 2).
Abstention (threshold from calibration + validation): Raabin accuracy when answering 0.415 / 0.396
at coverage 0.55 / 0.61; BloodMNIST test 0.994 / 0.985 at coverage 0.82 / 0.86 (the 0.90
coverage holds on the 80 validation images only). v2 + abstention gives the same numbers.
Decision (user, 2026-12-15): keep v1 deployed, report as-is in the README; training with Raabin
images is a possible, separate project. Note: the earlier chat summary said "about 10 % abstention"
in-domain; the measured test value is 14-18 %.
