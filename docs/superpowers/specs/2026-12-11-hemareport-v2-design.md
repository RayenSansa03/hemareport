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
