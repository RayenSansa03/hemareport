# HemaReport v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Git rule (user's instruction):** the assistant never runs `git add`, `commit` or `push`. Every "Checkpoint" step ends with the list of changed files; the user commits and pushes. Kaggle notebooks `git clone` the GitHub repo, so **the user must push before running any notebook step**.

**Goal:** Measure v1 on a real external set (about 250 Raabin-WBC images), add colour augmentation (v2 model) and a confidence-based `uncertain` answer, and compare v1 and v2 fairly.

**Architecture:** Pure, unit-tested Python modules (splits, augmentation, abstention logic, report) in `src/`. GPU work (scoring, training, merging) stays in numbered Kaggle notebooks that import those modules. Abstention is a post-hoc wrapper around the model's class log-probabilities, so it works on v1 and v2 without retraining.

**Tech Stack:** Python, pytest, PIL/numpy/pandas, Unsloth + TRL + transformers 5.2.0 on a Kaggle T4 (unchanged from notebooks 05/09/10).

**Spec:** `docs/superpowers/specs/2026-12-11-hemareport-v2-design.md`

## Global Constraints

- Classes are `src.common.CLASSES` (8 names, underscores). The external set only has 5: basophil, eosinophil, lymphocyte, monocyte, neutrophil.
- Same prompts (`src.common.PROMPTS`), greedy decoding, `max_new_tokens=200` for every model.
- Seed 42 everywhere. v2 keeps v1's hyperparameters: LoRA r=16, alpha=16, batch 2 x accumulation 4, 2 epochs, lr 2e-4, 1,200 training images x 2 languages = 2,400 examples.
- No external (Raabin) image enters training. The sealed external test split is never used to choose a threshold, a range or a model.
- External images stay in the private HF dataset `rayensn/hemareport-external`; only results are published. Raabin-WBC is CC BY-NC 4.0.
- Abstention: answer only if confidence >= threshold; the threshold keeps BloodMNIST validation coverage >= 0.90.
- Success criteria (spec): v2 beats v1 on the sealed external test (Wilson CI, paired McNemar); in-domain accuracy within about 2 points of v1 (94.3 % EN); accuracy-when-answering above raw accuracy with coverage reported. If not met, report as-is.

## Review Focus

1. An external file whose class is not one of the 5 (for example `platelet__01.png`) must stop the split with a clear error, not be silently included (Task 1).
2. A class with very few external images (1 or 2) must not produce an empty calibration or test part silently (Task 1).
3. No threshold can satisfy coverage >= 0.90, or zero external calibration items are answered: clear error, never a silent default (Task 2).
4. Missing class, NaN or -inf log-probabilities, and multi-token class names (`immature_granulocyte`) must not crash or yield NaN confidence (Task 2).
5. Augmentation must preserve size and RGB mode, never overflow uint8, and return the image unchanged when probability is 0 (Task 4).
6. v1 and v2 records covering different images must fail the comparison loudly instead of being truncated (Task 6).

---

### Task 1: External split builder

**Files:**
- Create: `src/data/external_splits.py`
- Test: `tests/test_external_splits.py`
- Output (by CLI): `data/splits/external.csv` (columns `file,label,part`; part is `calib` or `test`)

**Interfaces:**
- Produces:
  - `EXTERNAL_CLASSES: list[str]` = the 5 classes above.
  - `list_external_files(ext_dir: Path) -> list[tuple[str, str]]`: `(file name, label)` from `<class>__<nn>.<png|jpg|jpeg>`; label uses underscores.
  - `make_external_splits(items: list[tuple[str, str]], calib_fraction: float = 0.4, seed: int = 42) -> pandas.DataFrame` with columns `file,label,part`.
  - `find_duplicate_sources(sources_csv: Path) -> list[str]`: `source_url` values appearing more than once.

- [ ] **Step 1: Write the failing tests** in `tests/test_external_splits.py`:
  - `test_parts_are_disjoint_and_cover_everything`: 50 items per class x 5; `calib` + `test` sets are disjoint and their union is all files.
  - `test_per_class_counts`: with 50 per class, each class has exactly 20 `calib` and 30 `test`.
  - `test_deterministic`: same input and seed gives an identical DataFrame; a different seed gives a different `calib` set.
  - `test_unknown_class_rejected`: item `("platelet__01.png", "platelet")` raises `ValueError` matching `"platelet"`.
  - `test_tiny_class`: a class with 2 images gives 1 `calib` and 1 `test`; a class with 1 image raises `ValueError`.
  - `test_duplicate_sources`: a CSV with the same `source_url` twice returns that URL once.
- [ ] **Step 2: Run** `pytest tests/test_external_splits.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the three functions in `src/data/external_splits.py`. Split per class with a seeded `numpy.random.default_rng`; `calib` size is `round(calib_fraction * n)` clamped to `[1, n-1]`. Add a `main()` that reads `data/external`, checks `data/external/sources.csv` for duplicates (exit with a message if any), prints per-class part counts and writes `data/splits/external.csv`.
- [ ] **Step 4: Run** `pytest tests/test_external_splits.py -v`. Expected: PASS.
- [ ] **Step 5: Checkpoint.** Tell the user: put about 50 images per class in `data/external/` (name `<class>__<nn>.<ext>`, add rows to `sources.csv`; the 10 existing images count towards the 50), then run `python -m src.data.external_splits` and `python -m src.eval.upload_external` (private HF upload; its class list is the 8-name one and still works). Changed files: `src/data/external_splits.py`, `tests/test_external_splits.py`, `data/splits/external.csv` (after the user ran it).

### Task 2: Abstention logic and Wilson interval

**Files:**
- Create: `src/eval/stats.py`, `src/eval/abstain.py`
- Test: `tests/test_stats.py`, `tests/test_abstain.py`

**Interfaces:**
- Consumes: `src.common.CLASSES`, `src.common.classes_in_text`.
- Produces:
  - `stats.wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]`.
  - `abstain.class_probs(logprobs: dict[str, float]) -> dict[str, float]`: softmax over the 8 `CLASSES`; raises `ValueError` if a class key is missing or all values are non-finite; a `-inf` value gives probability 0.
  - `abstain.confidence(logprobs: dict[str, float]) -> tuple[str, float]`: `(argmax class, its probability)`; ties resolved by `CLASSES` order.
  - `abstain.choose_threshold(calib: list[tuple[bool, float]], indomain_conf: list[float], min_coverage: float = 0.90) -> float`: `calib` is `(is_correct, confidence)` of external calibration items. Candidates are all distinct confidences in `calib` and `indomain_conf`. A candidate is valid if the share of `indomain_conf >= t` is at least `min_coverage` and at least one calib item has `confidence >= t`. Returns the valid candidate with the highest accuracy-when-answering on `calib`; ties go to the lowest threshold. Raises `ValueError` if none is valid.
  - `abstain.abstention_metrics(correct: list[bool], conf: list[float], threshold: float) -> dict` with keys `n`, `n_answered`, `coverage`, `acc_answered` (None if nothing answered), `wrong_caught_share` (share of wrong items that were abstained; None if no wrong item).
  - `abstain.UNCERTAIN_TEXT: dict[str, str]` (keys `en`, `fr`), starting with `LABEL: uncertain`, containing no class name in either language.
  - `abstain.apply_abstention(record: dict, threshold: float) -> dict`: copy of a score record plus `confidence`, `answered` (bool), `pred_final` (the class, or `"uncertain"`) and `output_final` (original output or `UNCERTAIN_TEXT[record["lang"]]`).

- [ ] **Step 1: Write the failing tests.**
  - `test_stats.py::test_wilson`: `wilson_interval(3, 10)` is about `(0.108, 0.603)` (tolerance 0.005), matching the README's 11-60 %; `wilson_interval(0, 0)` returns `(0.0, 1.0)`.
  - `test_abstain.py`: `test_class_probs_sum_to_one`; `test_confidence_multitoken_class` (logprob of `immature_granulocyte` highest returns that class); `test_missing_class_raises`; `test_neg_inf_is_zero_prob`; `test_all_nan_raises`; `test_choose_threshold_respects_coverage` (a synthetic case where the best-accuracy threshold would cut in-domain coverage below 0.90 and a lower one is returned); `test_choose_threshold_raises_when_impossible`; `test_metrics` (hand-computed coverage, accuracy-when-answering, wrong_caught_share); `test_uncertain_text_has_no_class_name` (uses `classes_in_text`); `test_apply_abstention_below_and_above`.
- [ ] **Step 2: Run** `pytest tests/test_stats.py tests/test_abstain.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** both modules to the signatures above (numpy softmax with max-subtraction for stability; answer rule is `confidence >= threshold`).
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Checkpoint.** List changed files for the user to commit.

### Task 3: Class scoring on a loaded model (GPU)

**Files:**
- Create: `src/eval/class_scoring.py`

**Interfaces:**
- Consumes: Unsloth-style `model`, `tokenizer` as in notebooks 09/10 (`tokenizer(images=..., text=..., add_special_tokens=False, return_tensors="pt")`), `src.common.CLASSES`.
- Produces: `score_classes(model, tokenizer, image: PIL.Image.Image, prompt: str) -> dict[str, float]`: for each class, the summed log-probability of the tokens of `"LABEL: " + class` after the chat-templated prompt (teacher forcing, one forward pass per class, `torch.inference_mode`). Keys are exactly `CLASSES`. Class names are tokenised in the context after `"LABEL: "` so multi-token names are handled.

- [ ] **Step 1: Implement** `score_classes` (import `torch` inside the function so tests that import `src.eval` need no GPU).
- [ ] **Step 2: Verify later, in Task 5** (needs a GPU): on the BloodMNIST validation set, `argmax(score_classes)` must equal the generated `pred` for at least 98 % of images. If lower, stop and report; do not tune around it.
- [ ] **Step 3: Checkpoint.** List changed files. This module has no unit test by design (the model is the dependency); Task 5 is its check.

### Task 4: Training augmentation and diagnostic shifts

**Files:**
- Create: `src/train/__init__.py`, `src/train/augment.py`, `src/eval/shifts.py`
- Test: `tests/test_augment.py`, `tests/test_shifts.py`

**Interfaces:**
- Produces:
  - `augment.AugmentConfig` dataclass, defaults: `p=0.8`, `hue_deg=20.0` (rotation drawn in +-20), `saturation=(0.6, 1.4)`, `brightness=(0.8, 1.2)`, `contrast=(0.8, 1.2)`, `blur_prob=0.3`, `blur_radius=(0.0, 1.0)`, `noise_std=(0.0, 6.0)` (on the 0-255 scale).
  - `augment.augment_image(img: Image.Image, key: str, seed: int, config: AugmentConfig = AugmentConfig()) -> Image.Image`: deterministic given `(key, seed)` via `numpy.random.default_rng([seed, zlib.crc32(key.encode())])`; with probability `config.p` applies hue rotation (through HSV), saturation, brightness and contrast, then optional blur and Gaussian noise; clips to 0-255; returns RGB of the same size.
  - `shifts.SHIFT_PRESETS: dict[str, tuple[float, float, float]]`: per-channel gains `warm=(1.10, 1.00, 0.85)`, `cool=(0.85, 1.00, 1.10)`, `magenta=(1.10, 0.85, 1.05)`.
  - `shifts.apply_shift(img: Image.Image, preset: str) -> Image.Image`: multiply channels by the gains, clip, RGB.

- [ ] **Step 1: Write the failing tests.**
  - `test_augment.py`: `test_same_key_same_output`; `test_different_key_different_output` (on a textured 224x224 test image); `test_p_zero_is_identity` (`config.p=0`, arrays equal); `test_size_and_mode_preserved`; `test_no_overflow_on_extremes` (all-black and all-white images stay within 0-255 and keep dtype uint8); `test_seed_changes_output`.
  - `test_shifts.py`: `test_warm_raises_red_lowers_blue` (mean R up, mean B down on a gray image); `test_unknown_preset_raises` (`KeyError` or `ValueError`); `test_clipping`.
- [ ] **Step 2: Run** `pytest tests/test_augment.py tests/test_shifts.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** both modules (PIL `ImageEnhance`, `ImageFilter.GaussianBlur`, numpy for noise and channel gains). Note for the report: the diagnostic shifts are per-channel gains, a different parameterisation from the augmentation but not fully independent of it; the sealed Raabin test stays the primary evidence.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Checkpoint.** List changed files; remind the user to push before Task 5.

### Task 5: Scoring notebook and v1 baseline (GPU, user runs)

**Files:**
- Create: `notebooks/11_score_model.ipynb`
- Output (committed by the user): `results/scores/<RUN_NAME>_en.jsonl`, `results/scores/<RUN_NAME>_fr.jsonl`

**Interfaces:**
- Consumes: `class_scoring.score_classes`, `shifts.apply_shift`, `parse_label`, `data/splits/external.csv`, HF datasets `hemareport-test`, `hemareport-reports` (validation split) and `hemareport-external` (as in notebooks 09/10).
- Produces: one JSON object per line, keys `part`, `key`, `label`, `lang`, `output`, `pred`, `logprobs` (dict of the 8 classes). `part` is one of `val` (80 BloodMNIST validation images), `test` (400), `ext_calib`, `ext_test`, `shift_warm`, `shift_cool`, `shift_magenta` (first 25 test images per class, shifted). `key` is the image `idx` as a string for BloodMNIST and the file name for external images.

- [ ] **Step 1: Create the notebook** by copying the setup cells of `notebooks/10_external_test.ipynb` (install, `nvidia-smi`, secrets, `git clone`). Parameters: `ADAPTER_ID`, `RUN_NAME` (v1: `hemareport_merged16`, i.e. `rayensn/hemareport-qwen35-2b-merged`). Model loaded with `load_in_4bit=False`. For every part and language: generate with the notebook-10 `generate_batch` (greedy, 200 tokens), then call `score_classes` on the same image and prompt; append records, skipping `(part, key)` pairs already written so a cut session resumes. External parts select rows of the HF dataset by joining `file` against `data/splits/external.csv`.
- [ ] **Step 2: Add a final check cell** printing, per part and language, accuracy of generated `pred`, and the agreement between `pred` and `argmax(logprobs)`. Expected: agreement >= 98 % on `val` (Task 3 criterion).
- [ ] **Step 3 (user):** push the repo, run the notebook on Kaggle for v1, download `results/scores/*.jsonl` into the repo.
- [ ] **Step 4: Checkpoint.** List the two score files for the user to commit.

### Task 6: Report script (comparison, threshold, tables)

**Files:**
- Create: `src/eval/v2_report.py`
- Test: `tests/test_v2_report.py`
- Output: `results/v2_comparison.json`, `results/v2_table.md`

**Interfaces:**
- Consumes: score files from Task 5, `stats.wilson_interval`, `abstain.*`, `compare_models.mcnemar_exact(only_a: int, only_b: int) -> float`, `src.common.parse_label`.
- Produces:
  - `load_scores(path: Path) -> list[dict]`.
  - `evaluate_run(records: list[dict]) -> dict`: for one run and one language, picks the threshold with `choose_threshold` from the `ext_calib` records (correct = `pred == label`, confidence from `abstain.confidence(logprobs)`) and the `val` confidences; then, for parts `test`, `ext_test`, `shift_*`, returns raw accuracy with Wilson CI and `abstention_metrics` at that threshold. Never reads `ext_test` before the threshold is fixed.
  - `compare_runs(a: list[dict], b: list[dict], part: str) -> dict`: paired McNemar between two runs on the same keys; raises `ValueError` if the key sets differ.
  - CLI: `python -m src.eval.v2_report --v1 hemareport_merged16 [--v2 hemareport_v2_merged16]` writes the JSON and a markdown table (rows: v1, v1+abstention, v2, v2+abstention; columns: external accuracy EN/FR with CI, coverage, accuracy when answering, in-domain accuracy EN/FR, shift accuracies).

- [ ] **Step 1: Write the failing tests** with small synthetic record lists:
  - `test_threshold_chosen_without_ext_test` (changing `ext_test` records does not change the returned threshold).
  - `test_evaluate_run_numbers` (hand-computed accuracy, Wilson interval, coverage on a 10-record case).
  - `test_compare_runs_mcnemar` (known discordant counts give the `mcnemar_exact` p-value).
  - `test_compare_runs_key_mismatch_raises`.
  - `test_markdown_has_all_rows` (the table text contains the four row labels when v2 is given and two when it is not).
- [ ] **Step 2: Run** `pytest tests/test_v2_report.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the functions and the CLI.
- [ ] **Step 4: Run** `pytest -v` (the whole suite). Expected: PASS.
- [ ] **Step 5 (v1 baseline):** run `python -m src.eval.v2_report --v1 hemareport_merged16` on the real score files. Report to the user: v1 external accuracy on 150 sealed images, the diagnostic table (does a colour shift alone reproduce the failure?), and v1+abstention numbers. This is the decision point: if v1+abstention already meets the abstention criterion, say so.
- [ ] **Step 6: Checkpoint.** List changed files and the two result files.

### Task 7: v2 training and merge notebooks (GPU, user runs)

**Files:**
- Create: `notebooks/12_train_v2_augment.ipynb`, `notebooks/13_merge_v2.ipynb`

**Interfaces:**
- Consumes: `augment.augment_image`, `AugmentConfig`.
- Produces: private HF repos `rayensn/hemareport-v2-qwen35-2b-lora` (adapter) and `rayensn/hemareport-v2-qwen35-2b-merged` (16-bit), plus `train_log.json`.

- [ ] **Step 1: Create notebook 12** as a copy of `notebooks/05_train_qlora.ipynb` with only these changes: `ADAPTER_ID = f"{HF_USER}/hemareport-v2-qwen35-2b-lora"`; add the repo `git clone` / `sys.path` cell from notebook 09; in the cell that builds `train_data`, replace the image by `augment_image(row["image"].convert("RGB"), key=f'{row["idx"]}:{row["lang"]}', seed=SEED)` (validation data stays un-augmented); print one before/after pair for a visual check. Everything else (LoRA, SFTConfig, seed 42, 2 epochs) is unchanged so the comparison isolates augmentation.
- [ ] **Step 2: Create notebook 13** as the merge-only cells of `notebooks/09_merge_and_eval.ipynb` (`LORA_ID` is the v2 adapter, `ADAPTER_ID` ends with `-merged`); no generation here, scoring is Task 8.
- [ ] **Step 3 (user):** push, run 12 then 13 on Kaggle.
- [ ] **Step 4: Checkpoint.** List the two notebooks and `results/train_log.json` renamed to `results/train_log_v2.json` if the user downloads it.

### Task 8: v2 evaluation, final report, README

**Files:**
- Modify: `README.md`; Create: `results/scores/hemareport_v2_merged16_{en,fr}.jsonl`
- Optional, only if criteria are met: Modify `app/app.py`

- [ ] **Step 1 (user):** run notebook 11 with `ADAPTER_ID = rayensn/hemareport-v2-qwen35-2b-merged`, `RUN_NAME = hemareport_v2_merged16`; add the score files to the repo.
- [ ] **Step 2:** run `python -m src.eval.v2_report --v1 hemareport_merged16 --v2 hemareport_v2_merged16`. Check the success criteria from Global Constraints one by one and state which hold. Do not change thresholds or ranges after seeing `ext_test`.
- [ ] **Step 3:** update `README.md`: results table row for v2, a "v2: external check and abstention" section with the sealed-test numbers, CI and McNemar p-values, and revise the Limitations ("The model has no way to say I do not know", "This was not tested" for the stain explanation, training image size) to match what was measured. Keep the CC BY-NC note and "images private".
- [ ] **Step 4 (only if v2 or abstention meets the criteria):** in `app/app.py` after `run_live` generates its answer, compute the confidence with `score_classes`, load the threshold from `results/v2_comparison.json`, and show `UNCERTAIN_TEXT[lang]` plus the low-confidence note instead of the report when below it. Keep the examples tab unchanged.
- [ ] **Step 5: Checkpoint.** List all changed files for the user to commit and push. Close by running `pytest` and reporting the result.

---

## Self-review notes

- Spec coverage: external set (Task 1, 5), augmentation (4, 7), abstention (2, 3, 5, 6), fair comparison with Wilson and McNemar (6, 8), diagnostic (4, 5, 6), tests (1, 2, 4, 6), builder calls: hue/ranges and seeding (4), multi-token confidence (3), code location `src/` (all), second seed (not planned; add a rerun of Tasks 7-8 with another seed only if the v1/v2 gap is within noise), `uncertain` in the demo (8, optional).
- Names used across tasks: `score_classes`, `confidence`, `choose_threshold`, `abstention_metrics`, `apply_abstention`, `augment_image`, `apply_shift`, `evaluate_run`, `compare_runs` are defined once and reused unchanged.
