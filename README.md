# HemaReport

Fine-tuning a small vision-language model (Qwen3.5-2B) to look at a blood cell image, name its type and write a short morphology report in English or French.

> **Research / education only. Not a medical device. Not for clinical use.**

**Status:** work in progress.

## What it does

Given a blood cell image (BloodMNIST, 8 classes, 224x224), the model answers with:

- `LABEL:` the cell class,
- `FINDINGS:` (EN) or `OBSERVATIONS :` (FR) a few bullet points describing the cell,
- `CONCLUSION:` a sentence that must agree with the label.

## How it works

1. **Data:** 1,200 training images (150 per class), 80 for validation, 400 for test, with a fixed seed.
2. **Teacher reports:** a larger model (Gemma 4 through the Gemini API) writes one EN and one FR report per image while seeing the true label ("label-conditioned distillation"). Reports are checked automatically.
3. **Fine-tuning:** QLoRA with Unsloth on the student model (Qwen3.5-2B).
4. **Evaluation:** accuracy, macro-F1, confusion matrix, label/report consistency, EN/FR agreement, BERTScore against teacher reports. Compared with zero-shot Qwen3.5-2B, zero-shot MedGemma 1.5 4B and two ResNet-18 classifiers.
5. **Demo:** a Gradio app on Hugging Face Spaces.

## Repository layout

- `src/`: shared code, data preparation, baselines, evaluation.
- `notebooks/`: Colab and Kaggle notebooks (baselines, fine-tuning).
- `results/`: metrics, predictions and figures.

Results, model, dataset and demo links will be added when the project is finished.
