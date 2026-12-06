"""Write (and optionally upload) the Hugging Face model cards of the HemaReport repos."""
import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi

from src.common import PROMPTS

ROOT = Path(__file__).resolve().parents[2]
USER = "rayensn"

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

CARD = """---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
library_name: {{LIB}}
pipeline_tag: image-text-to-text
language:
- en
- fr
datasets:
- {{USER}}/hemareport-reports
tags:
- medical
- blood-cell
- bloodmnist
- vision-language
- qlora
- unsloth
---

# {{REPO}}

**Research / education only. Not a medical device. Not for clinical use.**

{{VARIANT}}

HemaReport classifies a single blood cell image (8 BloodMNIST classes) and writes a short morphology report in English or French, in a fixed format:
`LABEL:` the class, three observations (`FINDINGS:` in English, `OBSERVATIONS :` in French) and a `CONCLUSION:`.
It is a fine-tune of [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) with QLoRA.

Code, benchmark, error analysis and limits: https://github.com/RayenSansa03/hemareport

## Intended use

- Research, teaching and benchmarking of small vision-language models on a medical-style task.
- **Not** for diagnosis, triage or any decision about patients.

## How to use

{{USAGE}}

Prompts used for training and evaluation (use them as they are):

English:

````text
{{PROMPT_EN}}
````

French:

````text
{{PROMPT_FR}}
````

## Training

- Data: 1,200 BloodMNIST training images (150 per class, 224x224), each with an English and a French report ([dataset](https://huggingface.co/datasets/{{USER}}/hemareport-reports)).
- The reports were written by a teacher model (Gemma 4 through the Gemini API) that saw the image **and the true label**. They are a learned style, not an independent reading of the image.
- QLoRA (4-bit base) with Unsloth and TRL: LoRA rank 16, alpha 16, batch size 2, gradient accumulation 4, 2 epochs, learning rate 2e-4, seed 42. {{TRAIN_NOTE}}

## Evaluation

400 BloodMNIST test images never seen in training (50 per class), greedy decoding, 200 new tokens.

| Language | Accuracy |
|---|---|
| English | {{ACC_EN}} |
| French | {{ACC_FR}} |

With 400 images, the 95% confidence interval is about +-2.3 points. One training run, one seed.

## Limitations

- Trained on one dataset, one staining protocol and 224x224 images. In informal checks, images from other sources with a different stain were misclassified.
- The model always outputs a class and a confident report; it cannot say "I do not know". A wrong prediction produces a report that describes the wrong class.
- Most errors involve monocytes, lymphocytes, immature granulocytes and basophils.
- No clinical validation of any kind.

## License and attribution

- Model weights: Apache 2.0, derived from Qwen3.5-2B (Apache 2.0).
- Images: BloodMNIST from MedMNIST v2 (CC BY 4.0). J. Yang et al., Scientific Data, 2023. Original data: A. Acevedo et al., Data in Brief, 2020.
- Training reports were generated with Gemma 4 through the Gemini API and are subject to that service's terms.
"""

USAGE_MERGED = """```python
import torch
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor  # transformers >= 5

model_id = "{{USER}}/{{REPO}}"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.float32)
model.eval()

image = Image.open("cell.png").convert("RGB").resize((224, 224))
prompt = "..."  # the English or the French prompt below
messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
inputs = processor(text=[text], images=[image], add_special_tokens=False, return_tensors="pt")
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
print(processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
````"""

USAGE_ADAPTER = """```python
from unsloth import FastVisionModel

model, tokenizer = FastVisionModel.from_pretrained(
    model_name="{{USER}}/{{REPO}}", load_in_4bit=True,
)
FastVisionModel.for_inference(model)
# Build the chat with tokenizer.apply_chat_template and call model.generate(max_new_tokens=200,
# do_sample=False), as in the notebooks of the GitHub repository.
```"""

VARIANTS = {
    "hemareport-qwen35-2b-merged": {
        "lib": "transformers",
        "variant": "This repository holds the **merged 16-bit weights**. It is the model run by the demo Space.",
        "usage": USAGE_MERGED,
        "results": "hemareport_merged16.json",
        "train_note": "The vision tower was fine-tuned too. The adapter was merged into a 16-bit model afterwards.",
    },
    "hemareport-qwen35-2b-lora": {
        "lib": "peft",
        "variant": "This repository holds the **QLoRA adapter** (LoRA rank 16) to apply on the 4-bit Qwen3.5-2B base.",
        "usage": USAGE_ADAPTER,
        "results": "hemareport.json",
        "train_note": "The vision tower was fine-tuned too.",
    },
    "hemareport-qwen35-2b-lora-novision": {
        "lib": "peft",
        "variant": "This repository holds the **ablation adapter**: same training as the main adapter, but with the vision tower frozen.",
        "usage": USAGE_ADAPTER,
        "results": "hemareport_novision.json",
        "train_note": "The vision tower was frozen (ablation).",
    },
}


def build(repo, cfg):
    data = json.loads((ROOT / "results" / cfg["results"]).read_text(encoding="utf-8"))
    text = CARD.replace("{{USAGE}}", cfg["usage"])
    for key, value in {
        "{{LIB}}": cfg["lib"], "{{VARIANT}}": cfg["variant"], "{{TRAIN_NOTE}}": cfg["train_note"],
        "{{ACC_EN}}": f"{data['en']['accuracy']:.3f}", "{{ACC_FR}}": f"{data['fr']['accuracy']:.3f}",
        "{{PROMPT_EN}}": PROMPTS["en"], "{{PROMPT_FR}}": PROMPTS["fr"],
        "{{REPO}}": repo, "{{USER}}": USER,
    }.items():
        text = text.replace(key, value)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--push", action="store_true", help="upload the cards (default: preview only)")
    args = parser.parse_args()
    preview = ROOT / "build_cards"
    preview.mkdir(exist_ok=True)
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    for repo, cfg in VARIANTS.items():
        text = build(repo, cfg)
        (preview / f"{repo}.md").write_text(text, encoding="utf-8")
        print("preview:", preview / f"{repo}.md")
        if args.push:
            api.upload_file(
                path_or_fileobj=text.encode("utf-8"), path_in_repo="README.md",
                repo_id=f"{USER}/{repo}", repo_type="model", commit_message="Add model card",
            )
            print("uploaded model card to", f"{USER}/{repo}")


if __name__ == "__main__":
    main()
