"""Write (and optionally upload) the dataset cards of the HemaReport Hugging Face datasets."""
import argparse
import os
import re
from pathlib import Path

import yaml
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
USER = "rayensn"

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

LICENSE_BLOCK = """## License and attribution

- Dataset: CC BY 4.0.
- Images: BloodMNIST from MedMNIST v2 (CC BY 4.0). J. Yang et al., *MedMNIST v2*, Scientific Data, 2023. Original data: A. Acevedo et al., *A dataset of microscopic peripheral blood cell images for development of automatic recognition systems*, Data in Brief, 2020.
"""

REPORTS_BODY = """# HemaReport reports

**Research / education only. Not a medical device. Not for clinical use.**

Short morphology reports in English and French for BloodMNIST blood cell images (8 classes, 224x224), used to fine-tune
[HemaReport](https://github.com/RayenSansa03/hemareport).

## Content

| Split | Rows | Images x languages |
|---|---|---|
| `train` | 2,400 | 1,200 images x 2 |
| `validation` | 160 | 80 images x 2 |
| `test_ref` | 320 | 160 images x 2 (teacher references for text similarity only) |

Columns: `image`, `idx` (image identifier, the same image has the same `idx` in both languages), `label` (true class),
`lang` (`en` or `fr`), `prompt`, `answer` (the report), `teacher_model`.

Report format: `LABEL:` the class, three observations (`FINDINGS:` in English, `OBSERVATIONS :` in French) and a `CONCLUSION:`.

## How it was made

A teacher model (Gemma 4 through the Gemini API) received each image **together with its true label** and wrote the report
("label-conditioned distillation"). The images come from fixed splits of BloodMNIST (seed 42).

## Limitations

- The teacher saw the label, so the reports reflect the class, not an independent reading of the image. Do not use them as ground truth for morphology.
- The text is standardized (similar phrasing within a class).
- The reports have not been reviewed by a hematologist.
- Not for clinical use.

""" + LICENSE_BLOCK + """- Reports: generated with Gemma 4 through the Gemini API. Google's Gemini API Additional Terms of Service (version effective March 23, 2026, read on December 6, 2026) apply to that generation: Google does not claim ownership of generated content, and the terms forbid building models that compete with the service and any clinical or medical-advice use.
"""

TEST_BODY = """# HemaReport test set

**Research / education only. Not a medical device. Not for clinical use.**

The 400 BloodMNIST test images (50 per class, 224x224, seed 42) used to evaluate
[HemaReport](https://github.com/RayenSansa03/hemareport). They were never used for training or validation.

Columns: `image`, `label` (true class), `idx` (image identifier, joins with the predictions and with
[`{user}/hemareport-reports`](https://huggingface.co/datasets/{user}/hemareport-reports)), `teacher_ref` (true for the 160 images that
have teacher reference reports in the `test_ref` split of that dataset).

""" + LICENSE_BLOCK

CARDS = {
    "hemareport-reports": {
        "pretty_name": "HemaReport reports",
        "task_categories": ["image-text-to-text", "image-classification"],
        "body": REPORTS_BODY,
    },
    "hemareport-test": {
        "pretty_name": "HemaReport test set",
        "task_categories": ["image-classification"],
        "body": TEST_BODY.replace("{user}", USER),
    },
}


def split_card(text):
    match = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n", text, re.S)
    if not match:
        return {}
    return yaml.safe_load(match.group(1)) or {}


def build(api, repo, cfg):
    meta = {}
    try:
        path = hf_hub_download(f"{USER}/{repo}", "README.md", repo_type="dataset", token=api.token)
        meta = split_card(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        print("no existing card for", repo, "->", type(exc).__name__)
    meta.update({
        "license": "cc-by-4.0",
        "language": ["en", "fr"],
        "pretty_name": cfg["pretty_name"],
        "task_categories": cfg["task_categories"],
        "tags": ["medical", "blood-cell", "bloodmnist"],
    })
    front = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{front}\n---\n\n{cfg['body']}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--push", action="store_true", help="upload the cards (default: preview only)")
    args = parser.parse_args()
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    preview = ROOT / "build_cards"
    preview.mkdir(exist_ok=True)
    for repo, cfg in CARDS.items():
        text = build(api, repo, cfg)
        (preview / f"dataset_{repo}.md").write_text(text, encoding="utf-8")
        print("preview:", preview / f"dataset_{repo}.md")
        if args.push:
            api.upload_file(
                path_or_fileobj=text.encode("utf-8"), path_in_repo="README.md",
                repo_id=f"{USER}/{repo}", repo_type="dataset", commit_message="Add dataset card",
            )
            print("uploaded dataset card to", f"{USER}/{repo}")


if __name__ == "__main__":
    main()
