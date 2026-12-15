"""Upload the demo to the private Hugging Face Space."""
import os
import shutil
import tempfile
from pathlib import Path

import gradio
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
SPACE_ID = "rayensn/hemareport"

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

README = f"""---
title: HemaReport
colorFrom: red
colorTo: indigo
sdk: gradio
sdk_version: {gradio.__version__}
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Blood cell classification + morphology report (EN/FR)
---

# HemaReport

Blood cell classification (BloodMNIST, 8 classes) with a short morphology report in English or French,
from a fine-tuned Qwen3.5-2B (QLoRA).

**Research / education only. Not a medical device. Not for clinical use.**

Code and benchmark: https://github.com/RayenSansa03/hemareport
"""

REQUIREMENTS = """transformers==5.2.0
torch==2.8.0
torchvision==0.23.0
pillow
"""


def stage(out: Path) -> None:
    """Copy everything the Space needs into `out` (no upload)."""
    shutil.copy(ROOT / "app" / "app.py", out / "app.py")
    shutil.copy(ROOT / "app" / "abstention.json", out / "abstention.json")
    shutil.copytree(ROOT / "app" / "examples", out / "examples")
    (out / "src" / "eval").mkdir(parents=True)
    shutil.copy(ROOT / "src" / "common.py", out / "src" / "common.py")
    for name in ("abstain.py", "class_scoring.py"):
        shutil.copy(ROOT / "src" / "eval" / name, out / "src" / "eval" / name)
    (out / "README.md").write_text(README, encoding="utf-8")
    (out / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        stage(out)

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.upload_folder(
            folder_path=str(out), repo_id=SPACE_ID, repo_type="space",
            commit_message="Deploy HemaReport demo",
        )
    print("uploaded to https://huggingface.co/spaces/" + SPACE_ID)


if __name__ == "__main__":
    main()

