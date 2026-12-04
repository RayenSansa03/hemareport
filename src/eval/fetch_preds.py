"""Download the prediction files produced on Kaggle from the model repo on the Hub.

Usage (from the repo root):
  python -m src.eval.fetch_preds
"""
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    load_dotenv(ROOT / ".env")
    token = os.environ["HF_TOKEN"]
    user = HfApi(token=token).whoami()["name"]
    repo_id = f"{user}/hemareport-qwen35-2b-lora"

    dest = ROOT / "results" / "preds"
    dest.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "fr"):
        downloaded = hf_hub_download(repo_id, f"preds/hemareport_{lang}.jsonl", token=token)
        shutil.copy(downloaded, dest / f"hemareport_{lang}.jsonl")
        print("saved", dest / f"hemareport_{lang}.jsonl")


if __name__ == "__main__":
    main()
