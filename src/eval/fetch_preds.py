"""Download prediction files produced on Kaggle from a model repo on the Hub.

Usage (from the repo root):
  python -m src.eval.fetch_preds
  python -m src.eval.fetch_preds --repo-name hemareport-qwen35-2b-lora-novision --run-name hemareport_novision
"""
import argparse
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-name", default="hemareport-qwen35-2b-lora")
    parser.add_argument("--run-name", default="hemareport")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    token = os.environ["HF_TOKEN"]
    user = HfApi(token=token).whoami()["name"]
    repo_id = f"{user}/{args.repo_name}"

    dest = ROOT / "results" / "preds"
    dest.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "fr"):
        downloaded = hf_hub_download(repo_id, f"preds/{args.run_name}_{lang}.jsonl", token=token)
        shutil.copy(downloaded, dest / f"{args.run_name}_{lang}.jsonl")
        print("saved", dest / f"{args.run_name}_{lang}.jsonl")


if __name__ == "__main__":
    main()
