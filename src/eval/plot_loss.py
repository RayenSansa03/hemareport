"""Download the training log from the Hub and plot the loss curves.

Usage (from the repo root):
  python -m src.eval.plot_loss
"""
import json
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
LOG_PATH = ROOT / "results" / "train_log.json"
FIG_PATH = ROOT / "results" / "figures" / "loss_curve.png"
WINDOW = 5  # logged every 5 steps, so a window of 5 smooths over 25 steps


def moving_average(values: list, window: int) -> list:
    smoothed = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1): i + 1]
        smoothed.append(sum(chunk) / len(chunk))
    return smoothed


def main() -> None:
    load_dotenv(ROOT / ".env")
    token = os.environ["HF_TOKEN"]
    user = HfApi(token=token).whoami()["name"]
    downloaded = hf_hub_download(f"{user}/hemareport-qwen35-2b-lora", "train_log.json", token=token)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(downloaded, LOG_PATH)

    log = json.loads(LOG_PATH.read_text(encoding="utf-8"))
    train = [(x["step"], x["loss"]) for x in log if "loss" in x]
    evals = [(x["step"], x["eval_loss"]) for x in log if "eval_loss" in x]

    steps = [s for s, _ in train]
    losses = [v for _, v in train]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, losses, alpha=0.3, label="train loss (raw)")
    ax.plot(steps, moving_average(losses, WINDOW), label=f"train loss (moving average, {WINDOW} logs)")
    if evals:
        ax.plot([s for s, _ in evals], [v for _, v in evals], "o-", label="validation loss")
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("loss (log scale)")
    ax.set_title("HemaReport QLoRA training")
    ax.grid(alpha=0.3)
    ax.legend()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_PATH, dpi=150)
    print("saved", LOG_PATH, "and", FIG_PATH)


if __name__ == "__main__":
    main()