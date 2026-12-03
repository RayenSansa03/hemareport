"""Run a Hugging Face vision-language model on the evaluation images (greedy decoding).

Usage (from the repo root, on a GPU machine such as Colab):
  python -m src.eval.run_inference --model-id Qwen/Qwen3.5-2B --name zeroshot_qwen35_2b \
      --lang en --out-dir results/preds
  python -m src.eval.run_inference --model-id google/medgemma-1.5-4b-it \
      --name zeroshot_medgemma15_4b --lang en --quant 4bit --batch-size 4 --out-dir results/preds

Writes <out-dir>/<name>_<lang>.jsonl (one line per image). If the file already
exists, images already processed are skipped, so a cut session can be resumed.
"""
import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

from src.common import PROMPTS, parse_label
from src.data.images import load_image

ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = ROOT / "data" / "splits"
MAX_NEW_TOKENS = 200


def clean_output(text: str) -> str:
    """Remove a possible <think> block (closed or unfinished) from the generated text."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)
    return text.strip()


def load_model(model_id: str, dtype_name: str, quant: str, compute_dtype_name: str):
    import torch
    import transformers
    from transformers import AutoProcessor

    dtypes = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    kwargs = {"dtype": dtypes[dtype_name], "device_map": "auto"}
    if quant == "4bit":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtypes[compute_dtype_name],
            # keep the vision encoder and projector at full precision
            llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head"],
        )

    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"  # required for batched generation

    # Model cards disagree on the class to use, so try both.
    model, last_error = None, None
    for class_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
        model_class = getattr(transformers, class_name, None)
        if model_class is None:
            continue
        try:
            model = model_class.from_pretrained(model_id, **kwargs)
            print("loaded with", class_name)
            break
        except (ValueError, KeyError) as error:
            last_error = error
    if model is None:
        raise RuntimeError(f"Could not load {model_id}: {last_error}")
    model.eval()
    return processor, model


def generate_batch(processor, model, images: list, prompt: str) -> list:
    import torch

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
    )
    texts = [text] * len(images)
    try:
        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt")
    except ValueError:
        # Gemma-style processors expect one list of images per prompt
        inputs = processor(text=texts, images=[[image] for image in images], padding=True, return_tensors="pt")
    inputs = inputs.to(model.device, model.dtype)
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    new_tokens = output_ids[:, inputs["input_ids"].shape[1]:]
    return [clean_output(t) for t in processor.batch_decode(new_tokens, skip_special_tokens=True)]


def load_table(split: str, limit):
    df = pd.read_csv(SPLITS_DIR / f"{split}.csv")
    # interleave classes so that any partial run (or --limit) stays balanced
    df = df.assign(rank=df.groupby("label").cumcount()).sort_values(["rank", "label"])
    df = df.drop(columns="rank")
    return df.head(limit) if limit else df


def load_done(path: Path) -> set:
    done = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    done.add((record["split"], int(record["idx"])))
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--name", required=True, help="short name used in the output file name")
    parser.add_argument("--lang", choices=["en", "fr"], default="en")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16",
                        help="dtype of the (non-quantized) weights")
    parser.add_argument("--quant", choices=["none", "4bit"], default="none")
    parser.add_argument("--compute-dtype", choices=["fp16", "bf16", "fp32"], default="fp16",
                        help="compute dtype used with --quant 4bit")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "preds")
    args = parser.parse_args()

    import torch

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.name}_{args.lang}.jsonl"
    done = load_done(out_path)
    table = load_table(args.split, args.limit)
    pending = [(r.split, int(r.idx), r.label) for r in table.itertuples() if (r.split, int(r.idx)) not in done]
    print(f"model={args.model_id} lang={args.lang} dtype={args.dtype} quant={args.quant} "
          f"compute={args.compute_dtype} out={out_path}")
    print(f"{len(done)} already done, {len(pending)} to process")
    if not pending:
        return

    processor, model = load_model(args.model_id, args.dtype, args.quant, args.compute_dtype)
    prompt = PROMPTS[args.lang]

    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        images = [load_image(split, idx) for split, idx, _ in batch]
        started = time.time()
        try:
            outputs = generate_batch(processor, model, images, prompt)
        except torch.cuda.OutOfMemoryError:
            raise SystemExit("CUDA out of memory: rerun with a smaller --batch-size (4, 2 or 1).")
        seconds_per_image = (time.time() - started) / len(batch)
        if not any(text.strip() for text in outputs):
            raise SystemExit(
                "All outputs of this batch are empty (probably an fp16 overflow). "
                "Rerun with --dtype fp32 --compute-dtype fp32. Nothing was written for this batch."
            )
      
        with out_path.open("a", encoding="utf-8") as f:
            for (split, idx, label), text in zip(batch, outputs):
                record = {
                    "split": split, "idx": idx, "label": label, "lang": args.lang,
                    "model_id": args.model_id, "name": args.name,
                    "quant": args.quant, "dtype": args.dtype,
                    "output": text, "pred": parse_label(text),
                    "seconds": round(seconds_per_image, 2),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        done_count = len(done) + start + len(batch)
        preview = outputs[0][:160].replace("\n", " | ")
        print(f"[{done_count}/{len(done) + len(pending)}] {seconds_per_image:.1f} s/img | e.g. {preview}")
    print("Done:", out_path)


if __name__ == "__main__":
    main()