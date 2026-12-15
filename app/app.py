"""HemaReport demo: precomputed examples + live inference. Research / education only."""
import json
import os
import sys
from pathlib import Path

import gradio as gr
from PIL import Image

HERE = Path(__file__).resolve().parent
for path in (HERE, HERE.parent):
    sys.path.insert(0, str(path))

from src.common import PROMPTS, parse_label  # noqa: E402
from src.eval.abstain import UNCERTAIN_TEXT, decide, load_thresholds  # noqa: E402

try:
    from dotenv import load_dotenv
    load_dotenv(HERE.parent / ".env")
except ImportError:
    pass

try:
    import spaces
    gpu = spaces.GPU(duration=120)  # ZeroGPU: GPU only while this function runs
except ImportError:  # local run or plain CPU environment
    def gpu(fn):
        return fn

MODEL_ID = os.environ.get("MODEL_ID", "rayensn/hemareport-qwen35-2b-merged")
HF_TOKEN = os.environ.get("HF_TOKEN")
MAX_NEW_TOKENS = 200
IMAGE_SIZE = 224

try:  # per-language confidence thresholds (see app/abstention.json); without them, no abstention
    THRESHOLDS = load_thresholds(HERE / "abstention.json")
except (OSError, ValueError) as exc:
    THRESHOLDS = None
    print("abstention disabled:", type(exc).__name__, exc)

EXAMPLES_DIR = HERE / "examples"
EXAMPLES = json.loads((EXAMPLES_DIR / "examples.json").read_text(encoding="utf-8"))

WARNING = (
    "**Research / education only. Not a medical device. Not for clinical use.**  \n"
    "Fine-tuned Qwen3.5-2B (QLoRA) trained on 1,200 BloodMNIST images (8 classes, 224x224). "
    "Reports were distilled from a teacher model that saw the true label, so the report text "
    "is a style, not a diagnosis. The model can be wrong and its report will then describe the wrong class."
)

_STATE = {}


def show_example(n, lang):
    ex = EXAMPLES[int(n)]
    image = Image.open(EXAMPLES_DIR / ex["file"]).convert("RGB")
    pred = ex[f"pred_{lang}"]
    mark = "correct" if pred == ex["label"] else "WRONG"
    verdict = f"**Ground truth:** {ex['label']}  |  **Model prediction:** {pred}  ({mark})"
    return image, verdict, ex[f"output_{lang}"]


def load_model():
    if "model" in _STATE:
        return _STATE["model"], _STATE["processor"]
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_ID, token=HF_TOKEN)
    model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, token=HF_TOKEN, dtype=torch.float32)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    _STATE["model"], _STATE["processor"] = model, processor
    return model, processor


@gpu
def run_live(image, lang, abstain=True):
    if image is None:
        return "Upload an image first.", ""
    import torch

    try:
        model, processor = load_model()
    except Exception as exc:  # shown to the user instead of crashing the app
        return f"Could not load the model: {type(exc).__name__}: {exc}", ""

    image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPTS[lang]}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=[text], images=[image], add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    generated = out[:, inputs["input_ids"].shape[1]:]
    answer = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    predicted = f"**Predicted class:** {parse_label(answer)}"
    if THRESHOLDS is None:
        return predicted, answer

    from src.eval.class_scoring import score_classes

    try:
        decision = decide(score_classes(model, processor, image, PROMPTS[lang]), THRESHOLDS[lang])
    except Exception as exc:  # the report is still shown, without a confidence
        return f"{predicted}  \n*Confidence unavailable ({type(exc).__name__}).*", answer
    detail = f"confidence {decision['confidence']:.2f}, answers from {THRESHOLDS[lang]:.2f}"
    if decision["answered"]:
        return f"{predicted}  \n*{detail}.*", answer
    if abstain:
        return (f"**Uncertain.** The model is not confident enough ({detail}). "
                f"It would have answered **{decision['best']}**.", UNCERTAIN_TEXT[lang])
    return f"{predicted}  \n**Low confidence** ({detail}): treat this report with caution.", answer


if os.environ.get("SPACE_ID"):  # on a Space: load at startup so the first click is fast
    try:
        load_model()
    except Exception as exc:
        print("model preload failed:", type(exc).__name__, exc)

with gr.Blocks(title="HemaReport") as demo:
    gr.Markdown("# HemaReport: blood cell classification + short morphology report (EN / FR)")
    gr.Markdown(WARNING)
    with gr.Tabs():
        with gr.Tab("Examples"):
            gr.Markdown(
                "Precomputed outputs of the deployed model on test images it never saw. "
                "The last examples are failures, shown on purpose."
            )
            with gr.Row():
                choice = gr.Dropdown(
                    choices=[(f"Example {i + 1:02d}", i) for i in range(len(EXAMPLES))],
                    value=0, label="Test image",
                )
                language = gr.Radio(["en", "fr"], value="en", label="Language")
            with gr.Row():
                example_image = gr.Image(label="Blood cell (224x224)", interactive=False, height=320)
                with gr.Column():
                    example_verdict = gr.Markdown()
                    example_output = gr.Textbox(label="Model output", lines=10, interactive=False)
            outputs = [example_image, example_verdict, example_output]
            choice.change(show_example, [choice, language], outputs)
            language.change(show_example, [choice, language], outputs)
            demo.load(show_example, [choice, language], outputs)

        with gr.Tab("Try an image"):
            gr.Markdown(
                "Runs the real model. The first call downloads and loads it, then each report can take "
                "from several seconds (GPU) to a few minutes (CPU). Works best on single-cell, "
                "BloodMNIST-style images; other microscopes and stains are outside what it was trained on. "
                "The model says \"uncertain\" when its confidence is below a threshold. That helps "
                "(on BloodMNIST it is right 98-99% of the time when it answers) but is not a guarantee: "
                "on images from another source, more than half of its answers were still wrong."
            )
            with gr.Row():
                live_image = gr.Image(type="pil", label="Cell image")
                with gr.Column():
                    live_language = gr.Radio(["en", "fr"], value="en", label="Language")
                    live_abstain = gr.Checkbox(
                        value=True, label="Say \"uncertain\" when the model is not confident enough",
                    )
                    live_button = gr.Button("Generate report", variant="primary")
                    live_verdict = gr.Markdown()
                    live_output = gr.Textbox(label="Model output", lines=10, interactive=False)
            live_button.click(run_live, [live_image, live_language, live_abstain], [live_verdict, live_output])

    gr.Markdown(
        "Data: BloodMNIST (MedMNIST v2, CC BY 4.0). Code and benchmark: github.com/RayenSansa03/hemareport"
    )

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
