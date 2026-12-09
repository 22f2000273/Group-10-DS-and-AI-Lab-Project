#!/usr/bin/env python3
"""Hugging Face Space demo: same aerial tile, three differently-trained U-Nets.

Reuses the repository's inference code verbatim (model.py is a copy of
src/models/model.py). CPU only: one checkpoint is held in memory at a time.
"""
from __future__ import annotations

from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

from model import build_model

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
EXAMPLES_DIR = APP_DIR / "examples"

MODEL_NAMES = ("whu", "inria", "mass")
MODEL_LABELS = {
    "whu": "WHU",
    "inria": "Inria",
    "mass": "Massachusetts",
}

TUNED_MATRIX = [
    ["WHU", "0.8783", "0.4022", "0.3698"],
    ["Inria", "0.7313", "0.7394", "0.3083"],
    ["Massachusetts", "0.5670", "0.1952", "0.6866"],
]

_model_cache = {}


def _load_model(name):
    """Load one tuned seed-42 checkpoint on CPU, eval mode, on demand."""
    if name not in _model_cache:
        _model_cache.clear()
        state = torch.load(
            MODELS_DIR / f"{name}_best.pt", map_location="cpu", weights_only=False
        )
        model = build_model("unet", pretrained=False)
        model.load_state_dict(state["model"])
        model.eval()
        _model_cache[name] = model
    return _model_cache[name]


def predict(image, model_name, threshold):
    """Return (binary mask, overlay on input, coverage %) for one model."""
    if isinstance(image, str):
        img = Image.open(image).convert("RGB")
    elif isinstance(image, np.ndarray):
        img = Image.fromarray(image).convert("RGB")
    else:
        img = image.convert("RGB")
    if img.size != (512, 512):
        img = img.resize((512, 512), Image.BILINEAR)

    x = torch.from_numpy(
        np.asarray(img, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
    )[None]
    with torch.no_grad():
        logits = _load_model(model_name)(x)
    probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
    binary = (probs >= threshold).astype(np.uint8) * 255

    mask_img = Image.fromarray(binary, mode="L")
    base = np.asarray(img, dtype=np.float32)
    overlay = base.copy()
    selected = binary > 0
    overlay[selected] = 0.55 * base[selected] + 0.45 * np.array(
        [255.0, 0.0, 0.0], dtype=np.float32
    )
    overlay_img = Image.fromarray(overlay.astype(np.uint8), mode="RGB")
    coverage = round(float((probs >= threshold).mean() * 100.0), 2)
    return mask_img, overlay_img, coverage


def run(image, model_name, threshold):
    """Single model -> one result; 'all' -> three results side by side."""
    if image is None:
        raise gr.Error("Upload an image or pick a bundled example tile.")

    single = [None, None, ""]
    compare = [item for _ in MODEL_NAMES for item in (None, None, "")]
    if model_name == "all":
        for i, name in enumerate(MODEL_NAMES):
            mask, overlay, coverage = predict(image, name, threshold)
            compare[3 * i:3 * i + 3] = [mask, overlay, f"{coverage:.2f}%"]
    else:
        mask, overlay, coverage = predict(image, model_name, threshold)
        single = [mask, overlay, f"{coverage:.2f}%"]
    return single + compare


def _toggle_groups(model_name):
    return (
        gr.update(visible=model_name != "all"),
        gr.update(visible=model_name == "all"),
    )


COMPARE_CSS = """
.compare-row { flex-wrap: nowrap !important; }
.compare-row > div { flex: 1 1 0 !important; min-width: 0 !important; }
"""

with gr.Blocks(
    title="Three datasets, three masks, one image", css=COMPARE_CSS
) as demo:
    gr.Markdown(
        "## Same image, three trained models\n"
        "Upload an aerial tile or pick an example. Choose a model (or compare all "
        "three) and a threshold. Red = predicted buildings."
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Aerial tile (PNG/JPG)")
            gr.Examples(
                examples=[
                    [str(EXAMPLES_DIR / "example_whu.png")],
                    [str(EXAMPLES_DIR / "example_inria.png")],
                    [str(EXAMPLES_DIR / "example_mass.png")],
                ],
                inputs=image_input,
                label="Or pick a bundled example",
                examples_per_page=3,
            )
            model_input = gr.Radio(
                choices=["whu", "inria", "mass", "all"],
                value="whu",
                label="Model (trained on)",
            )
            threshold_input = gr.Slider(
                minimum=0.05,
                maximum=0.95,
                step=0.05,
                value=0.5,
                label="Threshold",
            )
            run_button = gr.Button("Run", variant="primary")

        with gr.Column(scale=2):
            with gr.Group(visible=True) as single_group:
                gr.Markdown("### Predicted rooftop mask")
                with gr.Row():
                    single_mask = gr.Image(label="Mask")
                    single_overlay = gr.Image(label="Overlay")
                single_coverage = gr.Textbox(label="Predicted building coverage")

            with gr.Group(visible=False) as compare_group:
                gr.Markdown("### Three models, same image")
                with gr.Row(elem_classes=["compare-row"]):
                    compare_outputs = []
                    for _name in MODEL_NAMES:
                        with gr.Column():
                            gr.Markdown(f"**Trained on {MODEL_LABELS[_name]}**")
                            _mask = gr.Image(label="Mask")
                            _overlay = gr.Image(label="Overlay")
                            _coverage = gr.Textbox(label="Coverage")
                            compare_outputs.extend([_mask, _overlay, _coverage])

    gr.Markdown("---")
    gr.Markdown("### Tuned test IoU, seed 42 (from the repository evaluation pipeline)")
    gr.Dataframe(
        value=TUNED_MATRIX,
        headers=["Trained on \\ Tested on", "WHU", "Inria", "Massachusetts"],
        interactive=False,
        label="Rows = trained on, columns = tested on",
    )
    gr.Markdown(
        "Tuned models improved in-domain scores by 1.6–2.3 points on all three "
        "datasets, but the transfer gap did not shrink — a genuine generalisation "
        "problem, not a training-settings artefact (scenario 2)."
    )
    gr.Markdown(
        "This demo scores nothing: no ground-truth mask is used here. The IoU "
        "values above are from the repository evaluation pipeline; a demo mask "
        "is a prediction, not a measured score."
    )

    model_input.change(
        _toggle_groups,
        inputs=model_input,
        outputs=[single_group, compare_group],
    )
    run_button.click(
        run,
        inputs=[image_input, model_input, threshold_input],
        outputs=[single_mask, single_overlay, single_coverage] + compare_outputs,
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
