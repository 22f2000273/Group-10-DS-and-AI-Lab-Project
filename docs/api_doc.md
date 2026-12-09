# Interface Documentation — Demo Application

> **Status: staged on Hugging Face Spaces.** The demo application and all its files, including the three model checkpoints, are staged at https://huggingface.co/spaces/dutts/dsai-m6-transfer-demo. The Space currently serves a static landing page — the account is a free account and cannot host a running Gradio Space — so the interactive app runs locally from the repository's `app/` folder. The demo is a **Gradio web UI**. It is **not** a REST API: there are no REST endpoints, no base URL, and no JSON request/response API. This document specifies the interface that the UI will expose, and how the same prediction function can be called from Python code.

---

## 1. Interface summary

| Item | Value |
|---|---|
| Type | Gradio web application (browser UI) |
| Platform | Hugging Face Spaces |
| URL | https://huggingface.co/spaces/dutts/dsai-m6-transfer-demo |
| Authentication | None (public demo) |
| Underlying function | The inference pipeline of `technical_doc.md`, Section 6 (`build_model` + checkpoint, sigmoid, threshold) |

## 2. Inputs (UI controls)

| # | Input | Type | Required | Default | Meaning |
|---|---|---|---|---|---|
| 1 | Image | Image upload (PNG/JPG) or bundled example | Yes | — | Aerial image tile. Non-512 × 512 inputs are resampled to 512 × 512 before inference |
| 2 | Model | Choice: `whu`, `inria`, `mass`, or `all` (compare) | Yes | `whu` | Which trained checkpoint(s) to run: the tuned seed-42 model trained on that dataset |
| 3 | Threshold | Slider, 0.05–0.95, step 0.05 | No | 0.5 | Decision cut-off on the per-pixel probability. 0.5 is the value used in all reported results |

## 3. Outputs

For each selected model, the UI returns:

| # | Output | Type | Meaning |
|---|---|---|---|
| 1 | Predicted mask | Image (binary) | White = predicted building, black = background, at the input's display size |
| 2 | Overlay | Image | The predicted mask drawn over the input image |
| 3 | Coverage | Number (percent) | Share of pixels predicted as building |

In compare mode (`model = all`), outputs 1–3 are produced for all three models and shown side by side. No ground-truth mask is involved — the demo scores nothing; IoU and the other metrics require reference masks and are computed only by the evaluation pipeline in the repository.

## 4. Programmatic use (applies once the demo is deployed)

Gradio applications can be called from Python with the `gradio_client` package. The example below is a template: the Space name is a placeholder until deployment.

```python
# pip install gradio_client
from gradio_client import Client, handle_file

client = Client("dutts/dsai-m6-transfer-demo")  # once the Space runs the Gradio app
result = client.predict(
    handle_file("my_tile.png"),             # input 1: image
    "all",                                  # input 2: model choice
    0.5,                                    # input 3: threshold
    api_name="/predict",
)
# result contains the mask image(s), overlay image(s) and coverage
# values, in the order defined by the app's outputs.
```

Notes:

- The exact `api_name` and return structure are fixed by the app code at deployment time; this example will be updated with the real values once the Space exists.
- Rate limits and queueing are those of the Hugging Face Spaces free tier.

## 5. Using the prediction function directly (available now, from the repository)

The demo is a thin UI over the repository's own inference code, which can be used today without any deployment:

```python
import torch
from src.models.model import build_model

model = build_model("unet", pretrained=False)
state = torch.load("path/to/best.pt", map_location="cpu", weights_only=False)
model.load_state_dict(state["model"])
model = model.cuda() if torch.cuda.is_available() else model
model.eval()

with torch.no_grad():
    probs = torch.sigmoid(model(image_tensor))   # 1 × 3 × 512 × 512, values in [0, 1]
    mask  = probs > 0.5                          # binary rooftop prediction
```

Checkpoints are kept on the team server (see `technical_doc.md`, Section 10); `training/factor_isolation/models.json` records which checkpoint belongs to which model and seed.

## 6. If a REST API is needed later

No REST service exists in this project. If one is required, the function in Section 5 is the unit to wrap (e.g. a single `POST /predict` accepting an image and returning a mask); the input/output contract in Sections 2–3 above should be reused so the API and the UI behave identically.
