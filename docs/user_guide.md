# User Guide — Rooftop Detection Demo

> **Status: the demo files are staged on Hugging Face Spaces: https://huggingface.co/spaces/dutts/dsai-m6-transfer-demo.** That page is currently a static landing page (the free account cannot host a running Gradio app), so to try the demo, run the app locally from the repository's `app/` folder — this guide describes exactly what you will see.

---

## 1. What this app is

This app lets you try the building-detection models built in our project. You give it an aerial photograph (a photo taken from above, like a satellite or drone image), and it shows you which parts of the photo it thinks are rooftops/buildings.

The interesting part — and the whole point of our project — is that there are **three models**, each trained on photos from a different place:

| Model | Trained on photos of | Photo sharpness |
|---|---|---|
| WHU model | Christchurch, New Zealand | Sharp (0.3 m per pixel) |
| Inria model | Five cities in Europe and the USA | Sharp (0.3 m per pixel) |
| Massachusetts model | Boston, USA | Less sharp (1 m per pixel) |

A model works best on photos like the ones it was trained on. On a different kind of photo, all three models make more mistakes — measuring how much, and why, is what our project studied. The demo lets you see this with your own eyes: run the same photo through all three models and compare.

## 2. What you need to give the app (inputs)

1. **An aerial image.** A photo taken from above showing buildings. The models were trained on square image pieces of 512 × 512 pixels; if your image is a different size, the app will resize it to fit. Small, sharp images with clear rooftops work best.
2. **A model choice.** Pick one model, or pick **Compare all three**.
3. **(Optional) A threshold slider.** The model gives every spot in the photo a confidence score between 0 and 1. Spots above the threshold are shown as "building". The slider is set to 0.5 to begin with, which is what all our reported results use.
   - Move it **down** (e.g. 0.3) if the model seems to miss buildings — it will mark more area as building, but also make more false claims.
   - Move it **up** (e.g. 0.7) if it marks too many wrong areas — it will mark less, but may miss real buildings.

## 3. What you get back (outputs)

For each model you run, you get:

- **The mask** — a black-and-white picture: white = "building", black = "not building".
- **The overlay** — your photo with the predicted building areas coloured on top, so you can judge the result directly.
- **Coverage** — the percentage of the photo the model marked as building.

In **Compare all three** mode, the three overlays appear side by side, with each model's name and coverage. Differences between them are expected — see Section 5.

## 4. Step by step

1. Open the demo link (to be added after deployment).
2. Wait for the page to load fully. The first run can be slow while the models load.
3. Upload an image, or click one of the built-in example images.
4. Choose a model (or **Compare all three**).
5. Leave the threshold at 0.5 for your first try.
6. Press **Run**.
7. Look at the overlay: white/coloured areas are where the model sees buildings.
8. Try the same image with a different model and compare. Then try the threshold slider and watch the mask grow or shrink.

## 5. How to read the results

- A model is most trustworthy on photos similar to its training place and sharpness. The WHU and Inria models expect sharp photos; the Massachusetts model expects less sharp ones.
- If a model misses many buildings on your photo, that is the cross-dataset drop our project measured — on their home data these models score 0.69–0.88 (IoU, where 1.0 is perfect), and on foreign data as low as 0.20.
- The mask is a prediction, not a survey map. Do not use it for property, legal, or safety decisions.

## 6. Troubleshooting

| Problem | What to try |
|---|---|
| The page does not load, or shows an error | Wait a minute and refresh. Free hosting sleeps when unused; the first load wakes it up and can take a little while |
| Running takes very long | The demo runs on a shared free CPU, which is slower than the machines used in the project. Use a smaller image, or run one model instead of comparing all three |
| The mask is completely black (nothing detected) | The photo may be very different from the training photos, or too dark/blurry. Try lowering the threshold slider to about 0.3, and try a sharper aerial photo |
| The mask covers almost everything | Raise the threshold slider towards 0.7 |
| The result looks wrong on my city's photos | This is expected behaviour and is exactly what the project studied: models trained on one place's photos do not transfer perfectly to another place. Try the model whose training photos are most similar to yours |
| My image will not upload | Use a common image format (PNG or JPG) and a reasonably sized file |

## 7. Screenshots

Example screenshots from the local test run are in the repository at `app/screenshots/` (`single_model.png` and `compare_all.png`).

## 8. More information

- What the models are and how they were trained: `technical_doc.md`
- The full results and what they mean: `technical_doc.md`, Sections 4 and 5
- A plain-language explanation of the whole study: the Milestone 5 explanation file in the project records
