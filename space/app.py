"""Bengal Coin Classifier: a Hugging Face Space for a model exported by the Kaggle notebook.

Put model.onnx and labels.json next to this file (or point MODEL_DIR at their folder).
Without them the page explains how to make them.
"""
import os
from pathlib import Path

import gradio as gr

from coin_predictor import CoinPredictor, ModelMissing

# Hugging Face's free plan runs Gradio Spaces on ZeroGPU hardware, which refuses to start an
# app that has no @spaces.GPU function. This app runs entirely on the CPU: the function below
# is never called and uses no GPU time. Outside Hugging Face the import fails and nothing happens.
try:
    import spaces

    @spaces.GPU(duration=10)
    def _zerogpu_probe():
        return "ok"
except ImportError:
    spaces = None

HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", HERE))
ATLAS = "https://ariful21m.github.io/bengal-numismatic-atlas/"
NOTEBOOK = "https://github.com/Ariful21m/bengal-numismatic-atlas/blob/main/kit/bengal_coin_classifier.ipynb"

try:
    PREDICTOR = CoinPredictor.load(MODEL_DIR)
    LOAD_ERROR = None
except ModelMissing as e:
    PREDICTOR, LOAD_ERROR = None, str(e)


SETUP_TEXT = f"""
### No model has been added yet

This Space shows a coin classifier trained with the
[Bengal coin classifier notebook]({NOTEBOOK}). To switch it on:

1. Open the notebook on Kaggle, attach one of the coin datasets and choose **Run All** (GPU, Internet on).
2. When it finishes, download **`model.onnx`** and **`labels.json`** from the notebook's *Output* panel
   (they are also inside `coin_model.zip`).
3. Here on Hugging Face, open **Files → Add file → Upload files**, add both files and commit.
   The Space restarts and this page becomes the classifier.

*Details: {LOAD_ERROR}*
"""


def results_table(meta):
    r = meta.get("test_results", {})
    rows = [
        ("Dataset", meta.get("dataset", "?")),
        ("Classes", str(len(meta.get("classes", [])))),
        ("Network", f"{meta.get('model_name', '?')} at {meta.get('input', {}).get('size', '?')} px"),
    ]
    named = [("accuracy", "Test accuracy"), ("macro_f1", "Test macro-F1"), ("top5_accuracy", "Test top-5 accuracy"),
             ("group_accuracy", "Test accuracy at the tradition or region level"),
             ("ece_before", "Calibration error (ECE) before scaling"), ("ece_after", "Calibration error (ECE) after scaling")]
    for key, label in named:
        if key in r:
            rows.append((label, f"{r[key]:.3f}"))
    if "test_images" in r:
        rows.append(("Test images", str(r["test_images"])))
    if meta.get("created"):
        rows.append(("Trained", meta["created"]))
    return "| Detail | Value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)


def classify(image):
    if image is None:
        return None, None, "Upload or photograph a coin first."
    probs = PREDICTOR.predict(image)
    out = PREDICTOR.explain(probs, top=5)
    return out["top"], out["groups"], out["note"]


with gr.Blocks(title="Bengal Coin Classifier") as demo:
    gr.Markdown(
        "# Bengal Coin Classifier\n"
        "Identify historical coins of Bengal and North-East India from a photo. "
        f"Part of the [Bengal Numismatic Atlas]({ATLAS})."
    )
    if PREDICTOR is None:
        gr.Markdown(SETUP_TEXT)
    else:
        meta = PREDICTOR.meta
        if str(meta.get("dataset", "")).startswith("demo"):
            gr.Markdown("> ⚠️ This model was trained in demo mode on synthetic coins. Replace it with a model trained on real data.")
        with gr.Row():
            with gr.Column(scale=1):
                img = gr.Image(type="pil", label="Coin photo", sources=["upload", "webcam", "clipboard"], height=360)
                btn = gr.Button("Classify", variant="primary")
                ex_dir = MODEL_DIR / "examples"
                examples = sorted(str(p) for p in ex_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}) if ex_dir.is_dir() else []
                if examples:
                    gr.Examples(examples=examples, inputs=img)
            with gr.Column(scale=1):
                top = gr.Label(num_top_classes=5, label="Coin type (top 5, calibrated probabilities)")
                groups = gr.Label(label="Tradition or region")
                note = gr.Markdown()
        btn.click(classify, inputs=img, outputs=[top, groups, note])
        img.upload(classify, inputs=img, outputs=[top, groups, note])
        with gr.Accordion("About this model", open=False):
            gr.Markdown(results_table(meta))
            gr.Markdown(
                "**How to read the scores.** The probabilities were calibrated on held-out validation images, "
                "so among coins scored around 80 %, roughly 80 % should be right on images like the training set. "
                "The model always picks one of its trained classes: a coin type it has never seen will still get a "
                "label, usually with low confidence.\n\n"
                "**Limits.** It was trained on catalogue photographs; phone photos with glare, shadows or a cluttered "
                "background may score lower. It identifies types, not authenticity, and is not a valuation."
            )
    gr.Markdown("<small>Code: MIT. Built by [Ariful Islam](https://ariful21m.github.io).</small>")

THEME = gr.themes.Default(primary_hue="amber", secondary_hue="blue", neutral_hue="stone")

if __name__ == "__main__":
    demo.launch(theme=THEME)
