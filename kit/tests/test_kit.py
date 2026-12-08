"""End-to-end tests: run the notebook in demo mode, then check its outputs and the Space."""
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
from nbclient import NotebookClient
from PIL import Image

KIT = Path(__file__).resolve().parents[1]
REPO = KIT.parent
NOTEBOOK = KIT / "bengal_coin_classifier.ipynb"
SPACE = REPO / "space"


@pytest.fixture(scope="session")
def run(tmp_path_factory):
    work = tmp_path_factory.mktemp("nbrun")
    out = work / "out"
    os.environ["COINKIT_SMOKE"] = "1"
    os.environ["COINKIT_OUT"] = str(out)
    nb = nbformat.read(NOTEBOOK, as_version=4)
    NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(work)}}).execute()
    text = "\n".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []))
    return {"out": out, "text": text, "nb": nb}


def test_notebook_matches_builder(tmp_path):
    """The committed notebook must be what build_notebook.py writes (edit the builder, not the .ipynb)."""
    code = (KIT / "build_notebook.py").read_text(encoding="utf-8").replace(
        'OUT = HERE / "bengal_coin_classifier.ipynb"', f'OUT = Path(r"{tmp_path / "nb.ipynb"}")')
    script = tmp_path / "build.py"
    script.write_text(code, encoding="utf-8")
    subprocess.run([sys.executable, str(script)], check=True, capture_output=True)
    fresh = nbformat.read(tmp_path / "nb.ipynb", as_version=4)
    committed = nbformat.read(NOTEBOOK, as_version=4)
    assert [c.source for c in fresh.cells] == [c.source for c in committed.cells]


def test_runs_without_errors_and_writes_outputs(run):
    errors = [o for c in run["nb"].cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors
    for name in ["model.onnx", "labels.json", "metrics.json", "splits.csv", "classification_report.csv",
                 "confusion_matrix.png", "reliability.png", "samples.png", "learning_curves.png", "coin_model.zip", "best_model.pt",
                 "hf_model_repo/model.onnx", "hf_model_repo/labels.json", "hf_model_repo/README.md"]:
        assert (run["out"] / name).is_file(), name
    assert "DEMO MODE" in run["text"]
    assert "ONNX Runtime matches PyTorch" in run["text"]


def test_model_repository_folder(run):
    """hf_model_repo/ holds what the web page loads: model, labels with examples, a model card with real numbers."""
    import zipfile

    repo = run["out"] / "hf_model_repo"
    meta = json.loads((repo / "labels.json").read_text())
    assert len(meta["examples"]) == 6
    for e in meta["examples"]:
        assert (repo / e["file"]).is_file() and e["label"] in meta["classes"]
    assert len({e["label"] for e in meta["examples"]}) == 6          # one per class
    card = (repo / "README.md").read_text()
    assert card.startswith("---\nlicense: cc-by-4.0") and "pipeline_tag: image-classification" in card
    m = json.loads((run["out"] / "metrics.json").read_text())
    assert f"| Macro-F1 | {m['macro_f1']:.3f} |" in card
    names = set(zipfile.ZipFile(run["out"] / "coin_model.zip").namelist())
    assert {"model.onnx", "labels.json", "README.md", "examples/example_1.jpg"} <= names
    assert (repo / "model.onnx").read_bytes() == (run["out"] / "model.onnx").read_bytes()


def test_classes_found_at_any_depth_and_sides_merged(run):
    labels = json.loads((run["out"] / "labels.json").read_text())["classes"]
    assert "Kingdom_C/Dynasty_X/King_6" in labels          # three levels deep
    assert "Kingdom_C/King_7" in labels                     # obverse/reverse folders merged
    assert not any(l.endswith(("obverse", "reverse")) for l in labels)
    assert len(labels) == 7


def test_duplicates_grouped_and_never_split(run):
    df = pd.read_csv(run["out"] / "splits.csv")
    assert df.groupby("group").split.nunique().max() == 1
    root = Path(df.path.iloc[0])
    while not root.name.startswith("demo_coins_"):
        root = root.parent
    planted = json.loads((root / "planted_duplicates.json").read_text())
    group = dict(zip(df.path, df.group))
    for a, b in planted:
        assert group[a] == group[b], (a, b)
    # Planted pairs only: 9 copies were added, so 9 fewer groups than images.
    assert len(df) - df.group.nunique() == len(planted)
    assert set(df.split) == {"train", "val", "test"}


def test_cross_class_copy_is_reported(run):
    assert "span more than one class" in run["text"]
    assert "dup_wrong_class.tif" in run["text"]


def test_metrics_and_labels_schema(run):
    m = json.loads((run["out"] / "metrics.json").read_text())
    for key in ["accuracy", "macro_f1", "balanced_accuracy", "top5_accuracy", "group_accuracy",
                "temperature", "ece_before", "ece_after", "nll_before", "nll_after"]:
        assert key in m
    assert 0.05 <= m["temperature"] <= 20
    assert m["nll_after"] <= m["nll_before"] + 0.05     # T is fitted on validation, so test NLL can move a little
    meta = json.loads((run["out"] / "labels.json").read_text())
    assert meta["format"] == "bengal-coin-classifier/1"
    assert len(meta["classes"]) == len(meta["groups"]) == len(meta["display_names"])
    assert meta["input"]["size"] == 64 and len(meta["input"]["mean"]) == 3
    assert meta["dataset"].startswith("demo")


def _space_module(model_dir):
    os.environ["MODEL_DIR"] = str(model_dir)
    sys.path.insert(0, str(SPACE))
    for name in ("app", "coin_predictor"):
        sys.modules.pop(name, None)
    try:
        return importlib.import_module("app")
    finally:
        sys.path.remove(str(SPACE))


def test_space_predictor_matches_pytorch(run):
    """The Space's preprocessing + ONNX must give the probabilities that the notebook's model gives."""
    import timm
    import torch
    from torchvision import transforms

    sys.path.insert(0, str(SPACE))
    from coin_predictor import CoinPredictor
    sys.path.remove(str(SPACE))

    pred = CoinPredictor.load(run["out"])
    meta = pred.meta
    ck = torch.load(run["out"] / "best_model.pt", map_location="cpu", weights_only=False)
    net = timm.create_model(ck["model_name"], pretrained=False, num_classes=len(ck["classes"]))
    net.load_state_dict(ck["state_dict"]); net.eval()
    tf = transforms.Compose([
        transforms.Resize((meta["input"]["size"],) * 2, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(), transforms.Normalize(meta["input"]["mean"], meta["input"]["std"])])
    df = pd.read_csv(run["out"] / "splits.csv")
    for p in df[df.split == "test"].path[:5]:
        img = Image.open(p).convert("RGB")
        with torch.no_grad():
            ref = torch.softmax(net(tf(img)[None]) / meta["temperature"], 1)[0].numpy()
        got = pred.predict(img)
        assert np.allclose(got.sum(), 1, atol=1e-5)
        assert np.abs(got - ref).max() < 1e-4
    out = pred.explain(got)
    assert len(out["top"]) == 5 and abs(sum(out["groups"].values()) - 1) < 1e-5 and out["note"]


def test_space_page_with_and_without_model(run, tmp_path):
    app = _space_module(run["out"])
    assert app.PREDICTOR is not None and app.LOAD_ERROR is None
    img = Image.open(pd.read_csv(run["out"] / "splits.csv").path.iloc[0])
    top, groups, note = app.classify(img)
    assert len(top) == 5 and set(groups) == {"Kingdom A", "Kingdom B", "Kingdom C"} and note
    assert app.classify(None)[2].startswith("Upload")
    assert "Test macro-F1" in app.results_table(app.PREDICTOR.meta)

    empty = _space_module(tmp_path)
    assert empty.PREDICTOR is None
    assert "model.onnx" in empty.LOAD_ERROR and "No model has been added yet" in empty.SETUP_TEXT


def test_space_rejects_mismatched_labels(run, tmp_path):
    sys.path.insert(0, str(SPACE))
    from coin_predictor import CoinPredictor, ModelMissing
    sys.path.remove(str(SPACE))
    (tmp_path / "model.onnx").write_bytes((run["out"] / "model.onnx").read_bytes())
    meta = json.loads((run["out"] / "labels.json").read_text())
    meta["classes"] = meta["classes"][:-1]
    (tmp_path / "labels.json").write_text(json.dumps(meta))
    with pytest.raises(ModelMissing, match="outputs but labels.json lists"):
        CoinPredictor.load(tmp_path)


@pytest.mark.parametrize("arch", ["efficientnet_b0", "convnext_tiny"])
def test_default_network_exports_to_onnx(tmp_path, arch):
    """The default network (EfficientNet-B0) and the suggested ConvNeXt-Tiny export with opset 17 and match in ONNX Runtime."""
    import warnings

    import onnxruntime as ort
    import timm
    import torch

    net = timm.create_model(arch, pretrained=False, num_classes=52).eval()

    class Deploy(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m
        def forward(self, x):
            return torch.softmax(self.m(x) / 1.3, dim=1)

    d = Deploy(net).eval()
    x = torch.randn(2, 3, 96, 96)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(d, x[:1], str(tmp_path / "m.onnx"), dynamo=False, opset_version=17,
                          input_names=["image"], output_names=["probabilities"],
                          dynamic_axes={"image": {0: "batch"}, "probabilities": {0: "batch"}})
    sess = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"image": x.numpy()})[0]
    with torch.no_grad():
        ref = d(x).numpy()
    assert got.shape == (2, 52) and np.abs(got - ref).max() < 1e-4


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_web_page_resize_matches_pillow(tmp_path):
    """js/classifier-core.js must resize exactly like Pillow's BICUBIC, so the web page sees the notebook's pixels."""
    rng = np.random.default_rng(0)
    cases = [(512, 512, 224), (300, 217, 64), (97, 301, 288), (40, 33, 64), (640, 480, 224)]
    for i, (w, h, s) in enumerate(cases):
        a = (rng.random((h, w, 3)) * 255).astype(np.uint8)
        np.concatenate([a, np.full((h, w, 1), 255, np.uint8)], 2).tofile(tmp_path / f"in{i}.raw")
        Image.fromarray(a).resize((s, s), Image.BICUBIC).save(tmp_path / f"ref{i}.png")
    script = (
        "const fs=require('fs');const C=require(process.argv[1]);const d=process.argv[2];"
        f"const cases={json.dumps(cases)};"
        "cases.forEach(([w,h,s],i)=>fs.writeFileSync(`${d}/js${i}.raw`,Buffer.from("
        "C.resizeBicubicRGB(new Uint8Array(fs.readFileSync(`${d}/in${i}.raw`)),w,h,s,s))));"
    )
    subprocess.run(["node", "-e", script, str(REPO / "js" / "classifier-core.js"), str(tmp_path)], check=True)
    for i, (w, h, s) in enumerate(cases):
        ref = np.asarray(Image.open(tmp_path / f"ref{i}.png"))
        got = np.fromfile(tmp_path / f"js{i}.raw", np.uint8).reshape(s, s, 3)
        assert np.array_equal(ref, got), (w, h, s)
