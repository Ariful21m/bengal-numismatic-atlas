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
    shutil.copy(KIT / "mendeley_download.py", tmp_path / "mendeley_download.py")
    subprocess.run([sys.executable, str(script)], check=True, capture_output=True)
    fresh = nbformat.read(tmp_path / "nb.ipynb", as_version=4)
    committed = nbformat.read(NOTEBOOK, as_version=4)
    assert [c.source for c in fresh.cells] == [c.source for c in committed.cells]


def test_runs_without_errors_and_writes_outputs(run):
    errors = [o for c in run["nb"].cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors
    for name in ["model.onnx", "labels.json", "metrics.json", "splits.csv", "classification_report.csv",
                 "confusion_matrix.png", "reliability.png", "samples.png", "learning_curves.png", "coin_model.zip", "best_model.pt",
                 "hf_model_repo/README.md", "hf_model_repo/demo/model.onnx", "hf_model_repo/demo/labels.json", "hf_model_repo/demo/README.md"]:
        assert (run["out"] / name).is_file(), name
    assert "DEMO MODE" in run["text"]
    assert "ONNX Runtime matches PyTorch" in run["text"]


def test_model_repository_folder(run):
    """hf_model_repo/ holds what the web page loads: a front page, and per collection the model, labels with examples and a model card."""
    import zipfile

    repo = run["out"] / "hf_model_repo"
    folder = repo / "demo"
    meta = json.loads((folder / "labels.json").read_text())
    assert meta["collection"] == "demo"
    assert len(meta["examples"]) == 6
    for e in meta["examples"]:
        assert (folder / e["file"]).is_file() and e["label"] in meta["classes"]
    assert len({e["label"] for e in meta["examples"]}) == 6          # one per class
    front = (repo / "README.md").read_text()
    assert front.startswith("---\nlicense: cc-by-4.0") and "pipeline_tag: image-classification" in front
    for k in ["ancient-bengal", "bengal-sultanate", "ne-india"]:
        assert f"tree/main/{k})" in front and f"classify.html#{k}" in front
    card = (folder / "README.md").read_text()
    m = json.loads((run["out"] / "metrics.json").read_text())
    assert f"| Macro-F1 | {m['macro_f1']:.3f} |" in card and "classify.html#demo" in card
    names = set(zipfile.ZipFile(run["out"] / "coin_model.zip").namelist())
    assert {"README.md", "demo/model.onnx", "demo/labels.json", "demo/README.md", "demo/examples/example_1.jpg"} <= names
    assert (folder / "model.onnx").read_bytes() == (run["out"] / "model.onnx").read_bytes()
    assert "Upload skipped (UPLOAD_TO_HF = False)" in run["text"]


def test_classes_found_at_any_depth_and_sides_merged(run):
    meta = json.loads((run["out"] / "labels.json").read_text())
    labels = meta["classes"]
    assert "Kingdom_C/Dynasty_X/King_6" in labels          # three levels deep
    assert "Kingdom_C/King_7" in labels                     # obverse/reverse folders merged
    assert not any(l.endswith(("obverse", "reverse")) for l in labels)
    assert len(labels) == 8                                 # the image in "Copyright Information" is not a class
    group = dict(zip(labels, meta["groups"]))
    assert group["Minor_Kings"] == "Minor_Kings"            # a class at the top level is its own group (like "Minor Sultan")
    assert group["Kingdom_C/Dynasty_X/King_6"] == "Kingdom_C"
    assert not any("Data Files" in l or "Copyright" in l for l in labels)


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
    assert len(top) == 5 and set(groups) == {"Kingdom A", "Kingdom B", "Kingdom C", "Minor Kings"} and note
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


class _Resp:
    def __init__(self, status=200, payload=None, body=b"", links=None):
        self.status_code, self._payload, self._body, self.links = status, payload, body, links or {}
    def json(self):
        return self._payload
    def iter_content(self, n):
        yield self._body


class _FakeMendeley:
    """Serves a small dataset shaped like the real ones: Data Files/<group>/<class>, plus Copyright and Annotation folders."""
    API = "https://data.mendeley.com/public-api/datasets/abc"

    def __init__(self):
        self.folders = [
            {"id": "d", "name": "Data Files", "parent_id": None},
            {"id": "g1", "name": "1. Early Kings (1203-1287)", "parent_id": "d"},
            {"id": "c1", "name": "King A (AD 1210-1213)", "parent_id": "g1"},
            {"id": "m", "name": "Minor Sultan", "parent_id": "d"},
            {"id": "cp", "name": "Copyright Information ", "parent_id": None},
            {"id": "an", "name": "Annotation files", "parent_id": None},
        ]
        self.files = {"c1": [("a1.tiff", b"x" * 10), ("a2.tiff", b"y" * 12)], "m": [("m1.tiff", b"z" * 7)],
                      "cp": [("licence.pdf", b"p")], "an": [("labels.csv", b"c")], "root": [("README.md", b"r")]}
        self.calls = []

    def get(self, url, timeout=None, stream=False):
        self.calls.append(url)
        if url == f"{self.API}/folders/1":
            return _Resp(payload=self.folders)
        if url.startswith(f"{self.API}/files?folder_id="):
            fid = url.split("folder_id=")[1].split("&")[0]
            items = [{"filename": n, "size": len(b), "content_details": {"download_url": f"https://dl/{fid}/{n}", "size": len(b)}}
                     for n, b in self.files.get(fid, [])]
            if fid == "c1" and "page=2" not in url:      # first page of two
                return _Resp(payload=items[:1], links={"next": {"url": url + "&page=2"}})
            return _Resp(payload=items[1:] if fid == "c1" else items)
        if url.startswith("https://dl/"):
            fid, name = url[len("https://dl/"):].split("/")
            return _Resp(body=dict(self.files[fid])[name])
        return _Resp(status=404)


def test_mendeley_download_keeps_folders_and_skips_extras(tmp_path):
    sys.path.insert(0, str(KIT))
    try:
        from mendeley_download import mendeley_download, mendeley_listing
    finally:
        sys.path.remove(str(KIT))
    fake = _FakeMendeley()
    listing = mendeley_listing(fake, "abc", 1)
    assert sorted(f["path"] for f in listing) == ["Data Files/1. Early Kings (1203-1287)/King A (AD 1210-1213)/a1.tiff",
                                                  "Data Files/1. Early Kings (1203-1287)/King A (AD 1210-1213)/a2.tiff",
                                                  "Data Files/Minor Sultan/m1.tiff"]          # both pages; no copyright, annotation or README
    root = mendeley_download("abc", 1, tmp_path / "dl", session=fake, workers=2, log=lambda *a: None)
    assert root == tmp_path / "dl" / "Data Files"
    assert (root / "Minor Sultan" / "m1.tiff").read_bytes() == b"z" * 7
    assert not list(tmp_path.rglob("*.part"))
    n = len(fake.calls)
    mendeley_download("abc", 1, tmp_path / "dl", session=fake, workers=2, log=lambda *a: None)
    assert not any(u.startswith("https://dl/") for u in fake.calls[n:])   # second run: nothing downloaded again
    everything = mendeley_listing(fake, "abc", 1, data_only=False)
    assert {"README.md", "Copyright Information/licence.pdf"} <= {f["path"] for f in everything}


def test_notebook_embeds_the_tested_download_code():
    src = "\n".join(c.source for c in nbformat.read(NOTEBOOK, as_version=4).cells if c.cell_type == "code")
    assert "def mendeley_listing(" in src and "def mendeley_download(" in src
    assert '"bengal-sultanate"' in src and '("csfzn53hyb", 1)' in src and '("275grzntd3", 3)' in src
