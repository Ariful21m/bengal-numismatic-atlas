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
                 "duplicate_groups.png", "label_conflicts.csv",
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
    assert f"| Exact type or ruler: macro-F1 | {m['macro_f1']:.3f} |" in card and "classify.html#demo" in card
    assert f"| Tradition, region or period: accuracy | {m['group_accuracy']:.3f} |" in card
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
    # Planted pairs only (exact, rotated, shifted-and-rescaled, and one filed under another class): no other photos are grouped.
    assert len(df) - df.group.nunique() == len(planted)
    assert set(df.split) == {"train", "val", "test"}


def _notebook_functions(*names):
    """Functions (and the imports they need) taken from the notebook's cells, to test them on their own."""
    import ast
    ns = {"np": np, "Image": Image}
    from PIL import ImageFilter
    ns["ImageFilter"] = ImageFilter
    for cell in nbformat.read(NOTEBOOK, as_version=4).cells:
        if cell.cell_type != "code" or not any(f"def {n}(" in cell.source for n in names):
            continue
        tree = ast.parse(cell.source)
        tree.body = [b for b in tree.body if isinstance(b, (ast.Import, ast.ImportFrom)) and "scipy" in ast.unparse(b)
                     or isinstance(b, ast.FunctionDef) and b.name in names]
        exec(compile(tree, "<cell>", "exec"), ns)
    return ns


def test_look_alike_coins_are_not_grouped_but_copies_are(tmp_path):
    """Coins photographed on a white background share a strong outline. Grouping must look at the coin's inside:
    different coins of the same shape stay apart, while rotated, shifted, re-cropped and rescaled copies are grouped."""
    from PIL import ImageChops, ImageDraw
    F = _notebook_functions("load_rgb", "coin_mask", "coin_thumb")
    settings = next(c.source for c in nbformat.read(NOTEBOOK, as_version=4).cells if c.cell_type == "code" and "DUP_THRESHOLD =" in c.source)
    threshold = float(settings.split("DUP_THRESHOLD =")[1].split()[0])

    def coin(seed, contrast=18):
        r = np.random.default_rng(seed)
        im = Image.new("L", (512, 512), 255)
        d = ImageDraw.Draw(im)
        d.ellipse([51, 51, 461, 461], fill=150, outline=60, width=10)          # the same outline for every coin
        for _ in range(40):                                                     # a faint design of its own
            x, y = r.uniform(112, 400, 2)
            d.ellipse([x - 12, y - 12, x + 12, y + 12], fill=int(150 - contrast * r.uniform(0.5, 1.5)))
        a = np.asarray(im, np.float32) + r.normal(0, 4, (512, 512))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGB")

    coins = [coin(s) for s in range(20)]
    smaller = Image.new("RGB", (512, 512), "white"); smaller.paste(coins[5].resize((440, 440)), (36, 36))
    copies = [(coins[0].rotate(90), 0), (coins[1].rotate(180), 1), (ImageChops.offset(coins[2], 24, -24), 2),
              (coins[3].crop((26, 26, 486, 486)).resize((512, 512)), 3), (smaller, 5)]
    paths = []
    for i, im in enumerate(coins + [c for c, _ in copies]):
        paths.append(tmp_path / f"{i}.png"); im.save(paths[-1])
    T = np.stack([F["coin_thumb"](str(p)) for p in paths])
    n = len(paths)
    S = np.max([T.reshape(n, -1) @ np.rot90(T, k, axes=(1, 2)).reshape(n, -1).T for k in range(4)], axis=0)
    different = S[:20, :20][np.triu_indices(20, 1)]
    assert different.max() < 0.6 < threshold, different.max()
    for i, (_, j) in enumerate(copies):
        assert S[20 + i, j] >= threshold, (i, S[20 + i, j])


def test_cross_class_copy_is_reported(run):
    conflicts = pd.read_csv(run["out"] / "label_conflicts.csv")
    assert set(conflicts.path.map(lambda p: Path(p).name)) == {"coin_0_001.tif", "dup_wrong_class.tif"}
    assert "carry more than one label" in run["text"]
    assert "span more than one class" in run["text"]
    assert "dup_wrong_class.tif" in run["text"]


def test_metrics_and_labels_schema(run):
    m = json.loads((run["out"] / "metrics.json").read_text())
    for key in ["accuracy", "macro_f1", "balanced_accuracy", "top5_accuracy", "group_accuracy", "group_macro_f1",
                "clean_test_images",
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
        for i in range(0, len(self._body), n):
            yield self._body[i:i + n]


def _zip_bytes(files):
    import io, zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


class _FakeMendeley:
    """Serves a small dataset shaped like the real ones: Data Files/<group>/<class>, plus Copyright and Annotation folders.
    zip=None: no 'Download All' zip (404); refuse=True: file downloads answer 403, as Mendeley did on Kaggle."""
    API = "https://data.mendeley.com/public-api/datasets/abc"

    def __init__(self, zip=None, refuse=False):
        self.zip, self.refuse, self.headers, self.calls = zip, refuse, {}, []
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

    def get(self, url, timeout=None, stream=False):
        self.calls.append(url)
        if url.endswith("/abc-1.zip"):
            return _Resp(body=self.zip) if self.zip else _Resp(status=404)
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
            if self.refuse:
                return _Resp(status=403)
            fid, name = url[len("https://dl/"):].split("/")
            return _Resp(body=dict(self.files[fid])[name])
        return _Resp(status=404)


def _mendeley():
    sys.path.insert(0, str(KIT))
    try:
        import mendeley_download
        return importlib.reload(mendeley_download)
    finally:
        sys.path.remove(str(KIT))


def test_mendeley_download_file_by_file_keeps_folders_and_skips_extras(tmp_path):
    M = _mendeley()
    fake = _FakeMendeley()
    listing = M.mendeley_listing(fake, "abc", 1)
    assert sorted(f["path"] for f in listing) == ["Data Files/1. Early Kings (1203-1287)/King A (AD 1210-1213)/a1.tiff",
                                                  "Data Files/1. Early Kings (1203-1287)/King A (AD 1210-1213)/a2.tiff",
                                                  "Data Files/Minor Sultan/m1.tiff"]          # both pages; no copyright, annotation or README
    root = M.mendeley_download("abc", 1, tmp_path / "dl", session=fake, workers=2, log=lambda *a: None)
    assert root == tmp_path / "dl" / "Data Files"
    assert (root / "Minor Sultan" / "m1.tiff").read_bytes() == b"z" * 7
    assert not list(tmp_path.rglob("*.part"))
    assert fake.headers["User-Agent"].startswith("Mozilla/5.0") and fake.headers["Referer"].endswith("/abc/1")
    n = len(fake.calls)
    assert M.mendeley_download("abc", 1, tmp_path / "dl", session=fake, workers=2, log=lambda *a: None) == root
    assert len(fake.calls) == n                                          # second run: reused, nothing requested
    everything = M.mendeley_listing(fake, "abc", 1, data_only=False)
    assert {"README.md", "Copyright Information/licence.pdf"} <= {f["path"] for f in everything}


def test_mendeley_download_prefers_the_download_all_zip(tmp_path):
    M = _mendeley()
    z = _zip_bytes({"Bengal Sultanate Coin Dataset/Data files/Minor Sultan/m1.tiff": b"z" * 7,
                    "Bengal Sultanate Coin Dataset/Data files/1. Early/King A/a1.tiff": b"x" * 10,
                    "Bengal Sultanate Coin Dataset/Copyright Information/licence.pdf": b"p",
                    "../outside.txt": b"never written"})
    fake = _FakeMendeley(zip=z, refuse=True)
    root = M.mendeley_download("abc", 1, tmp_path / "dl", session=fake, workers=2, log=lambda *a: None)
    assert root == tmp_path / "dl" / "Bengal Sultanate Coin Dataset" / "Data files"
    assert (root / "1. Early" / "King A" / "a1.tiff").read_bytes() == b"x" * 10
    assert not (tmp_path / "outside.txt").exists()                      # a path leaving the folder is skipped
    # A name stored as UTF-8 without the zip's UTF-8 flag (as some zip tools write it) is still decoded correctly.
    import zipfile
    raw = tmp_path / "noflag.zip"
    with zipfile.ZipFile(raw, "w") as zf:                # ASCII placeholder of the same byte length, patched below
        zf.writestr("Data files/1. Early/Malik Qamr al-Din Tamar Khan QirXXn/q.tiff", b"q")
    raw.write_bytes(raw.read_bytes().replace(b"QirXXn", "Qir\u0101n".encode("utf-8")))
    assert not zipfile.ZipFile(raw).infolist()[0].flag_bits & 0x800   # UTF-8 bytes, UTF-8 flag unset
    M.unzip_safely(raw, tmp_path / "nf")
    assert (tmp_path / "nf" / "Data files" / "1. Early" / "Malik Qamr al-Din Tamar Khan Qir\u0101n" / "q.tiff").read_bytes() == b"q"
    assert not any(u.startswith("https://dl/") for u in fake.calls)     # no file-by-file requests were needed


def test_mendeley_download_reports_both_routes_when_refused(tmp_path):
    M = _mendeley()
    fake = _FakeMendeley(zip=None, refuse=True)
    with pytest.raises(RuntimeError, match="zip.*HTTP 404.*file by file.*HTTP 403"):
        M.mendeley_download("abc", 1, tmp_path / "dl", session=fake, workers=2, log=lambda *a: None)
    assert sum(u.startswith("https://dl/") for u in fake.calls) == 1   # stopped after the first refused file


def test_mendeley_download_uses_a_pasted_link_first(tmp_path):
    M = _mendeley()
    z = _zip_bytes({"North Eastern Indian Coins/Data Files/Tripura/Amara Manikya/t1.tiff": b"t" * 5})
    fake = _FakeMendeley(zip=None, refuse=True)
    real_get = fake.get
    fake.get = lambda url, **kw: (fake.calls.append(url), _Resp(body=z))[1] if url.startswith("https://signed.example/") else real_get(url, **kw)
    root = M.mendeley_download("abc", 1, tmp_path / "dl", session=fake, log=lambda *a: None,
                               zip_url="https://signed.example/abc-1.zip?X-Amz-Signature=x")
    assert (root / "Tripura" / "Amara Manikya" / "t1.tiff").read_bytes() == b"t" * 5
    assert fake.calls == ["https://signed.example/abc-1.zip?X-Amz-Signature=x"]       # nothing else was tried


def _input_finder(info, collection):
    """find_data_root and its helper, taken from the notebook's data cell."""
    import ast
    from collections import Counter, defaultdict
    cell = next(c.source for c in nbformat.read(NOTEBOOK, as_version=4).cells if c.cell_type == "code" and "def find_data_root" in c.source)
    tree = ast.parse(cell)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("input_of", "attached_zip", "find_data_root")]
    ns = {"Path": Path, "Counter": Counter, "defaultdict": defaultdict, "IMAGE_EXT": {".tif", ".tiff", ".png", ".jpg"},
          "INFO": info, "COLLECTION": collection, "tempfile": __import__("tempfile"), "unzip_safely": _mendeley().unzip_safely}
    exec(compile(tree, "<cell>", "exec"), ns)
    return ns["find_data_root"]


@pytest.mark.parametrize("layout", ["flat", "owner"])
def test_attached_datasets_are_matched_to_the_collection_by_their_folders(tmp_path, layout):
    """With all three datasets attached (under names that say nothing), each COLLECTION picks its own by the folder names inside."""
    settings = next(c.source for c in nbformat.read(NOTEBOOK, as_version=4).cells if c.cell_type == "code" and "COLLECTIONS = {" in c.source)
    ns = {}
    exec(settings.replace("SMOKE = os.environ", "SMOKE = False and os.environ"), ns)
    trees = {"coins-one": "Data Files/Samatata/Type 1 - Kushan copies/SAM1D",
             "coins-two": "Data files/3. Ilyas Shahi Dynasty (1345-1414)/Sikandar Shah",
             "coins-three": "Data Files/Tripura/Amara Manikya (AD 1577-1586)"}
    base = tmp_path / "input"
    for slug, sub in trees.items():
        d = base / ("datasets/someone/" if layout == "owner" else "") / slug / "zip-folder" / sub
        d.mkdir(parents=True)
        (d / "c1.tif").write_bytes(b"0")
    expect = {"ancient-bengal": "coins-one", "bengal-sultanate": "coins-two", "ne-india": "coins-three"}
    for collection, slug in expect.items():
        found = _input_finder(ns["COLLECTIONS"][collection], collection)(base)
        assert found.name == slug, (collection, found)
    only_ne = tmp_path / "only"
    (only_ne / "coins-three" / trees["coins-three"]).mkdir(parents=True)
    (only_ne / "coins-three" / trees["coins-three"] / "c1.tif").write_bytes(b"0")
    assert _input_finder(ns["COLLECTIONS"]["bengal-sultanate"], "bengal-sultanate")(only_ne) is None   # no match: download instead
    assert _input_finder({}, None)(only_ne).name == "coins-three"        # no collection: the only input is used


def test_an_attached_zip_is_unpacked_and_used(tmp_path, monkeypatch):
    """Kaggle may keep a dataset made from a link as one zip: the notebook unpacks the matching zip itself."""
    import tempfile as tf
    monkeypatch.setattr(tf, "tempdir", str(tmp_path / "scratch"))
    (tmp_path / "scratch").mkdir()
    settings = next(c.source for c in nbformat.read(NOTEBOOK, as_version=4).cells if c.cell_type == "code" and "COLLECTIONS = {" in c.source)
    ns = {}
    exec(settings.replace("SMOKE = os.environ", "SMOKE = False and os.environ"), ns)
    base = tmp_path / "input"
    (base / "ancient-bengal-coins" / "Data Files" / "Samatata" / "SAM1D").mkdir(parents=True)       # one dataset unpacked
    (base / "ancient-bengal-coins" / "Data Files" / "Samatata" / "SAM1D" / "a.tif").write_bytes(b"0")
    (base / "bengal-sultanate-coins").mkdir()                                                         # one kept as a zip
    (base / "bengal-sultanate-coins" / "csfzn53hyb-1.zip").write_bytes(
        _zip_bytes({"Bengal Sultanate Coin Dataset/Data files/Minor Sultan/m1.tiff": b"z", "../escape.txt": b"no"}))
    find = _input_finder(ns["COLLECTIONS"]["bengal-sultanate"], "bengal-sultanate")
    root = find(base)
    assert (root / "Bengal Sultanate Coin Dataset" / "Data files" / "Minor Sultan" / "m1.tiff").is_file()
    assert not (tmp_path / "scratch" / "escape.txt").exists()
    assert find(base) == root                                             # unpacked once, then reused
    assert _input_finder(ns["COLLECTIONS"]["ancient-bengal"], "ancient-bengal")(base).name == "ancient-bengal-coins"


def test_collection_without_images_stops_instead_of_training_on_synthetic_coins(tmp_path, monkeypatch):
    """The Kaggle run that could not download must stop with instructions, not quietly fall back to demo mode."""
    import tempfile as tf
    import types
    monkeypatch.delenv("COINKIT_SMOKE", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tf, "tempdir", str(tmp_path))
    fake_requests = types.ModuleType("requests")
    fake_requests.Session = lambda: _FakeMendeley(zip=None, refuse=True)
    monkeypatch.setitem(sys.modules, "requests", fake_requests)
    cells = [c.source for c in nbformat.read(NOTEBOOK, as_version=4).cells if c.cell_type == "code"]
    data_cell = next(i for i, c in enumerate(cells) if "def find_data_root" in c)
    ns = {}
    for src in cells[:data_cell]:
        exec(compile(src, "<cell>", "exec"), ns)
    assert ns["COLLECTION"] == "ancient-bengal" and ns["DEMO"] is None
    ns["INFO"] = dict(ns["INFO"], mendeley=("abc", 1))                  # point the download at the fake Mendeley
    with pytest.raises(RuntimeError, match="Could not download Ancient Bengal coins.*Download All"):
        exec(compile(cells[data_cell], "<cell>", "exec"), ns)


def test_notebook_embeds_the_tested_download_code():
    src = "\n".join(c.source for c in nbformat.read(NOTEBOOK, as_version=4).cells if c.cell_type == "code")
    assert "def mendeley_listing(" in src and "def mendeley_download(" in src and "def _download_zip(" in src
    assert '"bengal-sultanate"' in src and '("csfzn53hyb", 1)' in src and '("275grzntd3", 3)' in src
