"""Write kit/bengal_coin_classifier.ipynb from the cells below.

Edit the cells here, then run:  python kit/build_notebook.py
The test suite executes the generated notebook end to end in demo mode.
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUT = HERE / "bengal_coin_classifier.ipynb"
# The Mendeley download helper is kept in its own file so that it can be unit-tested; it is copied into the notebook.
MENDELEY_SRC = (HERE / "mendeley_download.py").read_text(encoding="utf-8").split('"""', 2)[2].strip("\n")

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Bengal coin classifier: leak-free training, calibration and ONNX export

This notebook trains an image classifier for one of three coin collections, or any folder-organised coin dataset, and exports it for the
[coin classifier web page](https://ariful21m.github.io/bengal-numismatic-atlas/classify.html), which runs the model in the visitor's browser:

| `COLLECTION` | Dataset | Images | Classes |
|---|---|---|---|
| `"ancient-bengal"` | [Ancient Bengal coins](https://doi.org/10.17632/hpcxjy2z4v.1), 5th c. BCE to 10th c. CE | 2,704 | 52 |
| `"bengal-sultanate"` | [Bengal Sultanate coins](https://doi.org/10.17632/csfzn53hyb.1), c. 1203 to 1576 CE | 6,947 | 53 |
| `"ne-india"` | [North-Eastern Indian coins](https://doi.org/10.17632/275grzntd3.3), 9th c. to 1947 | 2,147 | 51 |

**What it does**
1. Finds the class folders by itself (any depth; `obverse`/`reverse` sub-folders are merged into their coin type).
2. Groups exact and near-duplicate photos, including rotated copies, so that no coin appears in both the training and the test set.
3. Makes a stratified 70/15/15 split by group and saves it to `splits.csv`.
4. Fine-tunes a pretrained network with `timm`.
5. Reports accuracy, macro-F1, top-5 accuracy, accuracy at the tradition or region level, and a confusion matrix.
6. Calibrates the confidence scores with temperature scaling and reports the expected calibration error (ECE) before and after.
7. Exports `model.onnx` and `labels.json`, checks that ONNX Runtime gives the same answers as PyTorch, and writes a model card
   and a few example images: everything a free Hugging Face model repository needs to serve the web page.

**Run it on Kaggle** (or Google Colab)
1. In the settings cell below, set `COLLECTION`.
2. *Settings* → Accelerator **GPU T4 x2** or **P100**, and Internet **on**. With Internet on and no dataset attached,
   the notebook downloads the images from Mendeley Data by itself (a few minutes; 5.5 GB for the Sultanate set).
   Alternatively, attach the dataset with *Add Input*. If neither works, the notebook stops with a message saying what to do;
   it never trains on synthetic coins unless you ask for that.
3. *Run All*. About 25–70 minutes on a GPU, depending on the collection. The results are in `/kaggle/working/coin_model/`.
4. Repeat with the next `COLLECTION`. Each model goes into its own folder of the same Hugging Face repository.

To see every step work first, set `DEMO = True`: the notebook then runs on a small set of synthetic coins.
""")

code(r"""
# ---- Settings: the only cell you normally need to edit ----
import os

COLLECTION = "ancient-bengal"   # "ancient-bengal", "bengal-sultanate" or "ne-india"; None = your own dataset (set DATA_ROOT)
DATA_ROOT = None        # None = find the images under /kaggle/input, or else download them from Mendeley Data
DOWNLOAD_FROM_MENDELEY = True   # needs Internet on
ZIP_URL = None          # optional: a "Download All" link copied from chrome://downloads (chain icon). It works for 5 minutes,
                        # so paste it and start the run straight away; a finished download is reused by later runs in the session.
LABEL_DEPTH = None      # None = one class per leaf folder; 1 = top-level folder only (e.g. region), 2 = two levels, ...
MODEL_NAME = "efficientnet_b0.ra_in1k"  # any timm model; small and fast in a browser (about 16 MB).
                                        # For the best accuracy try "convnext_tiny.fb_in22k_ft_in1k" (about 110 MB).
PRETRAINED = True
IMG_SIZE = 448          # the photos are 512 px with both faces side by side: inscriptions need the detail
BATCH_SIZE = 32
EPOCHS = 25
LR = 2e-4
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
PATIENCE = 6            # stop after this many epochs without a better validation macro-F1
TEST_FRAC = 0.15
VAL_FRAC = 0.15
MIN_IMAGES = 3          # classes with fewer images are left out (and listed)
DUP_THRESHOLD = 0.90    # correlation of the coins' high-pass insides (64x64) above which two photos count as the same coin
SEED = 42
NUM_WORKERS = 2
OUT_DIR = "/kaggle/working/coin_model" if os.path.isdir("/kaggle/working") else "coin_model"
DEMO = None             # None = demo mode only if no images are found; True/False to force

# For the published model (model card, web page)
DATASET_NAME = None     # None = from COLLECTION (or the dataset folder name)
DATASET_CITATION = None # None = from COLLECTION
SHARE_EXAMPLES = 6      # test images copied (as JPEG) for the web page's examples; 0 = none. Check the dataset licence.
MODEL_LICENSE = "cc-by-4.0"
HF_REPO_ID = "Islamarif/bengal-coin-classifier"   # Hugging Face model repository that the web page reads
UPLOAD_TO_HF = False    # True = upload the model at the end; needs a secret named HF_TOKEN (a write token) in Kaggle or Colab

COLLECTIONS = {
    "ancient-bengal": {
        "name": "Ancient Bengal coins", "mendeley": ("hpcxjy2z4v", 1), "doi": "10.17632/hpcxjy2z4v.1", "classes": 52,
        "match": ["ancient", "hpcxjy2z4v", "samatata", "harikela", "janapada"],
        "citation": "Al Mamoon IA, Islam A, Laisa WH, et al. (2026). Ancient Bengal numismatic dataset of Vanga Janapada, Gauda, "
                    "Samatata, and Harikela coinage. Data in Brief 68, 113117. doi:10.1016/j.dib.2026.113117. "
                    "Images: Mendeley Data, doi:10.17632/hpcxjy2z4v.1 (CC BY 4.0)"},
    "bengal-sultanate": {
        "name": "Bengal Sultanate coins", "mendeley": ("csfzn53hyb", 1), "doi": "10.17632/csfzn53hyb.1", "classes": 53,
        "match": ["sultan", "csfzn53hyb", "ilyas shahi", "husain shahi"],
        "citation": "Al Mamoon IA, Islam A (2026). Bengal Sultanate Coin Dataset. Mendeley Data, version 1. "
                    "doi:10.17632/csfzn53hyb.1 (CC BY 4.0)"},
    "ne-india": {
        "name": "North-Eastern Indian coins", "mendeley": ("275grzntd3", 3), "doi": "10.17632/275grzntd3.3", "classes": 51,
        "match": ["north-eastern", "north eastern", "northeast", "ne-india", "275grzntd3", "tripura", "koch bihar", "jaintiapur", "ahom"],
        "citation": "Al Mamoon IA, Kabir S, Islam A, et al. (2026). A novel dataset of North-Eastern Indian coins for machine "
                    "learning-based classification. Data in Brief 66, 112813. doi:10.1016/j.dib.2026.112813. "
                    "Images: Mendeley Data, doi:10.17632/275grzntd3.3 (CC BY 4.0)"},
}
assert COLLECTION is None or COLLECTION in COLLECTIONS, f"COLLECTION must be one of {list(COLLECTIONS)} or None"
INFO = COLLECTIONS.get(COLLECTION, {})

# The automated test sets COINKIT_SMOKE=1 to run every cell quickly on a CPU.
SMOKE = os.environ.get("COINKIT_SMOKE") == "1"
if SMOKE:
    DEMO, DATA_ROOT = True, None
    MODEL_NAME, PRETRAINED, IMG_SIZE = "resnet18", False, 64
    BATCH_SIZE, EPOCHS, PATIENCE, NUM_WORKERS = 16, 3, 5, 0
    OUT_DIR = os.environ.get("COINKIT_OUT", "coin_model_smoke")
""")

code(r"""
import hashlib, json, math, random, shutil, subprocess, sys, tempfile, time, warnings, zipfile
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFilter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    import timm
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=False)
    import timm

try:
    import onnx, onnxruntime as ort
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=False)
    try:
        import onnx, onnxruntime as ort
    except ImportError:
        onnx = ort = None
        print("ONNX could not be installed (is Internet on?). Training still works; the export step will be skipped.")

from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", message="The least populated class")
warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler.step\(\)` before")   # harmless with mixed precision
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path(OUT_DIR); OUT.mkdir(parents=True, exist_ok=True)
print(f"torch {torch.__version__} | timm {timm.__version__} | device {DEVICE} | output {OUT.resolve()}")
""")

md(r"""
## 1. Find the images
""")

code(r"""
IMAGE_EXT = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".webp"}
SIDE_FOLDERS = {"obverse", "reverse", "obv", "rev", "front", "back"}
SKIP_FOLDERS = {"copyright information", "annotation files", "__macosx"}

# ---- Download from Mendeley Data (public API, no account needed) ----
""" + MENDELEY_SRC + r"""

def make_demo_coins(root, n_per_class=24, size=96, seed=0):
    # Draw a small synthetic coin set laid out like a Mendeley dataset (Data Files/<group>/.../<class>), with planted duplicates.
    # "Minor_Kings" sits directly under Data Files, like the Bengal Sultanate set's "Minor Sultan" class.
    rng = np.random.default_rng(seed)
    classes = ["Kingdom_A/King_1", "Kingdom_A/King_2", "Kingdom_A/King_3", "Kingdom_B/King_4",
               "Kingdom_B/King_5", "Kingdom_C/Dynasty_X/King_6", "Kingdom_C/King_7", "Minor_Kings"]
    metal = {"Kingdom_A": (196, 160, 70), "Kingdom_B": (175, 178, 182), "Kingdom_C": (170, 110, 70), "Minor_Kings": (150, 140, 120)}
    top = Path(root)
    (top / "Copyright Information").mkdir(parents=True)
    Image.new("RGB", (40, 20), "white").save(top / "Copyright Information" / "licence.png")   # must not become a class
    root = top / "Data Files"
    for ci, cls in enumerate(classes):
        for k in range(n_per_class):
            base = np.array(metal[cls.split("/")[0]]) + rng.integers(-18, 18, 3)
            im = Image.new("RGB", (size, size), (238, 236, 230))
            d = ImageDraw.Draw(im)
            r = size * rng.uniform(0.38, 0.45); c = size / 2 + rng.uniform(-3, 3, 2)
            d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=tuple(int(v) for v in base), outline=(90, 70, 40), width=2)
            spokes, sides = 3 + ci, 3 + (ci % 4)
            rot = rng.uniform(0, 2 * np.pi)
            for s in range(spokes):
                a = rot + 2 * np.pi * s / spokes
                d.line([tuple(c), (c[0] + 0.8 * r * np.cos(a), c[1] + 0.8 * r * np.sin(a))], fill=(80, 60, 30), width=2)
            pts = [(c[0] + 0.35 * r * np.cos(rot + 2 * np.pi * j / sides), c[1] + 0.35 * r * np.sin(rot + 2 * np.pi * j / sides)) for j in range(sides)]
            d.polygon(pts, outline=(60, 40, 20), width=2)
            for _ in range(3):   # wear marks: every coin is unique, even when its design is symmetric
                m = c + rng.uniform(-0.6, 0.6, 2) * r
                d.ellipse([m[0] - 3, m[1] - 3, m[0] + 3, m[1] + 3], fill=(70, 55, 30))
            a = np.asarray(im, np.float32) + rng.normal(0, 6, (size, size, 3))
            folder = root / cls
            if cls == "Kingdom_C/King_7":
                folder = folder / ("obverse" if k % 2 == 0 else "reverse")
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(folder / f"coin_{ci}_{k:03d}.tif")
    # Planted duplicates: exact copies, rotated copies, and one copy filed under another class.
    planted = []
    for ci, cls in enumerate(classes[:4]):
        src = sorted((root / cls).glob("*.tif"))[0]
        shutil.copy(src, root / cls / f"dup_exact_{ci}.tif"); planted.append((str(src), str(root / cls / f"dup_exact_{ci}.tif")))
        Image.open(src).rotate(90).save(root / cls / f"dup_rot_{ci}.tif"); planted.append((str(src), str(root / cls / f"dup_rot_{ci}.tif")))
    # A re-cropped copy: the same photo placed off-centre in a larger frame.
    src = sorted((root / classes[2]).glob("coin_*.tif"))[3]
    im = Image.open(src); shifted = Image.new("RGB", (size + 16, size + 16), (238, 236, 230))
    shifted.paste(im, (13, 4)); shifted.save(root / classes[2] / "dup_shifted.tif")
    planted.append((str(src), str(root / classes[2] / "dup_shifted.tif")))
    src = sorted((root / classes[0]).glob("coin_*.tif"))[1]
    shutil.copy(src, root / classes[1] / "dup_wrong_class.tif"); planted.append((str(src), str(root / classes[1] / "dup_wrong_class.tif")))
    (top / "planted_duplicates.json").write_text(json.dumps(planted))
    return top

def list_images(root):
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXT and p.is_file() and not p.name.startswith(".")
                  and not any(part.strip().lower() in SKIP_FOLDERS for part in p.relative_to(root).parts))

def data_files_folder(root):
    # Mendeley datasets keep the images in a folder called "Data Files", beside annotation and copyright folders.
    root = Path(root)
    for d in sorted(p for p in root.rglob("*") if p.is_dir() and len(p.relative_to(root).parts) <= 3):
        if d.name.strip().lower() in DATA_FOLDER_NAMES and list_images(d):
            return d
    return root

def class_dir(p):
    d = p.parent
    while d.name.lower() in SIDE_FOLDERS:
        d = d.parent
    return d

def input_of(base, rel):
    # Kaggle mounts an input at /kaggle/input/<slug>, or at /kaggle/input/datasets/<owner>/<slug>.
    if rel[0] == "datasets" and len(rel) > 3:
        return base.joinpath(*rel[:3])
    if rel[0] in ("competitions", "models", "notebooks") and len(rel) > 2:
        return base.joinpath(*rel[:2])
    return base / rel[0]

def attached_zip(base):
    # An attached dataset that Kaggle kept as a zip: unpack it to a scratch folder (once) and use that.
    zips = sorted(p for p in base.rglob("*") if p.suffix.lower() == ".zip" and p.is_file())
    if INFO:
        zips = [z for z in zips if any(w in str(z).lower() for w in INFO["match"])]
    if not zips:
        return None
    if len(zips) > 1:
        raise RuntimeError(f"Several attached zip files could be the data: {[str(z) for z in zips]}. Set DATA_ROOT.")
    dest = Path(tempfile.gettempdir()) / f"unzipped_{zips[0].stem}"
    if not (dest / ".unzipped").is_file():
        print(f"Unpacking {zips[0]} ({zips[0].stat().st_size / 1e9:.1f} GB) ...")
        unzip_safely(zips[0], dest)
        (dest / ".unzipped").write_text(str(zips[0]))
    return dest

def find_data_root(base=Path("/kaggle/input")):
    if not base.is_dir():
        return None
    counts, folders = Counter(), defaultdict(set)
    for p in base.rglob("*"):
        if p.suffix.lower() in IMAGE_EXT and p.is_file():
            key = input_of(base, p.relative_to(base).parts)
            counts[key] += 1
            folders[key].add(str(p.parent).lower())
    if not INFO:
        if not counts:
            return attached_zip(base)
        best = counts.most_common(1)[0][0]
        if len(counts) > 1:
            print("Several inputs hold images; using the largest. Set DATA_ROOT to choose:", {str(k): v for k, v in counts.items()})
        return best
    # A collection was asked for: use the attached dataset whose name or folders match it (e.g. "Samatata", "Tripura").
    hits = [k for k in counts if any(w in f for f in folders[k] for w in INFO["match"])]
    if len(hits) == 1:
        if len(counts) > 1:
            print(f"Several inputs hold images; using {hits[0]}, which matches COLLECTION = {COLLECTION!r}.")
        return hits[0]
    found = {str(k): v for k, v in counts.items()}
    if not hits:
        unpacked = attached_zip(base)
        if unpacked is None:
            print(f"None of the attached datasets looks like {INFO['name']} ({found}); trying a download instead.")
        return unpacked
    raise RuntimeError(f"Several attached datasets look like {INFO['name']}: {found}. Set DATA_ROOT to the one to use.")

def download_collection():
    dataset_id, version = INFO["mendeley"]
    base = Path("/kaggle/temp") if Path("/kaggle/temp").is_dir() else Path(tempfile.gettempdir())
    return mendeley_download(dataset_id, version, base / f"mendeley_{dataset_id}_v{version}", zip_url=ZIP_URL)

if DATA_ROOT is None and DEMO is not True:
    DATA_ROOT = find_data_root()
    if DATA_ROOT is None and DOWNLOAD_FROM_MENDELEY and INFO:
        try:
            DATA_ROOT = download_collection()
        except Exception as err:
            raise RuntimeError(
                f"Could not download {INFO['name']} from Mendeley Data ({err}).\n"
                f"Open https://doi.org/{INFO['doi']} in your browser and click 'Download All'. Then either paste the download's "
                "link (chrome://downloads, chain icon) into ZIP_URL and run again within 5 minutes, or upload the zip to Kaggle "
                "as a dataset (Create -> New Dataset), attach it with Add Input and run again."
            ) from None
    if INFO and (DATA_ROOT is None or not list_images(DATA_ROOT)):
        # A collection was asked for: never fall back to synthetic coins without saying so.
        raise RuntimeError(f"No images found for COLLECTION = {COLLECTION!r}. Attach the dataset with Add Input, "
                           "or turn Internet on so the notebook can download it. To try the pipeline on synthetic coins, set DEMO = True.")
if DEMO is None:
    DEMO = DATA_ROOT is None or not list_images(DATA_ROOT)
if DEMO:
    DATA_ROOT = make_demo_coins(Path(tempfile.mkdtemp(prefix="demo_coins_")))
    print("DEMO MODE: a small synthetic coin set was generated. Set COLLECTION (with Internet on) or attach a dataset for real results.")
DATA_ROOT = data_files_folder(DATA_ROOT)

paths = list_images(DATA_ROOT)
leaf_dirs = sorted({class_dir(p) for p in paths})
common = Path(os.path.commonpath([str(d) for d in leaf_dirs])) if len(leaf_dirs) > 1 else leaf_dirs[0].parent
def label_of(p):
    parts = class_dir(p).relative_to(common).parts or (class_dir(p).name,)
    return "/".join(parts[:LABEL_DEPTH] if LABEL_DEPTH else parts)

df = pd.DataFrame({"path": [str(p) for p in paths]})
df["label"] = [label_of(Path(p)) for p in df.path]
counts = df.label.value_counts()
dropped = counts[counts < MIN_IMAGES]
if len(dropped):
    print(f"Leaving out {len(dropped)} classes with fewer than {MIN_IMAGES} images:", dict(dropped))
    df = df[~df.label.isin(dropped.index)].reset_index(drop=True)
CLASSES = sorted(df.label.unique())
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
df["y"] = df.label.map(CLASS_TO_IDX)
# The group is the top-level folder (tradition, region or dynasty). A class directly at the top level is its own group,
# unless no class is nested at all (a flat dataset), when every class is in one group.
NESTED = any("/" in c for c in CLASSES)
GROUP_OF = {c: c.split("/")[0] if "/" in c else (c if NESTED else "all") for c in CLASSES}
df["group_name"] = df.label.map(GROUP_OF)
print(f"Data root: {common}")
if INFO and not DEMO and len(CLASSES) != INFO["classes"]:
    print(f"Note: {INFO['name']} is described with {INFO['classes']} classes; the folders give {len(CLASSES)}. "
          "Check the class list below (classes are the deepest folders that hold images).")
print(f"{len(df)} images in {len(CLASSES)} classes; top-level groups: {dict(Counter(GROUP_OF.values()))}")
print(df.groupby("group_name").label.agg(images="size", classes="nunique").to_string())
""")

code(r"""
def load_rgb(path):
    im = Image.open(path)
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(im, dtype=np.float32)
        a = (a - a.min()) / max(float(a.max() - a.min()), 1e-6) * 255
        im = Image.fromarray(a.astype(np.uint8))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    return im.convert("RGB")

# Background colour (median of the corner pixels) is used to fill the corners when images are rotated.
sample = df.sample(min(len(df), 200), random_state=SEED).path
corners = []
for p in sample:
    a = np.asarray(load_rgb(p).resize((64, 64)))
    corners += [a[:4, :4].reshape(-1, 3), a[:4, -4:].reshape(-1, 3), a[-4:, :4].reshape(-1, 3), a[-4:, -4:].reshape(-1, 3)]
BACKGROUND = tuple(int(v) for v in np.median(np.concatenate(corners), axis=0))
print("Background colour:", BACKGROUND)

# One example per class (first 24 classes)
show = df.groupby("label").head(1).head(24)
cols = 6; rows = math.ceil(len(show) / cols)
fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.85))
for ax in np.ravel(axes):
    ax.axis("off")
for ax, (_, r) in zip(np.ravel(axes), show.iterrows()):
    ax.imshow(load_rgb(r.path)); ax.set_title(r.label.split("/")[-1][:18], fontsize=7)
fig.suptitle("One image per class" + (" (demo coins)" if DEMO else ""), fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "samples.png", dpi=150); plt.show()
""")

md(r"""
## 2. Group duplicate photos, then split without leakage

Auction catalogues often show the same coin more than once. If one copy lands in training and another
in test, the test score is inflated. For each photo the notebook finds the coin against the background,
centres and scales on it, and keeps a 64×64 high-pass picture of the coin's **inside** (design and
inscriptions, not lighting). The outline and the background are masked out: coins photographed on a plain
background all have a strong outline, which would make different coins of similar shape look alike.
Each photo is compared with every other at 0°, 90°, 180° and 270°; photos that correlate above
`DUP_THRESHOLD`, or are byte-identical, are kept together in one group. `duplicate_groups.png` shows
groups to check by eye.
""")

code(r"""
from scipy import ndimage

def coin_mask(a, thresh=12):
    # Pixels that differ from the background (the median of the picture's border), holes filled.
    border = np.concatenate([a[:2].ravel(), a[-2:].ravel(), a[:, :2].ravel(), a[:, -2:].ravel()])
    diff = ndimage.gaussian_filter(np.abs(a - np.median(border)), 1.0)
    return ndimage.binary_fill_holes(diff > thresh)

def coin_thumb(path, size=64, rim=5):
    # High-pass picture of the coin's inside, centred and scaled on the coin(s), outline and background masked out.
    g = load_rgb(path).convert("L")
    g.thumbnail((256, 256))
    a = np.asarray(g, np.float32)
    m = coin_mask(a)
    if m.sum() > 0.02 * m.size:
        ys, xs = np.nonzero(m)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        half = 0.52 * max(ys.max() - ys.min(), xs.max() - xs.min()) + 1
        g = g.transform((size, size), Image.EXTENT, (cx + 0.5 - half, cy + 0.5 - half, cx + 0.5 + half, cy + 0.5 + half),
                        Image.BILINEAR, fillcolor=int(np.median(a)))
    else:
        g = g.resize((size, size), Image.BILINEAR)
    a = np.asarray(g, np.float32)
    inner = ndimage.binary_erosion(coin_mask(a), iterations=rim)
    if inner.sum() < 0.05 * size * size:            # no clear coin: use the whole picture
        inner = np.ones((size, size), bool)
    hp = a - np.asarray(g.filter(ImageFilter.GaussianBlur(2)), np.float32)
    hp = np.where(inner, hp, 0.0)
    hp[inner] -= hp[inner].mean()
    n = np.linalg.norm(hp)
    return (hp / n if n > 1e-6 else hp).astype(np.float32)

t0 = time.time()
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=8) as pool:       # reading the images is the slow part
    thumbs = np.stack(list(pool.map(coin_thumb, df.path)))
N = len(thumbs)
D0 = thumbs.reshape(N, -1)
parent = list(range(N))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i
def union(i, j):
    ri, rj = find(i), find(j)
    if ri != rj:
        parent[max(ri, rj)] = min(ri, rj)

by_hash = defaultdict(list)
for i, p in enumerate(df.path):
    by_hash[hashlib.md5(Path(p).read_bytes()).hexdigest()].append(i)
for idx in by_hash.values():
    for j in idx[1:]:
        union(idx[0], j)

for k in range(4):
    Dk = np.rot90(thumbs, k, axes=(1, 2)).reshape(N, -1)
    for s in range(0, N, 1024):
        S = D0[s:s + 1024] @ Dk.T
        rows_, cols_ = np.nonzero(S >= DUP_THRESHOLD)
        for a, b in zip(rows_ + s, cols_):
            if a != b:
                union(int(a), int(b))

df["group"] = [find(i) for i in range(N)]
sizes = df.group.value_counts()
multi = sizes[sizes > 1]
print(f"{N} images -> {df.group.nunique()} groups in {time.time() - t0:.1f} s; "
      f"{len(multi)} groups hold {int(multi.sum())} images that are copies or near-copies of each other.")
mixed = df[df.group.isin(multi.index)].groupby("group").label.nunique()
mixed = mixed[mixed > 1]
if len(mixed):
    print(f"\n{len(mixed)} duplicate groups span more than one class: the same photo filed under two classes, or a false match. "
          "Check them in duplicate_groups.png:")
    for g in mixed.index[:10]:
        rows = df[df.group == g]
        print("  ", "; ".join(f"{Path(p).name} [{l}]" for p, l in zip(rows.path, rows.label)))

# duplicate_groups.png: groups spanning classes first, then the largest groups, so the matches can be checked by eye
show_groups = list(mixed.index[:6]) + [g for g in multi.index if g not in set(mixed.index)][:max(0, 8 - min(len(mixed), 6))]
if show_groups:
    ncol = min(6, int(sizes[show_groups].max()))
    fig, axes = plt.subplots(len(show_groups), ncol, figsize=(ncol * 1.7, len(show_groups) * 1.9), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r, g in enumerate(show_groups):
        rows = df[df.group == g].head(ncol)
        for c, (pth, lab) in enumerate(zip(rows.path, rows.label)):
            im = load_rgb(pth); im.thumbnail((256, 256))
            axes[r, c].imshow(im)
            axes[r, c].set_title(f"{Path(pth).name}\n{lab.split('/')[-1][:20]}", fontsize=6.5,
                                 color="#D55E00" if g in set(mixed.index) else "black")
    fig.suptitle("Photos grouped as the same coin, one group per row\n(orange titles: the group spans several classes)", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "duplicate_groups.png", dpi=130); plt.show()
""")

code(r"""
def group_split(index, frac, seed):
    sub = df.loc[index]
    n_splits = max(2, int(round(1 / frac)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    keep, hold = next(sgkf.split(np.zeros(len(sub)), sub.y, sub.group))
    return sub.index[keep], sub.index[hold]

rest, test_idx = group_split(df.index, TEST_FRAC, SEED)
train_idx, val_idx = group_split(rest, VAL_FRAC / (1 - TEST_FRAC), SEED + 1)
df["split"] = "train"
df.loc[val_idx, "split"] = "val"
df.loc[test_idx, "split"] = "test"

# Every class needs at least one training group.
for c in CLASSES:
    if not ((df.label == c) & (df.split == "train")).any():
        g = df[(df.label == c)].group.iloc[0]
        df.loc[df.group == g, "split"] = "train"

assert df.groupby("group").split.nunique().max() == 1, "a duplicate group crosses splits"
df[["path", "label", "group", "split"]].to_csv(OUT / "splits.csv", index=False)
summary = df.pivot_table(index="group_name", columns="split", values="path", aggfunc="count", fill_value=0)
print(summary[["train", "val", "test"]].to_string())
missing_test = sorted(set(CLASSES) - set(df[df.split == "test"].label))
print(f"\nSplit sizes: {df.split.value_counts().to_dict()}. No duplicate group crosses splits.")
if missing_test:
    print(f"{len(missing_test)} classes are too small to appear in the test set: {missing_test[:10]}{' ...' if len(missing_test) > 10 else ''}")
""")

md(r"""
## 3. Train
""")

code(r"""
model = timm.create_model(MODEL_NAME, pretrained=PRETRAINED, num_classes=len(CLASSES))
cfg = model.pretrained_cfg if hasattr(model, "pretrained_cfg") else {}
MEAN = tuple(float(v) for v in cfg.get("mean", (0.485, 0.456, 0.406)))
STD = tuple(float(v) for v in cfg.get("std", (0.229, 0.224, 0.225)))
BICUBIC = transforms.InterpolationMode.BICUBIC

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), ratio=(0.9, 1.1), interpolation=BICUBIC),
    transforms.RandomRotation(15, interpolation=transforms.InterpolationMode.BILINEAR, fill=BACKGROUND),
    transforms.ColorJitter(0.25, 0.25, 0.15, 0.02),   # no flips: they would mirror the inscriptions
    transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([   # the web page repeats exactly this: resize (bicubic), scale to 0-1, normalise
    transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=BICUBIC),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])

class CoinDataset(Dataset):
    def __init__(self, frame, tf):
        self.paths, self.y, self.tf = list(frame.path), list(frame.y), tf
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        return self.tf(load_rgb(self.paths[i])), self.y[i]

splits = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
loader = lambda s, tf, shuffle: DataLoader(CoinDataset(splits[s], tf), batch_size=BATCH_SIZE, shuffle=shuffle,
                                          num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda", drop_last=False)
train_dl, val_dl, test_dl = loader("train", train_tf, True), loader("val", eval_tf, False), loader("test", eval_tf, False)

# Rare classes get more weight (inverse square root of frequency).
freq = np.bincount(splits["train"].y, minlength=len(CLASSES)).astype(np.float32)
w = 1 / np.sqrt(np.maximum(freq, 1)); w = w / w.mean()
criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, device=DEVICE), label_smoothing=LABEL_SMOOTHING)
model = model.to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
steps = EPOCHS * max(len(train_dl), 1); warm = max(len(train_dl), 1)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
use_amp = DEVICE.type == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(enabled=use_amp)

@torch.no_grad()
def predict_logits(net, dl):
    net.eval(); out, ys = [], []
    for x, y in dl:
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
            out.append(net(x.to(DEVICE, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()

def macro_f1(y, pred):
    return f1_score(y, pred, average="macro", labels=np.unique(y), zero_division=0)

history, best_f1, best_state, bad = [], -1.0, None, 0
print(f"Training {MODEL_NAME} (pretrained={PRETRAINED}) on {len(splits['train'])} images, validating on {len(splits['val'])}.")
for epoch in range(1, EPOCHS + 1):
    model.train(); t0 = time.time(); total = 0.0
    for x, y in train_dl:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        total += loss.item() * len(y)
    vl, vy = predict_logits(model, val_dl)
    vf1 = macro_f1(vy, vl.argmax(1)); vacc = accuracy_score(vy, vl.argmax(1))
    history.append({"epoch": epoch, "train_loss": total / len(splits["train"]), "val_macro_f1": vf1, "val_acc": vacc})
    flag = ""
    if vf1 > best_f1:
        best_f1, best_state, bad, flag = vf1, deepcopy(model.state_dict()), 0, "  *best*"
    else:
        bad += 1
    print(f"epoch {epoch:2d}  loss {history[-1]['train_loss']:.3f}  val acc {vacc:.3f}  val macro-F1 {vf1:.3f}  ({time.time() - t0:.0f} s){flag}")
    if bad >= PATIENCE:
        print(f"No improvement for {PATIENCE} epochs: stopping."); break

model.load_state_dict(best_state)
torch.save({"state_dict": best_state, "classes": CLASSES, "model_name": MODEL_NAME, "img_size": IMG_SIZE}, OUT / "best_model.pt")
h = pd.DataFrame(history); h.to_csv(OUT / "history.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
ax[0].plot(h.epoch, h.train_loss, color=OKABE_ITO[0]); ax[0].set(xlabel="Epoch", ylabel="Training loss")
ax[1].plot(h.epoch, h.val_macro_f1, color=OKABE_ITO[1]); ax[1].set(xlabel="Epoch", ylabel="Validation macro-F1", ylim=(0, 1))
fig.tight_layout(); fig.savefig(OUT / "learning_curves.png", dpi=150); plt.show()
""")

md(r"""
## 4. Test-set results
The test set was not used for training, model selection or calibration.
""")

code(r"""
val_logits, val_y = predict_logits(model, val_dl)
test_logits, test_y = predict_logits(model, test_dl)

def softmax(z, T=1.0):
    z = z / T; z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)

probs = softmax(test_logits); pred = probs.argmax(1)
k = min(5, len(CLASSES))
group_idx = {g: i for i, g in enumerate(sorted(set(GROUP_OF.values())))}
to_group = np.array([group_idx[GROUP_OF[c]] for c in CLASSES])
results = {
    "test_images": int(len(test_y)), "test_classes": int(len(np.unique(test_y))),
    "accuracy": float(accuracy_score(test_y, pred)),
    "macro_f1": float(macro_f1(test_y, pred)),
    "balanced_accuracy": float(balanced_accuracy_score(test_y, pred)),
    f"top{k}_accuracy": float(top_k_accuracy_score(test_y, probs, k=k, labels=np.arange(len(CLASSES)))),
}
# The tradition, region or period: the sum of its classes' probabilities, as the web page shows it
onehot = np.eye(len(group_idx))[to_group]
gpred, gtrue = (probs @ onehot).argmax(1), to_group[test_y]
results["group_accuracy"] = float((gpred == gtrue).mean())
results["group_macro_f1"] = float(f1_score(gtrue, gpred, average="macro", labels=np.unique(gtrue), zero_division=0))

# Copies of one photo filed under different classes cap the type-level score: only one of their labels can be predicted.
# Score again on the test photos whose duplicate group carries a single label, and list the conflicts for checking.
labels_per_group = df.groupby("group").label.nunique()
clean = (splits["test"].group.map(labels_per_group) == 1).to_numpy()
results["clean_test_images"] = int(clean.sum())
if clean.any() and not clean.all():
    results["clean_accuracy"] = float((pred[clean] == test_y[clean]).mean())
    results[f"clean_top{k}_accuracy"] = float(top_k_accuracy_score(test_y[clean], probs[clean], k=k, labels=np.arange(len(CLASSES))))
conflicts = df[df.group.map(labels_per_group) > 1].sort_values(["group", "label"])
conflicts[["group", "label", "path"]].to_csv(OUT / "label_conflicts.csv", index=False)
print(f"{len(conflicts)} photos in {conflicts.group.nunique()} duplicate groups carry more than one label (label_conflicts.csv); "
      f"{int((~clean).sum())} of them are in the test set.")
for key, v in results.items():
    print(f"{key:>18}: {v:.3f}" if isinstance(v, float) else f"{key:>18}: {v}")
present = np.unique(test_y)
report = pd.DataFrame(classification_report(test_y, pred, labels=present, target_names=[CLASSES[i] for i in present],
                                            output_dict=True, zero_division=0)).T
report.to_csv(OUT / "classification_report.csv")
print("\nWeakest classes on the test set:")
print(report.iloc[:-3].sort_values("f1-score").head(8)[["precision", "recall", "f1-score", "support"]].round(2).to_string())
""")

code(r"""
cm = confusion_matrix(test_y, pred, labels=np.arange(len(CLASSES)))
cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
K = len(CLASSES); side = min(max(4.5, 0.2 * K + 2), 14)
fig, ax = plt.subplots(figsize=(side, side * 0.92))
im = ax.imshow(cmn, cmap="viridis", vmin=0, vmax=1)
short = [c.split("/")[-1][:20] for c in CLASSES]
fs = 8 if K <= 20 else 6 if K <= 45 else 5
ax.set_xticks(range(K)); ax.set_xticklabels(short, rotation=90, fontsize=fs)
ax.set_yticks(range(K)); ax.set_yticklabels(short, fontsize=fs)
ax.set(xlabel="Predicted class", ylabel="True class")
ax.set_title(f"Test confusion matrix, row-normalised (n = {len(test_y)} images)", loc="left")
# Lines between top-level groups
bounds = [i for i in range(1, K) if GROUP_OF[CLASSES[i]] != GROUP_OF[CLASSES[i - 1]]]
for b in bounds:
    ax.axhline(b - 0.5, color="white", lw=0.8); ax.axvline(b - 0.5, color="white", lw=0.8)
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Share of the true class")
fig.tight_layout(); fig.savefig(OUT / "confusion_matrix.png", dpi=200); plt.show()

off = [(cm[i, j], CLASSES[i], CLASSES[j]) for i in range(K) for j in range(K) if i != j and cm[i, j] > 0]
print("Most frequent confusions (count, true -> predicted):")
for n, a, b in sorted(off, reverse=True)[:10]:
    print(f"  {n:3d}  {a}  ->  {b}")
""")

md(r"""
## 5. Calibration
A model that says 90 % should be right about 90 % of the time. One temperature `T` is fitted on the
validation set (not the test set) and divides the logits before the softmax; it changes the confidence
but never the predicted class.
""")

code(r"""
def ece(p, y, bins=15):
    conf, hit = p.max(1), p.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(e)

def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())

def fit_temperature(logits, y):
    # Minimise the validation negative log-likelihood over T in [0.05, 20]: a fine grid, then a finer one.
    def loss(T):
        return nll(softmax(logits, T), y)
    grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 400))
    best = grid[np.argmin([loss(T) for T in grid])]
    fine = np.exp(np.linspace(np.log(best) - 0.02, np.log(best) + 0.02, 81))
    return float(fine[np.argmin([loss(T) for T in fine])])

TEMPERATURE = fit_temperature(val_logits, val_y)
probs_cal = softmax(test_logits, TEMPERATURE)
results.update({"temperature": TEMPERATURE,
                "ece_before": ece(probs, test_y), "ece_after": ece(probs_cal, test_y),
                "nll_before": nll(probs, test_y), "nll_after": nll(probs_cal, test_y)})
print(f"Temperature T = {TEMPERATURE:.3f}")
print(f"Test ECE  {results['ece_before']:.3f} -> {results['ece_after']:.3f}   (lower is better)")
print(f"Test NLL  {results['nll_before']:.3f} -> {results['nll_after']:.3f}")

def reliability(ax, p, y, title, bins=10):
    conf, hit = p.max(1), p.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1); mids = (edges[:-1] + edges[1:]) / 2
    acc = [hit[(conf > lo) & (conf <= hi)].mean() if ((conf > lo) & (conf <= hi)).any() else np.nan for lo, hi in zip(edges[:-1], edges[1:])]
    ax.bar(mids, acc, width=1 / bins * 0.9, color=OKABE_ITO[0], label="Observed accuracy")
    ax.plot([0, 1], [0, 1], ls="--", color="0.4", lw=1, label="Perfect calibration")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence", title=f"{title}: ECE {ece(p, y):.3f}")
    ax.title.set_fontsize(9); ax.title.set_ha("left"); ax.title.set_x(0)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
reliability(ax[0], probs, test_y, "Before"); reliability(ax[1], probs_cal, test_y, f"After (T = {TEMPERATURE:.2f})")
ax[0].set_ylabel("Accuracy"); ax[1].legend(frameon=False, loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "reliability.png", dpi=150); plt.show()
""")

md(r"""
## 6. Export for the web page
`model.onnx` takes a batch of RGB images (`N×3×H×W`, resized and normalised as in `labels.json`) and
returns calibrated class probabilities. `labels.json` holds the classes, the preprocessing and the test results.
The folder `hf_model_repo/` (also zipped as `coin_model.zip`) is ready to upload to a free Hugging Face model repository:
the model goes into a sub-folder named after the collection (for example `bengal-sultanate/`), so the three models can share one repository.
""")

code(r"""
class Deploy(nn.Module):
    def __init__(self, net, temperature):
        super().__init__()
        self.net = net
        self.register_buffer("inv_t", torch.tensor(1.0 / temperature, dtype=torch.float32))
    def forward(self, x):
        return torch.softmax(self.net(x) * self.inv_t, dim=1)

deploy = Deploy(deepcopy(model).float().cpu().eval(), TEMPERATURE).eval()
onnx_path = OUT / "model.onnx"
MODEL_FOLDER = "demo" if DEMO else (COLLECTION or "custom")
PAGE_URL = "https://ariful21m.github.io/bengal-numismatic-atlas/classify.html"
meta = {
    "format": "bengal-coin-classifier/1",
    "classes": CLASSES,
    "display_names": [c.split("/")[-1].replace("_", " ") for c in CLASSES],
    "groups": [GROUP_OF[c] for c in CLASSES],
    "input": {"size": IMG_SIZE, "mean": list(MEAN), "std": list(STD), "resize": "bicubic, to size x size",
              "layout": "NCHW", "color": "RGB", "scale": "0-1"},
    "temperature": TEMPERATURE,
    "model_name": MODEL_NAME, "pretrained": PRETRAINED,
    "collection": MODEL_FOLDER,
    "dataset": "demo (synthetic coins)" if DEMO else (COLLECTION or Path(common).name),
    "dataset_name": "Demo (synthetic coins)" if DEMO else (DATASET_NAME or INFO.get("name") or Path(common).name),
    "dataset_citation": "" if DEMO else (DATASET_CITATION if DATASET_CITATION is not None else INFO.get("citation", "")),
    "label_depth": LABEL_DEPTH, "split_seed": SEED, "duplicate_threshold": DUP_THRESHOLD,
    "test_results": {k: round(v, 4) if isinstance(v, float) else v for k, v in results.items()},
    "created": str(date.today()),
}
# A few test images for the web page's examples (one per class, chosen at random, not by result)
REPO = OUT / "hf_model_repo"
DEST = REPO / MODEL_FOLDER
if REPO.exists():
    shutil.rmtree(REPO)
(DEST / "examples").mkdir(parents=True)
examples = []
if SHARE_EXAMPLES:
    pool = splits["test"].groupby("label").head(1).sample(frac=1.0, random_state=SEED).head(SHARE_EXAMPLES)
    for j, r in enumerate(pool.itertuples()):
        name = f"examples/example_{j + 1}.jpg"
        im = load_rgb(r.path); im.thumbnail((512, 512)); im.save(DEST / name, quality=92)
        examples.append({"file": name, "label": r.label, "display": r.label.split("/")[-1].replace("_", " ")})
meta["examples"] = examples
for folder in (OUT, DEST):
    (folder / "labels.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
(OUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

# Model card (README.md of the Hugging Face model repository)
r = meta["test_results"]
metric_rows = [(n, r[key]) for key, n in [
               ("group_accuracy", "Tradition, region or period: accuracy"), ("group_macro_f1", "Tradition, region or period: macro-F1"),
               ("accuracy", "Exact type or ruler: accuracy"), (f"top{k}_accuracy", f"Exact type or ruler: top-{k} accuracy"),
               ("macro_f1", "Exact type or ruler: macro-F1"), ("balanced_accuracy", "Exact type or ruler: balanced accuracy"),
               ("clean_accuracy", "Exact type or ruler, test photos without conflicting labels: accuracy"),
               (f"clean_top{k}_accuracy", f"Exact type or ruler, test photos without conflicting labels: top-{k} accuracy"),
               ("ece_before", "Expected calibration error, before scaling"), ("ece_after", "Expected calibration error, after scaling")] if key in r]
FRONT = ["---", f"license: {MODEL_LICENSE}", "library_name: onnx", "pipeline_tag: image-classification",
         "tags:", "- numismatics", "- coins", "- cultural-heritage", "- onnx", "- timm", "---", ""]
card = [
    f"# Bengal coin classifier: {meta['dataset_name']}", "",
    f"Identifies {len(CLASSES)} coin types from a photo. Trained with the leak-free notebook of the "
    "[Bengal Numismatic Atlas](https://github.com/Ariful21m/bengal-numismatic-atlas).", "",
    f"**Try it in your browser** (the photo never leaves your device): {PAGE_URL}#{MODEL_FOLDER}", "",
    "## Test results", "",
    "Coins of one tradition, region or period look alike; telling the exact type or ruler apart depends on small details of the "
    "inscription, symbols and dots. The model is therefore read at two levels: the tradition, region or period, which it identifies "
    "reliably, and the exact type or ruler, where its top 5 are candidates for an expert to check against the inscription.", "",
    f"On {r.get('test_images', '?')} test images that were never used for training, model selection or calibration:", "",
    "| Metric | Value |", "|---|---|"] + [f"| {n} | {v:.3f} |" for n, v in metric_rows] + ["",
    "Exact and near-duplicate photos, including rotated, re-cropped and recoloured copies, were grouped before splitting, so no coin appears in more than one split.",
    f"{int((df.group.map(df.group.value_counts()) > 1).sum())} of the {len(df)} photos have at least one near-copy in the dataset. "
    "Some copies are filed under different classes (listed in `label_conflicts.csv` in the notebook output); only one of their labels "
    "can be predicted, so the type-level score is also given for the test photos without such conflicts.",
    "The split is in `splits.csv` in the notebook output.", "",
    "## Files", "",
    "- `model.onnx`: input `image`, N×3×S×S RGB, resized with bicubic interpolation, scaled to 0–1 and normalised with the mean and std in `labels.json`; output `probabilities`, calibrated, summing to 1.",
    "- `labels.json`: classes, groups, preprocessing, temperature and test results.",
    "- `examples/`: a few test images, one per class, chosen at random.", "",
    "## Use in Python", "", "```python",
    "import json, numpy as np, onnxruntime as ort",
    "from PIL import Image",
    "meta = json.load(open('labels.json'))",
    "s = meta['input']['size']",
    "im = Image.open('coin.jpg').convert('RGB').resize((s, s), Image.BICUBIC)",
    "x = (np.asarray(im, np.float32) / 255 - meta['input']['mean']) / meta['input']['std']",
    "p = ort.InferenceSession('model.onnx').run(None, {'image': x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]",
    "print(meta['classes'][p.argmax()], round(float(p.max()), 3))",
    "```", "",
    "## Training", "",
    f"- Network: `{MODEL_NAME}`, ImageNet-pretrained: {PRETRAINED}, input {IMG_SIZE}×{IMG_SIZE} px",
    f"- Data: {len(df)} images in {len(CLASSES)} classes; stratified 70/15/15 split by duplicate group (seed {SEED})",
    f"- Temperature scaling: T = {TEMPERATURE:.3f}, fitted on the validation set", "",
    "## Data", "", meta["dataset_citation"] or "See the dataset's own licence and citation.", "",
    "## Limitations", "",
    "- Trained on catalogue photographs; phone photos with glare, shadows or clutter may score lower.",
    "- The model always answers with one of its classes, so an unseen coin type still gets a label, usually with low confidence.",
    "- It identifies types, not authenticity or value.",
]
(DEST / "README.md").write_text("\n".join(card) + "\n", encoding="utf-8")

# Front page of the repository: the same text on every run, so uploading one collection never changes the others.
rows = [f"| [`{k}/`](https://huggingface.co/{HF_REPO_ID}/tree/main/{k}) | {v['name']} | [classify]({PAGE_URL}#{k}) | {v['citation']} |"
        for k, v in COLLECTIONS.items()]
front = FRONT + [
    "# Bengal coin classifiers", "",
    "Image classifiers for historical coins of Bengal and North-East India, one per dataset, trained with the leak-free notebook of the "
    "[Bengal Numismatic Atlas](https://github.com/Ariful21m/bengal-numismatic-atlas). "
    "They run in the browser with ONNX Runtime Web, so a visitor's photo never leaves the device.", "",
    "| Folder | Collection | Web page | Data |", "|---|---|---|---|"] + rows + ["",
    "Each folder holds `model.onnx` (calibrated class probabilities), `labels.json` (classes, preprocessing, temperature and test results), "
    "`README.md` (test results and how to use the model) and `examples/`. A folder appears once its model has been trained.", "",
    "Duplicate and near-duplicate photos, including rotated copies, were grouped before the train/validation/test split, "
    "so the test results are not inflated by copies of training images.", "",
    "The model weights are released under CC BY 4.0; the images belong to the cited datasets (CC BY 4.0).", ""]
(REPO / "README.md").write_text("\n".join(front), encoding="utf-8")

if onnx is not None:
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    kw = dict(input_names=["image"], output_names=["probabilities"], opset_version=17,
              dynamic_axes={"image": {0: "batch"}, "probabilities": {0: "batch"}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(deploy, dummy, str(onnx_path), dynamo=False, **kw)
        except TypeError:   # older PyTorch without the dynamo argument
            torch.onnx.export(deploy, dummy, str(onnx_path), **kw)
    onnx.checker.check_model(str(onnx_path))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    xb = torch.stack([eval_tf(load_rgb(p)) for p in splits["test"].path[:8]])
    with torch.no_grad():
        ref = deploy(xb).numpy()
    got = sess.run(None, {"image": xb.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    assert diff < 1e-4, f"ONNX and PyTorch disagree by {diff}"
    print(f"Exported {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB). ONNX Runtime matches PyTorch (max difference {diff:.1e}).")
    shutil.copy(onnx_path, DEST / "model.onnx")
    with zipfile.ZipFile(OUT / "coin_model.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(REPO.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(REPO).as_posix())
    print(f"Ready to publish: {REPO} (also zipped as {OUT / 'coin_model.zip'}): README.md and {MODEL_FOLDER}/ "
          f"with model.onnx, labels.json, README.md and {len(examples)} examples")
else:
    print("ONNX is not available, so model.onnx was not written. best_model.pt and labels.json were saved.")
""")

code(r"""
# ---- Optional: publish to Hugging Face from here (set UPLOAD_TO_HF = True in the settings cell) ----
def hf_token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for getter in ("kaggle", "colab"):
        try:
            if getter == "kaggle":
                from kaggle_secrets import UserSecretsClient
                return UserSecretsClient().get_secret("HF_TOKEN")
            from google.colab import userdata
            return userdata.get("HF_TOKEN")
        except Exception:
            pass
    return None

if not UPLOAD_TO_HF:
    print("Upload skipped (UPLOAD_TO_HF = False). Download coin_model.zip and upload it by hand, as in Next steps.")
elif DEMO:
    print("Upload skipped: this is a demo model.")
elif not (DEST / "model.onnx").is_file():
    print("Upload skipped: model.onnx was not exported.")
elif not hf_token():
    print("Upload skipped: no secret named HF_TOKEN. Kaggle: Add-ons -> Secrets; Colab: the key icon. Use a token with write access.")
else:
    try:
        from huggingface_hub import HfApi
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=False)
        from huggingface_hub import HfApi
    api = HfApi(token=hf_token())
    api.create_repo(HF_REPO_ID, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(REPO), repo_id=HF_REPO_ID, repo_type="model",
                      commit_message=f"{MODEL_FOLDER}: {MODEL_NAME}, macro-F1 {results['macro_f1']:.3f}")
    print(f"Uploaded to https://huggingface.co/{HF_REPO_ID}/tree/main/{MODEL_FOLDER}. The web page {PAGE_URL}#{MODEL_FOLDER} now uses it.")
""")

code(r"""
print("Summary" + (" (DEMO MODE, synthetic coins)" if DEMO else ""))
print(f"  data: {len(df)} images, {len(CLASSES)} classes, {df.group.nunique()} duplicate-free groups")
print(f"  model: {MODEL_NAME}, image size {IMG_SIZE}")
print(f"  test, tradition/region/period: accuracy {results['group_accuracy']:.3f}, macro-F1 {results['group_macro_f1']:.3f}")
print(f"  test, exact type or ruler: accuracy {results['accuracy']:.3f}, macro-F1 {results['macro_f1']:.3f}, top-{k} {results[f'top{k}_accuracy']:.3f}")
if "clean_accuracy" in results:
    print(f"  test photos without conflicting labels ({results['clean_test_images']}): type accuracy {results['clean_accuracy']:.3f}, "
          f"top-{k} {results[f'clean_top{k}_accuracy']:.3f}")
print(f"  calibration: ECE {results['ece_before']:.3f} -> {results['ece_after']:.3f} with T = {TEMPERATURE:.2f}")
print("\nFiles in", OUT.resolve())
for p in sorted(OUT.iterdir()):
    print(f"  {p.name:28s} {p.stat().st_size / 1e6:8.2f} MB")
""")

md(r"""
## Next steps
1. Download `coin_model.zip` from the *Output* panel and unzip it: a `README.md` and a folder named after the collection
   (for example `bengal-sultanate/`) with `model.onnx`, `labels.json`, `README.md` and `examples/`.
2. On Hugging Face, open your free **model** repository (not a Space), for example `bengal-coin-classifier`, and upload the
   `README.md` and the whole collection folder (drag the folder in, so that its name is kept). Or set `UPLOAD_TO_HF = True`.
3. The web page `classify.html#<collection>` of the atlas loads the model from that folder. If your repository has another
   name, change `model` in the atlas's `data/links.js`.
4. Report the numbers from `metrics.json` together with `splits.csv`, so that others can reproduce the split.
5. Change `COLLECTION` and run again for the next dataset.

To compare models, change `MODEL_NAME` (for example `convnext_tiny.fb_in22k_ft_in1k` or `mobilenetv3_large_100.ra_in1k`) and re-run.
To classify at a coarser level, set `LABEL_DEPTH = 1` (tradition or region).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "gpu", "isInternetEnabled": True},
}
nbf.write(nb, OUT)
print(f"wrote {OUT} with {len(cells)} cells")
