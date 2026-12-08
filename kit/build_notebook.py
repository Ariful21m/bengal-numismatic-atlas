"""Write kit/bengal_coin_classifier.ipynb from the cells below.

Edit the cells here, then run:  python kit/build_notebook.py
The test suite executes the generated notebook end to end in demo mode.
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUT = HERE / "bengal_coin_classifier.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Bengal coin classifier: leak-free training, calibration and ONNX export

This notebook trains an image classifier for a folder-organised coin dataset, such as
[Ancient Bengal coins](https://doi.org/10.17632/hpcxjy2z4v.1) (52 classes) or
[North-Eastern Indian coins](https://doi.org/10.17632/275grzntd3.3), and exports it for the
[coin classifier web page](https://ariful21m.github.io/bengal-numismatic-atlas/classify.html), which runs the model in the visitor's browser.

**What it does**
1. Finds the class folders by itself (any depth; `obverse`/`reverse` sub-folders are merged into their coin type).
2. Groups exact and near-duplicate photos, including rotated copies, so that no coin appears in both the training and the test set.
3. Makes a stratified 70/15/15 split by group and saves it to `splits.csv`.
4. Fine-tunes a pretrained network with `timm`.
5. Reports accuracy, macro-F1, top-5 accuracy, accuracy at the tradition or region level, and a confusion matrix.
6. Calibrates the confidence scores with temperature scaling and reports the expected calibration error (ECE) before and after.
7. Exports `model.onnx` and `labels.json`, checks that ONNX Runtime gives the same answers as PyTorch, and writes a model card
   and a few example images: everything a free Hugging Face model repository needs to serve the web page.

**Run it on Kaggle**
1. *Add Input* → search for the dataset (or upload the Mendeley zip as your own dataset).
2. *Settings* → Accelerator **GPU T4 x2** or **P100**, and Internet **on** (needed to download the pretrained weights).
3. *Run All*. About 15–30 minutes on a GPU. The results are in `/kaggle/working/coin_model/`.

With no dataset attached, the notebook runs in **demo mode** on a small set of synthetic coins, so you can see every step work first.
""")

code(r"""
# ---- Settings: the only cell you normally need to edit ----
import os

DATA_ROOT = None        # None = find the images under /kaggle/input automatically
LABEL_DEPTH = None      # None = one class per leaf folder; 1 = top-level folder only (e.g. region), 2 = two levels, ...
MODEL_NAME = "efficientnet_b0.ra_in1k"  # any timm model; small and fast in a browser (about 16 MB).
                                        # For the best accuracy try "convnext_tiny.fb_in22k_ft_in1k" (about 110 MB).
PRETRAINED = True
IMG_SIZE = 288
BATCH_SIZE = 32
EPOCHS = 25
LR = 2e-4
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
PATIENCE = 6            # stop after this many epochs without a better validation macro-F1
TEST_FRAC = 0.15
VAL_FRAC = 0.15
MIN_IMAGES = 3          # classes with fewer images are left out (and listed)
DUP_THRESHOLD = 0.95    # correlation of high-pass 64x64 thumbnails above which two photos count as the same coin
SEED = 42
NUM_WORKERS = 2
OUT_DIR = "/kaggle/working/coin_model" if os.path.isdir("/kaggle/working") else "coin_model"
DEMO = None             # None = demo mode only if no images are found; True/False to force

# For the published model (model card, web page)
DATASET_NAME = None     # e.g. "Ancient Bengal coins"; None = the dataset folder name
DATASET_CITATION = ""   # e.g. "Al Mamoon et al. (2026), Data in Brief 68, 113117, doi:10.1016/j.dib.2026.113117 (CC BY 4.0)"
SHARE_EXAMPLES = 6      # test images copied (as JPEG) for the web page's examples; 0 = none. Check the dataset licence.
MODEL_LICENSE = "cc-by-4.0"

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

def make_demo_coins(root, n_per_class=24, size=96, seed=0):
    # Draw a small synthetic coin set in nested folders, with planted duplicates.
    rng = np.random.default_rng(seed)
    classes = ["Kingdom_A/King_1", "Kingdom_A/King_2", "Kingdom_A/King_3", "Kingdom_B/King_4",
               "Kingdom_B/King_5", "Kingdom_C/Dynasty_X/King_6", "Kingdom_C/King_7"]
    metal = {"Kingdom_A": (196, 160, 70), "Kingdom_B": (175, 178, 182), "Kingdom_C": (170, 110, 70)}
    root = Path(root)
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
    src = sorted((root / classes[0]).glob("coin_*.tif"))[1]
    shutil.copy(src, root / classes[1] / "dup_wrong_class.tif"); planted.append((str(src), str(root / classes[1] / "dup_wrong_class.tif")))
    (root / "planted_duplicates.json").write_text(json.dumps(planted))
    return root

def list_images(root):
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXT and p.is_file() and not p.name.startswith("."))

def class_dir(p):
    d = p.parent
    while d.name.lower() in SIDE_FOLDERS:
        d = d.parent
    return d

def find_data_root():
    base = Path("/kaggle/input")
    if not base.is_dir():
        return None
    counts = Counter()
    for p in base.rglob("*"):
        if p.suffix.lower() in IMAGE_EXT:
            rel = p.relative_to(base).parts
            counts[base.joinpath(*rel[:2]) if len(rel) > 2 and rel[0] == "datasets" else base / rel[0]] += 1
    if not counts:
        return None
    best, n = counts.most_common(1)[0]
    if len(counts) > 1:
        print("Several inputs hold images; using the largest. Set DATA_ROOT to choose:", dict(counts))
    return best

if DATA_ROOT is None:
    DATA_ROOT = find_data_root()
if DEMO is None:
    DEMO = DATA_ROOT is None or not list_images(DATA_ROOT)
if DEMO:
    DATA_ROOT = make_demo_coins(Path(tempfile.mkdtemp(prefix="demo_coins_")))
    print("DEMO MODE: no dataset attached, so a small synthetic coin set was generated. Attach a dataset and re-run for real results.")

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
df["group_name"] = [c.split("/")[0] if "/" in c else "all" for c in df.label]
GROUP_OF = {c: (c.split("/")[0] if "/" in c else "all") for c in CLASSES}
print(f"Data root: {common}")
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
in test, the test score is inflated. Each photo is reduced to a 64×64 high-pass thumbnail (edges and
inscriptions, not lighting), compared with every other photo at 0°, 90°, 180° and 270°, and photos that
correlate above `DUP_THRESHOLD`, or are byte-identical, are kept together in one group.
""")

code(r"""
def hp_thumb(path, size=64):
    g = load_rgb(path).convert("L").resize((size, size), Image.BILINEAR)
    a = np.asarray(g, np.float32) - np.asarray(g.filter(ImageFilter.GaussianBlur(2)), np.float32)
    a -= a.mean()
    n = np.linalg.norm(a)
    return a / n if n > 1e-6 else np.zeros_like(a)

t0 = time.time()
thumbs = np.stack([hp_thumb(p) for p in df.path])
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
    print(f"\n{len(mixed)} duplicate groups span more than one class. Check these for labelling errors:")
    for g in mixed.index[:10]:
        rows = df[df.group == g]
        print("  ", "; ".join(f"{Path(p).name} [{l}]" for p, l in zip(rows.path, rows.label)))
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
    "group_accuracy": float((to_group[pred] == to_group[test_y]).mean()),
}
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
The folder `hf_model_repo/` (also zipped as `coin_model.zip`) is ready to upload to a free Hugging Face model repository.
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
meta = {
    "format": "bengal-coin-classifier/1",
    "classes": CLASSES,
    "display_names": [c.split("/")[-1].replace("_", " ") for c in CLASSES],
    "groups": [GROUP_OF[c] for c in CLASSES],
    "input": {"size": IMG_SIZE, "mean": list(MEAN), "std": list(STD), "resize": "bicubic, to size x size",
              "layout": "NCHW", "color": "RGB", "scale": "0-1"},
    "temperature": TEMPERATURE,
    "model_name": MODEL_NAME, "pretrained": PRETRAINED,
    "dataset": "demo (synthetic coins)" if DEMO else Path(common).name,
    "dataset_name": "Demo (synthetic coins)" if DEMO else (DATASET_NAME or Path(common).name),
    "dataset_citation": "" if DEMO else DATASET_CITATION,
    "label_depth": LABEL_DEPTH, "split_seed": SEED, "duplicate_threshold": DUP_THRESHOLD,
    "test_results": {k: round(v, 4) if isinstance(v, float) else v for k, v in results.items()},
    "created": str(date.today()),
}
# A few test images for the web page's examples (one per class, chosen at random, not by result)
REPO = OUT / "hf_model_repo"
if REPO.exists():
    shutil.rmtree(REPO)
(REPO / "examples").mkdir(parents=True)
examples = []
if SHARE_EXAMPLES:
    pool = splits["test"].groupby("label").head(1).sample(frac=1.0, random_state=SEED).head(SHARE_EXAMPLES)
    for j, r in enumerate(pool.itertuples()):
        name = f"examples/example_{j + 1}.jpg"
        im = load_rgb(r.path); im.thumbnail((512, 512)); im.save(REPO / name, quality=92)
        examples.append({"file": name, "label": r.label, "display": r.label.split("/")[-1].replace("_", " ")})
meta["examples"] = examples
for folder in (OUT, REPO):
    (folder / "labels.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
(OUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

# Model card (README.md of the Hugging Face model repository)
r = meta["test_results"]
metric_rows = [(n, r[key]) for key, n in [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy"),
               (f"top{k}_accuracy", f"Top-{k} accuracy"), ("group_accuracy", "Accuracy at the tradition or region level"),
               ("ece_before", "Expected calibration error, before scaling"), ("ece_after", "Expected calibration error, after scaling")] if key in r]
card = [
    "---", f"license: {MODEL_LICENSE}", "library_name: onnx", "pipeline_tag: image-classification",
    "tags:", "- numismatics", "- coins", "- cultural-heritage", "- onnx", "- timm", "---", "",
    f"# Bengal coin classifier: {meta['dataset_name']}", "",
    f"Identifies {len(CLASSES)} coin types from a photo. Trained with the leak-free notebook of the "
    "[Bengal Numismatic Atlas](https://github.com/Ariful21m/bengal-numismatic-atlas).", "",
    "**Try it in your browser** (the photo never leaves your device): https://ariful21m.github.io/bengal-numismatic-atlas/classify.html", "",
    "## Test results", "",
    f"On {r.get('test_images', '?')} test images that were never used for training, model selection or calibration:", "",
    "| Metric | Value |", "|---|---|"] + [f"| {n} | {v:.3f} |" for n, v in metric_rows] + ["",
    "Exact and near-duplicate photos, including rotated copies, were grouped before splitting, so no coin appears in more than one split.",
    "The split is in `splits.csv` in the notebook output.", "",
    "## Files", "",
    "- `model.onnx`: input `image`, N×3×S×S RGB, resized with bicubic interpolation, scaled to 0–1 and normalised with the mean and std in `labels.json`; output `probabilities`, calibrated, summing to 1.",
    "- `labels.json`: classes, groups, preprocessing, temperature and test results.",
    "- `examples/`: a few test images.", "",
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
(REPO / "README.md").write_text("\n".join(card) + "\n", encoding="utf-8")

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
    shutil.copy(onnx_path, REPO / "model.onnx")
    with zipfile.ZipFile(OUT / "coin_model.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(REPO.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(REPO).as_posix())
    print(f"Ready to publish: {REPO} (also zipped as {OUT / 'coin_model.zip'}): model.onnx, labels.json, README.md, {len(examples)} examples")
else:
    print("ONNX is not available, so model.onnx was not written. best_model.pt and labels.json were saved.")
""")

code(r"""
print("Summary" + (" (DEMO MODE, synthetic coins)" if DEMO else ""))
print(f"  data: {len(df)} images, {len(CLASSES)} classes, {df.group.nunique()} duplicate-free groups")
print(f"  model: {MODEL_NAME}, image size {IMG_SIZE}")
print(f"  test: accuracy {results['accuracy']:.3f}, macro-F1 {results['macro_f1']:.3f}, top-{k} {results[f'top{k}_accuracy']:.3f}, "
      f"group accuracy {results['group_accuracy']:.3f}")
print(f"  calibration: ECE {results['ece_before']:.3f} -> {results['ece_after']:.3f} with T = {TEMPERATURE:.2f}")
print("\nFiles in", OUT.resolve())
for p in sorted(OUT.iterdir()):
    print(f"  {p.name:28s} {p.stat().st_size / 1e6:8.2f} MB")
""")

md(r"""
## Next steps
1. Download `coin_model.zip` from the *Output* panel and unzip it: `model.onnx`, `labels.json`, `README.md` and `examples/`.
2. On Hugging Face, create a free **model** repository (not a Space), for example `bengal-coin-classifier`, and upload those
   files and the `examples` folder. The model card (`README.md`) already contains your test results.
3. The web page `classify.html` of the atlas loads the model from that repository. If you used another name, change `model`
   in the atlas's `data/links.js`.
4. Report the numbers from `metrics.json` together with `splits.csv`, so that others can reproduce the split.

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
