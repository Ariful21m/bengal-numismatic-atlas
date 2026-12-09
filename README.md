# Bengal Numismatic Atlas

[![tests](https://github.com/Ariful21m/bengal-numismatic-atlas/actions/workflows/tests.yml/badge.svg)](https://github.com/Ariful21m/bengal-numismatic-atlas/actions/workflows/tests.yml)
[![Atlas](https://img.shields.io/badge/atlas-live-b8862f)](https://ariful21m.github.io/bengal-numismatic-atlas/)
[![Classifier](https://img.shields.io/badge/classifier-in%20your%20browser-0072B2)](https://ariful21m.github.io/bengal-numismatic-atlas/classify.html)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25012370.svg)](https://doi.org/10.5281/zenodo.25012370)

**An interactive, sourced timeline and map of the coinage of Bengal and North-East India (c. 600 BCE–1947 CE),
linked to three open coin-image datasets (11,798 images, 156 classes), plus a leak-free kit for training and calibrating coin classifiers that run in any browser (published for Ancient Bengal and North-East India).**

**Live atlas:** https://ariful21m.github.io/bengal-numismatic-atlas/ · **Coin classifier:** https://ariful21m.github.io/bengal-numismatic-atlas/classify.html

![Timeline, map and a tradition card](docs/screenshots/atlas-explore.png)

## Why

Machine-learning datasets of historical coins are now public, but two things are missing around them:

1. **Context.** A classifier label like `Samatata/Type 14` means little without the history behind it. The atlas
   puts ten coinage traditions on one timeline and one map, and every fact on every card links to its source
   (Banglapedia, the British Museum, Spink's Nicholas Rhodes Collection, Numista, university publications).
2. **Honest evaluation.** Coin images are usually collected from auction catalogues, where the same coin, or the
   same photo, often appears more than once. A random split then puts copies in both the training and the test
   set, and the reported accuracy is inflated. The kit groups exact and near-duplicate photos (rotated copies too)
   before splitting, calibrates the confidence scores, and records the split so others can reproduce it.

## What is inside

| Part | Where | What it does |
|---|---|---|
| **Atlas** | `index.html`, `css/`, `js/`, `data/` | Static site for GitHub Pages: year slider, timeline, map, sourced cards for 10 traditions, dataset cards. No build step, no external requests. |
| **Training notebook** | `kit/bengal_coin_classifier.ipynb` | Kaggle or Colab notebook: downloads a collection straight from Mendeley Data (or uses an attached dataset), finds class folders at any depth, groups duplicates, makes a stratified group split, fine-tunes a `timm` network, reports macro-F1, top-5, group-level accuracy and a confusion matrix, calibrates with temperature scaling, exports ONNX. |
| **Classifier page** | `classify.html`, `js/classify.js`, `js/classifier-core.js` | One model per collection (Ancient Bengal and North-East India), chosen with a switch or a link such as `classify.html#ne-india`. Runs the model in the visitor's browser with ONNX Runtime Web, loading it from a free Hugging Face model repository. Shows the top-5 coin types and the tradition, region or period with calibrated probabilities. The image resize reproduces Pillow's bit for bit, so the page gives the notebook's probabilities. No server: nothing to pay for, nothing that sleeps, and the photo never leaves the device. |
| Optional Gradio app | `space/` | The same classifier as a Hugging Face Space, for anyone with a free Space slot or PRO. |

## The datasets

| `COLLECTION` | Dataset | Images | Classes | Article | Images (CC BY 4.0) |
|---|---|---|---|---|---|
| `ancient-bengal` | Ancient Bengal, 5th c. BCE–10th c. CE: Vanga Janapada (3 classes), Gauda (6), Harikela (6), Samatata (37) | 2,704 | 52 | [Data in Brief 68, 113117](https://doi.org/10.1016/j.dib.2026.113117) | [Mendeley Data](https://doi.org/10.17632/hpcxjy2z4v.1) |
| `bengal-sultanate` | Bengal Sultanate, c. 1203–1576 CE: one class per ruler in eight period folders, from the early Khalji governors to the Husain Shahis | 6,947 | 53 | data article under review | [Mendeley Data](https://doi.org/10.17632/csfzn53hyb.1) |
| `ne-india` | North-East India, 9th c.–1947: Assam (pre-Ahom, Ahom), Tripura, Koch Bihar, Jaintiapur | 2,147 | 51 | [Data in Brief 66, 112813](https://doi.org/10.1016/j.dib.2026.112813) | [Mendeley Data](https://doi.org/10.17632/275grzntd3.3) |

All three are 512 × 512 px TIFF images in class folders inside a `Data Files` folder. The notebook counts the classes it finds and prints them, so the class list always matches the files it was given.

## Train a classifier (Kaggle or Colab, 25–70 minutes per collection)

1. Open the notebook on Kaggle (**File → Import notebook** and choose `kit/bengal_coin_classifier.ipynb`, or use the link on the atlas), or in Google Colab.
2. In the **Settings** cell, set `COLLECTION` to `"ancient-bengal"`, `"bengal-sultanate"` or `"ne-india"`.
3. **Settings** → Accelerator **GPU**, Internet **on**. With Internet on and no dataset attached, the notebook downloads the
   images from Mendeley Data (the dataset's "Download All" zip, or else file by file through the public API), keeping the folder
   structure (no account needed). Mendeley may refuse downloads from cloud machines; then attach the dataset with **Add Input**
   (Kaggle can create it from the "Download All" link), or paste that link into `ZIP_URL`. With several datasets attached, the
   notebook picks the one whose folders match `COLLECTION` (for example `Samatata` or `Tripura`). If it finds no images, it stops
   and says what to do; it trains on synthetic coins only when `DEMO = True`.
4. **Run All**. Results go to `/kaggle/working/coin_model/`:

| File | Contents |
|---|---|
| `metrics.json` | Test accuracy, macro-F1, balanced accuracy, top-5, group-level accuracy, temperature, ECE and NLL before and after calibration |
| `splits.csv` | Every image with its class, duplicate group and split, so the split can be reproduced |
| `duplicate_groups.png` | Photos grouped as the same coin, groups spanning several classes first, to check by eye |
| `classification_report.csv` | Precision, recall and F1 for each class |
| `confusion_matrix.png`, `reliability.png`, `learning_curves.png`, `samples.png` | Figures |
| `hf_model_repo/` and `coin_model.zip` | Ready to publish: a front-page `README.md` and a folder named after the collection with `model.onnx` (calibrated), `labels.json` (classes, preprocessing, test results, examples), `README.md` (model card with the real test results) and `examples/` (a few test images) |

The only cell you normally edit is **Settings**: the collection, the network (default EfficientNet-B0, about 16 MB, fast in a browser; ConvNeXt-Tiny for the best accuracy), image size (default 448 px, because the photos show both faces side by side and the inscriptions need the detail), epochs, and `LABEL_DEPTH` to classify at the tradition, region or period level instead of the type level. The dataset name and citation for the model card come from the collection. With `DEMO = True` the notebook runs on synthetic coins, so every step can be tried first.

## Publish the model (free and permanent)

1. On Hugging Face, create a **model** repository (not a Space) named `bengal-coin-classifier`.
2. Upload the contents of `coin_model.zip`: the front-page `README.md` and the collection folder, for example `ne-india/`
   (drag the folder in so that its name is kept). Or set `UPLOAD_TO_HF = True` in the notebook and add a Kaggle or Colab secret `HF_TOKEN`.
3. The atlas's [classifier page](https://ariful21m.github.io/bengal-numismatic-atlas/classify.html) loads each model from
   `huggingface.co/Islamarif/bengal-coin-classifier/resolve/main/<collection>/` (set in `data/links.js`). A model repository is storage,
   not an app, so it needs no paid plan and never sleeps; the page itself is served by GitHub Pages.

```
bengal-coin-classifier/          (Hugging Face model repository)
├── README.md                    front page listing the collections
├── ancient-bengal/              model.onnx  labels.json  README.md  examples/
└── ne-india/                    model.onnx  labels.json  README.md  examples/
```

The page offers the collections listed in `data/links.js` (`collections`). The notebook can also train the Bengal Sultanate
set (`COLLECTION = "bengal-sultanate"`, with a `ZIP_URL`, since Kaggle does not accept some of its file names); its model is
not published yet.

![Classifier page running the Ancient Bengal model on a test coin it has never seen](docs/screenshots/classifier-demo-model.png)

## Results

EfficientNet-B0 at 448 px (16 MB, about 0.3 s per photo in a browser), on test photos that share no near-copy with the
training or validation photos:

| Collection | Classes | Test photos | Tradition, region or period: accuracy | Exact type or ruler: accuracy | Right type in the top 5 | Type macro-F1 |
|---|---|---|---|---|---|---|
| Ancient Bengal | 52 | 383 | 94.5% | 52.7% | 89.8% | 0.43 |
| North-East India | 54 | 303 | 98.0% | 61.4% | 85.1% | 0.44 |

- **Repeated photos.** Many photos in these datasets appear more than once, often recoloured or re-cropped: 77% of the
  Ancient Bengal photos and 26% of the North-East photos have at least one near-copy. The notebook keeps all copies of a
  photo in the same split; a random split would put copies in both training and test and overstate every number above.
  Some copies are filed under different classes; only one of their labels can be right, which limits the type-level score.
- **Calibration.** Temperature scaling, fitted on the validation photos, lowered the test calibration error for North-East
  India (ECE 0.161 → 0.119) but not for Ancient Bengal (0.107 → 0.117). Both values are in the model cards.
- North-East India has 54 classes here: the 51 of the article plus the three pre-Ahom folders (HA, TA, VA), one class per folder.

## What the classifier can and cannot do

Coins of one tradition, region or period look alike: the exact type or ruler often depends on a few letters of the
inscription, a symbol, a row of dots or the date. The classifiers are therefore read at two levels. The **tradition,
region or period** (for example Tripura, Koch Bihar, Jaintiapur or Assam) is identified reliably; for the **exact type
or ruler**, the page shows the top candidates to check against the coin. The model cards give the test results at
both levels.

Next steps that would raise accuracy at the type level, each a study of its own:
- use the datasets' annotation files (one record per coin): group photos of the same coin by its record, and train with
  the recorded attributes (metal, denomination, date) as extra targets;
- treat obverse and reverse as separate inputs, at full resolution;
- read the inscription (ruler name and date) with a text-recognition model for Bengali and Assamese scripts.

## Run the atlas locally

```bash
python -m http.server 8000      # then open http://localhost:8000
```

To add or correct a tradition, edit `data/traditions.js`: each entry has dates, a map marker, facts and at least two sources. The tests check that every entry has sources, sensible dates and a marker inside the map. The base map is generated once from Natural Earth by `tools/build_map.py`.

## Tests

```bash
node --test tests/*.test.js                                     # atlas data and helpers
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r kit/requirements.txt
pytest -q kit/tests                                             # runs the whole notebook in demo mode
```

The kit tests execute the notebook end to end on synthetic coins laid out like a Mendeley dataset, with planted duplicates (exact copies, rotated copies, a re-cropped copy and one copy filed under the wrong class), and check that:
- all planted copies are grouped, nothing else is, and no group crosses the train, validation and test sets
- different coins that share an outline on a white background are not grouped, while rotated, shifted, re-cropped and rescaled copies are (the check compares the coin's inside, not its outline)
- classes are found at any folder depth, `obverse`/`reverse` folders are merged, a class at the top level is its own group, and copyright or annotation folders are ignored
- the Mendeley downloader prefers the "Download All" zip, falls back to file-by-file downloads, keeps the folder structure, follows paged listings, never writes outside its folder, reuses a finished download and leaves out the annotation and copyright folders
- a run that asks for a collection but gets no images stops with instructions instead of training on synthetic coins
- with all three datasets attached under uninformative names, each collection finds its own dataset by its folder names, and an attached dataset that Kaggle kept as a zip is unpacked and used
- the cross-class copy is reported as a possible labelling error
- the ONNX model gives the same probabilities as PyTorch
- the classifier page's image resize (`js/classifier-core.js`) is identical to Pillow's, pixel for pixel
- the published folder holds a front page and, in the collection's folder, the model, a model card with the real test numbers and one example image per class
- the default network (EfficientNet-B0) and ConvNeXt-Tiny export to ONNX
- the optional Gradio app matches the notebook to 1e-4, explains itself without a model, and rejects a class list that does not match the model

## Repository layout

```
index.html  css/  js/  data/        the atlas (GitHub Pages serves the repository root)
classify.html                       the in-browser coin classifier
tools/build_map.py                  regenerates data/map.js from Natural Earth
kit/                                training notebook, its builder (build_notebook.py), the Mendeley downloader and tests
space/                              optional Gradio app for a Hugging Face Space
tests/                              atlas tests (Node)
docs/screenshots/                   images used in this README
```

## Citation

Please cite the dataset articles when you use the images, and this repository when you use the atlas or the kit (see `CITATION.cff`):

> Al Mamoon, I., Islam, A., et al. (2026). Ancient Bengal numismatic dataset of Vanga Janapada, Gauda, Samatata, and Harikela coinage. *Data in Brief*, 68, 113117. https://doi.org/10.1016/j.dib.2026.113117
>
> Al Mamoon, I., Kabir, S., Islam, A., et al. (2026). A novel dataset of North-Eastern Indian coins for machine learning-based classification. *Data in Brief*, 66, 112813. https://doi.org/10.1016/j.dib.2026.112813
>
> Al Mamoon, I., & Islam, A. (2026). *Bengal Sultanate Coin Dataset* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/csfzn53hyb.1

The atlas and classifier kit:

> Islam, A. (2026). *Bengal Numismatic Atlas: a sourced timeline and map of Bengal and North-East Indian coinage, with a leak-free coin-classifier kit* (Version 0.3.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25012370

The DOI always resolves to the latest version; each release also has its own DOI on Zenodo.

## License

Code: MIT. Atlas text and data: CC BY 4.0. Base map: Natural Earth (public domain). Dataset images keep their own licences.

Built by [Ariful Islam](https://ariful21m.github.io). Corrections with a source are welcome as GitHub issues.
