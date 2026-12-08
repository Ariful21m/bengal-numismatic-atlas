# Bengal Numismatic Atlas

[![tests](https://github.com/Ariful21m/bengal-numismatic-atlas/actions/workflows/tests.yml/badge.svg)](https://github.com/Ariful21m/bengal-numismatic-atlas/actions/workflows/tests.yml)
[![Atlas](https://img.shields.io/badge/atlas-live-b8862f)](https://ariful21m.github.io/bengal-numismatic-atlas/)
[![Classifier](https://img.shields.io/badge/classifier-in%20your%20browser-0072B2)](https://ariful21m.github.io/bengal-numismatic-atlas/classify.html)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)

**An interactive, sourced timeline and map of the coinage of Bengal and North-East India (c. 600 BCE–1947 CE),
linked to two open coin-image datasets, plus a leak-free kit for training and calibrating a coin classifier that runs in any browser.**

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
| **Training notebook** | `kit/bengal_coin_classifier.ipynb` | Kaggle notebook: finds class folders at any depth, groups duplicates, makes a stratified group split, fine-tunes a `timm` network, reports macro-F1, top-5, group-level accuracy and a confusion matrix, calibrates with temperature scaling, exports ONNX. |
| **Classifier page** | `classify.html`, `js/classify.js`, `js/classifier-core.js` | Runs the trained model in the visitor's browser with ONNX Runtime Web, loading it from a free Hugging Face model repository. Shows the top-5 coin types and the tradition with calibrated probabilities. The image resize reproduces Pillow's bit for bit, so the page gives the notebook's probabilities. No server: nothing to pay for, nothing that sleeps, and the photo never leaves the device. |
| Optional Gradio app | `space/` | The same classifier as a Hugging Face Space, for anyone with a free Space slot or PRO. |

## The datasets

| Dataset | Images | Classes | Article | Images |
|---|---|---|---|---|
| Ancient Bengal: Vanga Janapada (3 classes), Gauda (6), Harikela (6), Samatata (37) | 2,704 | 52 | [Data in Brief 68, 113117](https://doi.org/10.1016/j.dib.2026.113117) | [Mendeley Data](https://doi.org/10.17632/hpcxjy2z4v.1) |
| North-East India: Assam (pre-Ahom, Ahom), Tripura, Koch Bihar, Jaintiapur | 2,147 | 51 | [Data in Brief 66, 112813](https://doi.org/10.1016/j.dib.2026.112813) | [Mendeley Data](https://doi.org/10.17632/275grzntd3.3) |
| Bengal Sultanate | | | manuscript under review | |

Both are 512 × 512 px TIFF images organised in class folders. The notebook counts the classes it finds and prints them, so the class list always matches the files you attached.

## Train a classifier (Kaggle, about 20 minutes)

1. Open the notebook on Kaggle (**File → Import notebook** and choose `kit/bengal_coin_classifier.ipynb`, or use the link on the atlas).
2. **Add Input** → attach one of the datasets.
3. **Settings** → Accelerator **GPU**, Internet **on** (to download pretrained weights).
4. **Run All**. Results go to `/kaggle/working/coin_model/`:

| File | Contents |
|---|---|
| `metrics.json` | Test accuracy, macro-F1, balanced accuracy, top-5, group-level accuracy, temperature, ECE and NLL before and after calibration |
| `splits.csv` | Every image with its class, duplicate group and split, so the split can be reproduced |
| `classification_report.csv` | Precision, recall and F1 for each class |
| `confusion_matrix.png`, `reliability.png`, `learning_curves.png`, `samples.png` | Figures |
| `hf_model_repo/` and `coin_model.zip` | Ready to publish: `model.onnx` (calibrated), `labels.json` (classes, preprocessing, test results, examples), `README.md` (model card with the real test results) and `examples/` (a few test images) |

The only cell you normally edit is **Settings**: network (default EfficientNet-B0, about 16 MB, fast in a browser; ConvNeXt-Tiny for the best accuracy), image size, epochs, the dataset name and citation for the model card, and `LABEL_DEPTH` to classify at the tradition or region level instead of the type level. With no dataset attached the notebook runs in **demo mode** on synthetic coins, so every step can be tried first.

## Publish the model (free and permanent)

1. On Hugging Face, create a **model** repository (not a Space) named `bengal-coin-classifier`.
2. Upload the contents of `coin_model.zip`: `model.onnx`, `labels.json`, `README.md` and the `examples` folder.
3. The atlas's [classifier page](https://ariful21m.github.io/bengal-numismatic-atlas/classify.html) loads the model from
   `huggingface.co/Islamarif/bengal-coin-classifier/resolve/main/` (set in `data/links.js`). A model repository is storage,
   not an app, so it needs no paid plan and never sleeps; the page itself is served by GitHub Pages.

Until the model is published, the classifier page says so and explains how to publish it.

![Classifier page running a demo-mode model trained on synthetic coins](docs/screenshots/classifier-demo-model.png)

*The screenshot shows a demo-mode model trained on synthetic coins, which is why its confidence is low.*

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

The kit tests execute the notebook end to end on synthetic coins with planted duplicates (exact copies, rotated copies and one copy filed under the wrong class), and check that:
- all planted copies are grouped, and no group crosses the train, validation and test sets
- classes are found at any folder depth and `obverse`/`reverse` folders are merged
- the cross-class copy is reported as a possible labelling error
- the ONNX model gives the same probabilities as PyTorch
- the classifier page's image resize (`js/classifier-core.js`) is identical to Pillow's, pixel for pixel
- the published folder holds the model, a model card with the real test numbers and one example image per class
- the default network (EfficientNet-B0) and ConvNeXt-Tiny export to ONNX
- the optional Gradio app matches the notebook to 1e-4, explains itself without a model, and rejects a class list that does not match the model

## Repository layout

```
index.html  css/  js/  data/        the atlas (GitHub Pages serves the repository root)
classify.html                       the in-browser coin classifier
tools/build_map.py                  regenerates data/map.js from Natural Earth
kit/                                training notebook, its builder (build_notebook.py) and tests
space/                              optional Gradio app for a Hugging Face Space
tests/                              atlas tests (Node)
docs/screenshots/                   images used in this README
```

## Citation

Please cite the dataset articles when you use the images, and this repository when you use the atlas or the kit (see `CITATION.cff`):

> Al Mamoon, I., Islam, A., et al. (2026). Ancient Bengal numismatic dataset of Vanga Janapada, Gauda, Samatata, and Harikela coinage. *Data in Brief*, 68, 113117. https://doi.org/10.1016/j.dib.2026.113117
>
> Al Mamoon, I., Kabir, S., Islam, A., et al. (2026). A novel dataset of North-Eastern Indian coins for machine learning-based classification. *Data in Brief*, 66, 112813. https://doi.org/10.1016/j.dib.2026.112813

## License

Code: MIT. Atlas text and data: CC BY 4.0. Base map: Natural Earth (public domain). Dataset images keep their own licences.

Built by [Ariful Islam](https://ariful21m.github.io). Corrections with a source are welcome as GitHub issues.
