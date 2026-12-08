---
title: Bengal Coin Classifier
emoji: 🪙
colorFrom: yellow
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Identify historical coins of Bengal and North-East India
tags:
  - numismatics
  - cultural-heritage
  - image-classification
  - onnx
  - calibration
---

# Bengal Coin Classifier

Identify historical coins of Bengal and North-East India from a photo, with calibrated probabilities
and the tradition or region each prediction belongs to.

The model is trained with the leak-free notebook in the
[Bengal Numismatic Atlas](https://github.com/Ariful21m/bengal-numismatic-atlas) repository on the open
datasets published in *Data in Brief*:

- Ancient Bengal coins (Vanga Janapada, Gauda, Samatata, Harikela): [doi:10.1016/j.dib.2026.113117](https://doi.org/10.1016/j.dib.2026.113117), images [doi:10.17632/hpcxjy2z4v.1](https://doi.org/10.17632/hpcxjy2z4v.1)
- North-Eastern Indian coins (Assam, Tripura, Koch Bihar, Jaintiapur): [doi:10.1016/j.dib.2026.112813](https://doi.org/10.1016/j.dib.2026.112813), images [doi:10.17632/275grzntd3.3](https://doi.org/10.17632/275grzntd3.3)

## Files

| File | What it is |
|---|---|
| `app.py` | The web page |
| `coin_predictor.py` | Loads the model and repeats the notebook's preprocessing exactly |
| `model.onnx` | The trained network, exported by the notebook (add it yourself) |
| `labels.json` | Classes, preprocessing and test results, written by the notebook (add it yourself) |
| `examples/` | Optional: a few coin photos to show as clickable examples |

Until `model.onnx` and `labels.json` are uploaded, the page shows how to make them.

## Limits

Trained on catalogue photographs. The model always answers with one of its trained classes, so a coin
type it has never seen still gets a label, usually with low confidence. It identifies types, not
authenticity or value.
