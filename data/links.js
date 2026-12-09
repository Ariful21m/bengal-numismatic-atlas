/*
 * Project links. Leave a value as "" to hide its button.
 * kaggle: one public Kaggle notebook per collection. Paste each notebook's URL between its quotes,
 * e.g. "https://www.kaggle.com/code/ariful21/ancient-bengal-coin-classifier". (A single URL in quotes also works.)
 */
window.ATLAS_LINKS = {
  github: "https://github.com/Ariful21m/bengal-numismatic-atlas",
  // Archived software record on Zenodo (DOI for all versions); used in "How to cite".
  zenodo: "https://doi.org/10.5281/zenodo.25012370",
  kaggle: {
    "ancient-bengal": "https://www.kaggle.com/code/ariful21/ancient-bengal-coin-classifier",
    "ne-india": "https://www.kaggle.com/code/ariful21/northeastern-coin-classifier",
  },
  author: "https://ariful21m.github.io",
  // The published classifiers: a free Hugging Face *model* repository with one folder per collection
  // (ancient-bengal/, ne-india/), each holding model.onnx, labels.json and examples/
  // as written by the notebook. Must end with "/".
  model: "https://huggingface.co/Islamarif/bengal-coin-classifier/resolve/main/",
  modelPage: "https://huggingface.co/Islamarif/bengal-coin-classifier",
  // Collections offered on the classifier page (any of "ancient-bengal", "bengal-sultanate", "ne-india").
  // The notebook can also train "bengal-sultanate"; add it here once its model is published.
  collections: ["ancient-bengal", "ne-india"],
};
