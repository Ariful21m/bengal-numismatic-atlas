"""Load an exported coin classifier (model.onnx + labels.json) and classify images. No Gradio here."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

FORMAT = "bengal-coin-classifier/1"


class ModelMissing(Exception):
    """model.onnx or labels.json is absent or unreadable; the message says which."""


@dataclass
class CoinPredictor:
    session: object
    meta: dict
    input_name: str

    @classmethod
    def load(cls, folder: str | Path) -> "CoinPredictor":
        folder = Path(folder)
        onnx_path, meta_path = folder / "model.onnx", folder / "labels.json"
        missing = [p.name for p in (onnx_path, meta_path) if not p.is_file()]
        if missing:
            raise ModelMissing(f"Missing file(s): {', '.join(missing)}")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ModelMissing(f"labels.json could not be read: {e}") from e
        for key in ("classes", "input"):
            if key not in meta:
                raise ModelMissing(f"labels.json has no '{key}' entry; was it written by the training notebook?")
        import onnxruntime as ort

        try:
            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        except Exception as e:  # noqa: BLE001 - surface any loader error to the page
            raise ModelMissing(f"model.onnx could not be loaded: {e}") from e
        n_out = session.get_outputs()[0].shape[-1]
        if isinstance(n_out, int) and n_out != len(meta["classes"]):
            raise ModelMissing(f"model.onnx has {n_out} outputs but labels.json lists {len(meta['classes'])} classes")
        return cls(session=session, meta=meta, input_name=session.get_inputs()[0].name)

    @property
    def classes(self) -> list[str]:
        return self.meta["classes"]

    @property
    def display_names(self) -> list[str]:
        return self.meta.get("display_names") or [c.split("/")[-1] for c in self.classes]

    @property
    def groups(self) -> list[str]:
        return self.meta.get("groups") or [c.split("/")[0] if "/" in c else "all" for c in self.classes]

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Repeat the notebook's evaluation transform: RGB, bicubic resize, scale to 0-1, normalise, NCHW."""
        cfg = self.meta["input"]
        size = int(cfg["size"])
        im = ImageOps.exif_transpose(image)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
        im = im.convert("RGB").resize((size, size), Image.BICUBIC)
        a = np.asarray(im, dtype=np.float32) / 255.0
        a = (a - np.array(cfg["mean"], np.float32)) / np.array(cfg["std"], np.float32)
        return a.transpose(2, 0, 1)[None].astype(np.float32)

    def predict(self, image: Image.Image) -> np.ndarray:
        """Calibrated class probabilities for one image."""
        probs = self.session.run(None, {self.input_name: self.preprocess(image)})[0][0]
        return probs.astype(np.float64)

    def explain(self, probs: np.ndarray, top: int = 5) -> dict:
        """Top classes, probability per group, and a plain-language confidence note."""
        order = np.argsort(-probs)
        names = self.display_names
        # Two classes can share a display name (same king in two folders): keep labels unique.
        labels = []
        for i in range(len(names)):
            n = names[i]
            if names.count(n) > 1:
                n = f"{n} ({self.classes[i].split('/')[0]})"
            labels.append(n)
        top_classes = {labels[i]: float(probs[i]) for i in order[:top]}
        by_group: dict[str, float] = {}
        for g, p in zip(self.groups, probs):
            g = g.replace("_", " ")
            by_group[g] = by_group.get(g, 0.0) + float(p)
        p1 = float(probs[order[0]])
        if p1 >= 0.8:
            note = f"Confident: {labels[order[0]]} ({p1:.0%})."
        elif p1 >= 0.5:
            note = f"Probably {labels[order[0]]} ({p1:.0%}); check the runners-up."
        else:
            note = ("Low confidence. The coin may be worn, photographed unlike the training images, "
                    "or of a type the model was not trained on.")
        return {"top": top_classes, "groups": by_group, "note": note, "best": self.classes[order[0]]}
