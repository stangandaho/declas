"""DeepFaune ONNX crop classifier (Trap Tracker releases: DeepFaune-SSA, DeepFaune-UK).

The ONNX file carries its own preprocessing in its metadata: input_size, crop_padding,
mean, std and classes. As in the authors' Trap Tracker code, each detected box is padded by
crop_padding x its longer side, expanded to a square about its centre and clipped to the
image, resized with bilinear resampling, normalised and fed channels first (N, C, H, W).
Class names come from the metadata, or else from the .txt file released with the weights.
"""

import ast
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_meta(value):
    """A metadata value written as JSON or as a Python literal, or None."""
    if value in (None, ""):
        return None
    for parse in (json.loads, ast.literal_eval):
        try:
            return parse(value)
        except Exception:
            continue
    return None


class ModelInference:
    """Classifies one MegaDetector crop at a time (interface used by inference_bridge.py)."""

    def __init__(self, model_dir, model_path):
        self.model_dir = Path(model_dir)
        self.model_path = Path(model_path)
        self.session = None

    def load_model(self):
        import onnxruntime as ort
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        meta = dict(self.session.get_modelmeta().custom_metadata_map or {})
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        size = inp.shape[2] if len(inp.shape) == 4 and isinstance(inp.shape[2], int) else 0
        self.input_size = size or int(meta.get("input_size") or 224)
        self.crop_padding = min(max(float(meta.get("crop_padding") or 0), 0.0), 1.0)
        self.mean = np.asarray(parse_meta(meta.get("mean")) or [0.485, 0.456, 0.406],
                               dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(parse_meta(meta.get("std")) or [0.229, 0.224, 0.225],
                              dtype=np.float32).reshape(1, 1, 3)

        classes = parse_meta(meta.get("classes"))
        if not (isinstance(classes, list) and classes):
            labels = self.model_path.with_suffix(".txt")
            classes = [line.strip() for line in labels.read_text(encoding="utf-8").splitlines()
                       if line.strip()] if labels.exists() else []
        self.class_names = [str(c) for c in classes]
        outputs = self.session.get_outputs()[0].shape[-1]
        if isinstance(outputs, int) and len(self.class_names) != outputs:
            raise RuntimeError(f"{self.model_path.name} has {outputs} outputs but "
                               f"{len(self.class_names)} class names were found.")

    def get_crop(self, image, bbox):
        """bbox = (x, y, width, height) as fractions; padded square crop clipped to the image."""
        width, height = image.size
        x1, y1 = bbox[0] * width, bbox[1] * height
        x2, y2 = x1 + bbox[2] * width, y1 + bbox[3] * height
        side = max(x2 - x1, y2 - y1)
        half = side / 2 + self.crop_padding * side
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        box = (max(0, int(np.floor(cx - half))), max(0, int(np.floor(cy - half))),
               min(width, int(np.ceil(cx + half))), min(height, int(np.ceil(cy + half))))
        return image.crop(box)

    def get_classification(self, crop):
        """[[class name, probability], ...] for every class."""
        size = self.input_size
        rgb = np.asarray(crop.convert("RGB").resize((size, size), Image.BILINEAR),
                         dtype=np.float32) / 255.0
        tensor = np.transpose((rgb - self.mean) / self.std, (2, 0, 1))[None].astype(np.float32)
        logits = np.asarray(self.session.run(None, {self.input_name: tensor})[0][0], dtype=np.float64)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        return [[name, float(p)] for name, p in zip(self.class_names, probs)]

    def get_class_names(self):
        return {str(i + 1): name for i, name in enumerate(self.class_names)}
