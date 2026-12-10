"""Run species classifiers that ship their own inference script.

Each of these models comes with an ``inference.py`` that defines a
``ModelInference`` class (load_model, get_crop, get_classification,
get_class_names). This bridge finds animals with MegaDetector v5, hands each
animal box to that class (full RGB image plus a normalised x, y, width,
height box) and returns Declas detections.

The file is downloaded next to each of these extensions' adapter.py, so the
models also work in Declas versions that do not bundle it.
"""

import importlib.util
import sys
from pathlib import Path

from model_extensions.base import ModelAdapter

MD_CLASSES = {0: "animal", 1: "person", 2: "vehicle"}


def load_inference_class(model_dir: Path, model_path: Path):
    """Import the model's inference.py and return its ModelInference instance."""
    script = model_dir / "inference.py"
    if not script.exists():
        raise FileNotFoundError(f"inference.py is missing from {model_dir}. Reinstall the model.")
    module_name = f"model_inference_{model_dir.name}"
    spec = importlib.util.spec_from_file_location(module_name, script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.ModelInference(model_dir, model_path)


def fix_ultralytics_transforms(inference) -> None:
    """Rebuild a YOLO classifier's pickled preprocessing for the bundled ultralytics.

    These checkpoints carry transforms pickled by an older ultralytics, which
    fail on the version Declas ships. The standard classify transform on the
    square crop gives the same preprocessing.
    """
    model = getattr(inference, "model", None)
    if type(model).__name__ != "YOLO" or getattr(model, "task", "") != "classify":
        return
    from ultralytics.data.augment import classify_transforms
    imgsz = model.overrides.get("imgsz", 224)
    if isinstance(imgsz, (list, tuple)):
        imgsz = imgsz[0]
    model.model.transforms = classify_transforms(int(imgsz))


def fix_pytorchwildlife_classifier(inference) -> None:
    """Make scripts written for a newer PytorchWildlife run on the bundled one.

    Newer PytorchWildlife classifiers take a plain RGB array and do the
    preprocessing themselves (resize 224, to tensor, ImageNet normalise);
    the bundled version expects that tensor already. Do the same
    preprocessing here and return every class probability.
    """
    import inspect
    model = getattr(inference, "model", None)
    if not type(model).__module__.startswith("PytorchWildlife"):
        return
    if "unsqueeze" not in inspect.getsource(type(model).single_image_classification):
        return
    import torch
    from PytorchWildlife.data.transforms import Classification_Inference_Transform
    transform = Classification_Inference_Transform(target_size=224)
    names = model.CLASS_NAMES

    def get_classification(crop):
        with torch.no_grad():
            logits = model.forward(transform(crop.convert("RGB")).unsqueeze(0).to(model.device))
            probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
        return [[names[i], p] for i, p in enumerate(probs)]

    inference.get_classification = get_classification


def load_megadetector(device: str):
    """Reuse installed MegaDetector v5 weights, otherwise let PytorchWildlife download them."""
    import torch
    from PytorchWildlife.models import detection as pw_detection
    from PytorchWildlife.data import transforms as pw_trans

    transform = pw_trans.MegaDetector_v5_Transform(
        target_size=pw_detection.MegaDetectorV5.IMAGE_SIZE,
        stride=pw_detection.MegaDetectorV5.STRIDE,
    )
    ext_root = Path(__file__).resolve().parent.parent
    if not (ext_root / "base.py").exists():
        ext_root = Path(__file__).resolve().parent
    hub_cache = Path(torch.hub.get_dir()) / "checkpoints"
    for local in (ext_root / "megadetector_5a" / "md_v5a.0.0.pt",
                  ext_root / "megadetector_5b" / "md_v5b.0.0.pt",
                  hub_cache / "md_v5a.0.0.pt",
                  hub_cache / "MegaDetector_v5b.0.0.pt"):
        if local.exists():
            try:
                return pw_detection.MegaDetectorV5(weights=str(local), device=device, pretrained=False), transform
            except Exception:
                continue
    try:
        return pw_detection.MegaDetectorV5(device=device, pretrained=True, version="a"), transform
    except Exception:
        return pw_detection.MegaDetectorV5(device=device, pretrained=True, version="b"), transform


class InferenceScriptAdapter(ModelAdapter):
    """MegaDetector v5 followed by the model's own classifier on every animal box."""

    def load(self, model_path: str, device: str) -> None:
        model_path = Path(model_path)
        self.device = device
        try:
            self.inference = load_inference_class(model_path.parent, model_path)
            self.inference.load_model()
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"This model needs the '{exc.name}' package, which this version of "
                "Declas does not include. Please update Declas to the latest version."
            ) from exc
        fix_ultralytics_transforms(self.inference)
        fix_pytorchwildlife_classifier(self.inference)
        self.detector, self.md_transform = load_megadetector(device)

    def classify_box(self, img, bbox_xyxy: list) -> tuple:
        """Classify one pixel box of a PIL image; return (species, probability)."""
        w, h = img.size
        x1, y1, x2, y2 = bbox_xyxy
        norm_box = (x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h)
        crop = self.inference.get_crop(img, norm_box)
        scores = self.inference.get_classification(crop)
        species, prob = max(scores, key=lambda pair: pair[1])
        return str(species), float(prob)

    def predict_single(self, image_path: str, conf_thres: float) -> list:
        import numpy as np
        import torch
        from PIL import Image, ImageFile

        ImageFile.LOAD_TRUNCATED_IMAGES = True
        img = Image.open(image_path).convert("RGB")
        arr = np.array(img)
        with torch.no_grad():
            result = self.detector.single_image_detection(
                self.md_transform(arr), img_size=arr.shape, img_path=image_path,
                conf_thres=conf_thres,
            )
        dets = result["detections"]
        w, h = img.size

        detections = []
        for xyxy, det_conf, cls_id in zip(dets.xyxy, dets.confidence, dets.class_id):
            x1, y1, x2, y2 = [float(v) for v in xyxy]
            x1, y1 = max(0.0, min(x1, w - 1.0)), max(0.0, min(y1, h - 1.0))
            x2, y2 = max(1.0, min(x2, float(w))), max(1.0, min(y2, float(h)))
            bbox = [x1, y1, x2, y2]

            if int(cls_id) != 0:
                detections.append({"species": MD_CLASSES.get(int(cls_id), str(cls_id)),
                                   "confidence": float(det_conf), "bbox": bbox})
                continue

            species, prob = self.classify_box(img, bbox)
            detections.append({
                "species": species,
                "confidence": prob,
                "detection_confidence": float(det_conf),
                "bbox": bbox,
            })
        return detections
