from model_extensions.base import ModelAdapter

class AI4GSerengetiAdapter(ModelAdapter):

    def load(self, model_path: str, device: str) -> None:
        import PytorchWildlife.models as pw_models
        self._device = device
        self._clf = pw_models.classification.AI4GSnapshotSerengeti(
            weights=model_path, device=device
        )

    def predict_single(self, image_path: str, conf_thres: float) -> list:
        from PIL import Image
        from PytorchWildlife.data.transforms import Classification_Inference_Transform
        img = Image.open(image_path).convert("RGB")
        tensor = Classification_Inference_Transform(target_size=224)(img)
        results = self._clf.single_image_classification(tensor)
        detections = []
        for pred in (results if isinstance(results, list) else [results]):
            label = pred.get("prediction", "Unknown")
            conf  = float(pred.get("confidence", 0.0))
            if conf >= conf_thres:
                detections.append({"species": label, "confidence": conf, "bbox": None})
        return detections
