"""TrapperAI v02.2024 (Open Science Conservation Fund): one YOLOv8-m model that finds and
names 18 European mammals. Run at 1024 px, the resolution its authors recommend.
"""

from model_extensions.base import ModelAdapter


class TrapperaiV022024Adapter(ModelAdapter):

    def load(self, model_path: str, device: str) -> None:
        from ultralytics import YOLO
        self.model = YOLO(model_path, task="detect")
        self.device = device

    def predict_single(self, image_path: str, conf_thres: float) -> list:
        # The path, not an array: Ultralytics reads numpy arrays as BGR
        results = self.model.predict(source=str(image_path), conf=conf_thres, iou=0.5,
                                     agnostic_nms=True, imgsz=1024, device=self.device,
                                     verbose=False)
        names = self.model.names
        detections = []
        for result in results:
            for box in result.boxes or []:
                detections.append({
                    "species": names[int(box.cls[0])],
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxy[0].tolist(),
                })
        return detections
