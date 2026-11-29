from pathlib import Path

from model_extensions.base import ModelAdapter


class RapidOcrAdapter(ModelAdapter):
    """Text detection + recognition (PP-OCRv4) through RapidOCR, on downloaded ONNX files."""

    def load(self, model_path: str, device: str) -> None:
        from rapidocr_onnxruntime import RapidOCR
        folder = Path(model_path).parent
        files = list(self.manifest.get("files", {}))
        self.engine = RapidOCR(
            det_model_path=str(folder / self.manifest["model_file"]),
            rec_model_path=str(folder / files[0]),
            cls_model_path=str(folder / files[1]),
            use_cls=False,          # info strips are never upside down
            print_verbose=False,
            # A strip is one wide line of text: no padding to a square, no enlarging.
            # About 1 s per image instead of 4-8 s, with the same readings.
            width_height_ratio=-1,
            det_limit_type="min",
            det_limit_side_len=64,
        )

    def read_text(self, image) -> list:
        """Text lines found in an image (numpy array), left to right."""
        result, _ = self.engine(image)
        if not result:
            return []
        result.sort(key=lambda r: min(p[0] for p in r[0]))
        return [text for _, text, _ in result]

    def predict_single(self, image_path: str, conf_thres: float) -> list:
        return []
