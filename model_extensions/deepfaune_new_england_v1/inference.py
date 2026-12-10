"""DeepFaune New England (DFNE): trail-camera classifier for north-eastern North America.

Model: dfne_weights_v1_0.pth by USGS (Clarfeld, Gieder, Fuller, Tracey, Donovan, 2025), a
DeepFaune ViT-L/14 (DINOv2) retrained on 24 New England taxa. CC0 1.0.
https://www.usgs.gov/software/deepfaune-new-england

Loading and preprocessing follow the PytorchWildlife DFNE loader: timm
vit_large_patch14_dinov2.lvd142m with 24 outputs, the checkpoint's "model_state_dict",
a tight crop of the detected box resized to 182 x 182 and ImageNet normalisation.
"""

from pathlib import Path

import torch
from PIL import Image, ImageFile
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

BACKBONE = "vit_large_patch14_dinov2.lvd142m"
INPUT_SIZE = 182

# The model's output order; never reorder.
CLASS_NAMES = [
    "American Marten", "Bird sp.", "Black Bear", "Bobcat", "Coyote", "Domestic Cat",
    "Domestic Cow", "Domestic Dog", "Fisher", "Gray Fox", "Gray Squirrel", "Human", "Moose",
    "Mouse sp.", "Opossum", "Raccoon", "Red Fox", "Red Squirrel", "Skunk", "Snowshoe Hare",
    "White-tailed Deer", "Wild Boar", "Wild Turkey", "no-species",
]


class ModelInference:
    """Classifies one MegaDetector crop at a time (interface used by inference_bridge.py)."""

    def __init__(self, model_dir, model_path):
        self.model_dir = Path(model_dir)
        self.model_path = Path(model_path)
        self.model = None
        self.device = None
        self.preprocess = transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def load_model(self):
        import timm
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = timm.create_model(BACKBONE, pretrained=False, num_classes=len(CLASS_NAMES),
                                       dynamic_img_size=True)
        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def get_crop(self, image, bbox):
        """bbox = (x, y, width, height) as fractions of the image; the tight box, as in DFNE."""
        width, height = image.size
        x, y, w, h = bbox
        return image.crop((int(x * width), int(y * height),
                           int((x + w) * width), int((y + h) * height)))

    def get_classification(self, crop):
        """[[class name, probability], ...] for every class."""
        tensor = self.preprocess(crop.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1)[0].cpu().tolist()
        return [[CLASS_NAMES[i], float(p)] for i, p in enumerate(probs)]

    def get_class_names(self):
        return {str(i + 1): name for i, name in enumerate(CLASS_NAMES)}
