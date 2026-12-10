"""WildObs National: Australian camera-trap classifier (46 species and groups).

Model: wildobs_national.pt by Renuka Sharma, Wildlife Observatory of Australia (WildObs),
a fine-tuned SpeciesNet. CC-BY-4.0. https://huggingface.co/WildObs/WildObs_National

Preprocessing follows the authors' notebook, evaluate_National_hf.ipynb: the detected box is
cropped and squared to 600 x 600, resized to 480 x 480, turned into 0-1 values without
normalisation, and given to the model channels last (B, H, W, C).
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

CROP_SIZE = 600      # the notebook's SNIP_SIZE
INPUT_SIZE = 480

# The model's output order (labels_national_model.txt); never reorder.
# "Rattus" is the authors' class for rats not identified to species.
CLASS_NAMES = [
    "Alectura_lathami", "Antechinus_agilis", "Bos_taurus", "Burhinus_grallarius",
    "Canis_familiaris", "Chalcophaps_longirostris", "Colluricincla_harmonica",
    "Corcorax_melanorhamphos", "Dacelo_novaeguineae", "Dama_dama", "Eopsaltria_australis",
    "Felis_catus", "Geopelia_humeralis", "Gymnorhina_tibicen", "Homo_sapiens",
    "Isoodon_macrourus", "Lepus_europaeus", "Macropus_giganteus", "Menura_novaehollandiae",
    "Mus_musculus", "Oryctolagus_cuniculus", "Perameles_nasuta", "Pitta_versicolor",
    "Rattus", "Rattus_fuscipes", "Rattus_rattus", "Strepera_graculina", "Sus_scrofa",
    "Tachyglossus_aculeatus", "Thylogale_stigmatica", "Trichosurus_caninus",
    "Trichosurus_cunninghami", "Trichosurus_vulpecula", "Varanus_varius", "Vombatus_ursinus",
    "Vulpes_vulpes", "Wallabia_bicolor", "Canis_dingo", "Capra_hircus", "Casuarius_casuarius",
    "Heteromyias_cinereifrons", "Hypsiprymnodon_moschatus", "Megapodius_reinwardt",
    "Notamacropus_rufogriseus", "Orthonyx_spaldingii", "Uromys_caudimaculatus",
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
            transforms.ToTensor(),          # 0-1 values, no Normalize: as trained
        ])

    def load_model(self):
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        # The file is a whole pickled model, not a state_dict
        self.model = torch.load(self.model_path, map_location=self.device, weights_only=False)
        self.model.eval()
        self.model.to(self.device)

    def get_crop(self, image, bbox):
        """bbox = (x, y, width, height) as fractions of the image; square crop of 600 px."""
        width, height = image.size
        x, y, w, h = bbox
        crop = image.crop((int(x * width), int(y * height),
                           int((x + w) * width), int((y + h) * height)))
        return crop.resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR)

    def get_classification(self, crop):
        """[[class name, probability], ...] for every class."""
        tensor = self.preprocess(crop.convert("RGB")).unsqueeze(0).permute(0, 2, 3, 1)
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor.to(self.device)), dim=1)[0].cpu().numpy()
        return [[CLASS_NAMES[i], float(p)] for i, p in enumerate(np.asarray(probs))]

    def get_class_names(self):
        return {str(i + 1): name for i, name in enumerate(CLASS_NAMES)}
