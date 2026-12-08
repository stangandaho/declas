"""African tropical forests (DeepForestVision v1).

MegaDetector v5 finds the animals; the model's own inference.py classifies
each one, through inference_bridge.py.
"""

import importlib.util
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
bridge_file = next(p for p in (here / "inference_bridge.py", here.parent / "inference_bridge.py") if p.exists())
spec = importlib.util.spec_from_file_location("inference_bridge", bridge_file)
bridge = importlib.util.module_from_spec(spec)
sys.modules["inference_bridge"] = bridge
spec.loader.exec_module(bridge)


class AfricanTropicalForestsDeepforestvisionV1Adapter(bridge.InferenceScriptAdapter):
    """African tropical forests (DeepForestVision v1)."""
