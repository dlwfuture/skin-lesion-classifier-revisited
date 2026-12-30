import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("SKIN_DATA", ROOT / "data"))
RUNS = Path(os.environ.get("SKIN_RUNS", ROOT / "runs"))
CLASSES = ("benign", "malignant")
IMAGE_SIZE = 224

# keeps pretrained weights inside the project folder
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
