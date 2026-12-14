"""Web inference. No Qt, no client-supplied model files, no saved uploads."""
import hashlib
import json
from io import BytesIO
from pathlib import Path
from threading import Lock

import cv2
from PIL import Image

from homtech.ml.predict import ExpressionAnalyzer, ImageInputError, prepare_photo
from homtech.settings import FOCUS_MODEL_DIR, ALIGNED_MODEL_DIR

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent


def paths():
    bundle = WEB / "models"
    if not bundle.exists():
        return FOCUS_MODEL_DIR / "best.joblib", ALIGNED_MODEL_DIR / "best.joblib"
    hashes = json.loads((bundle / "hashes.json").read_text(encoding="utf8"))
    files = bundle / "camera.joblib", bundle / "portrait.joblib"
    for path in files:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != hashes[path.name]:
                raise ValueError("Model dosyası doğrulanamadı.")
    return files


class Analyzer:
    def __init__(self):
        self.lock = Lock()
        cv2.setNumThreads(1)
        self.model = ExpressionAnalyzer(*paths())

    def predict(self, image, camera=False):
        # YuNet's input buffer belongs to the shared OpenCV detector.
        with self.lock:
            if camera:
                return self.model.predict(image)
            return self.model.predict_photo(image)


def photo(raw):
    if len(raw) > 10 * 1024 * 1024:
        raise ImageInputError("En fazla 10 MB boyutunda bir fotoğraf seçin.")
    try:
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as image:
            return prepare_photo(image)
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ImageInputError("Bu dosya okunamadı. JPG, PNG veya WebP fotoğrafı seçin.") from exc
