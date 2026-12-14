"""Web inference. No Qt, no client-supplied model files, no saved uploads."""
import hashlib
import json
from pathlib import Path
from threading import Lock

import cv2

from homtech.ml.predict import ExpressionAnalyzer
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

    def predict(self, image, camera=False, region=None):
        # YuNet's input buffer belongs to the shared OpenCV detector.
        with self.lock:
            if region is not None:
                return self.model.predict_region(image, region)
            if camera:
                return self.model.predict(image)
            return self.model.predict_photo(image)
