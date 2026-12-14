"""Shared paths and class order for HOMTECH EmotionAI."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DOWNLOADS_DIR = DATA_DIR / "downloads"
RAW_DATA_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CAPTURE_MODEL_DIR = ARTIFACTS_DIR / "runs" / "camera-rbf-001"
YUNET_MODEL_DIR = ARTIFACTS_DIR / "runs" / "camera-yunet-001"
FOCUS_MODEL_DIR = ARTIFACTS_DIR / "runs" / "camera-yunet-focus-001"
ALIGNED_MODEL_DIR = ARTIFACTS_DIR / "runs" / "seven-class-rbf-001"


def desktop_model_dir() -> Path:
    for directory in (FOCUS_MODEL_DIR, YUNET_MODEL_DIR):
        if (directory / "best.joblib").is_file():
            return directory
    return CAPTURE_MODEL_DIR

# Model checkpoints and reports must use this exact order.
EMOTION_LABELS = [
    "angry", "disgust", "fear", "happy", "sad", "surprise", "neutral",
]
