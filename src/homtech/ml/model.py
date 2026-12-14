"""Classical SVM pipelines and versioned local model files."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from homtech.ml.features import FEATURE_CONFIG, HOG_PRESETS, make_descriptor
from homtech.ml.rafdb import CLASSES, SIX_CLASSES


LINEAR_SCHEMA_VERSION = 2
RBF_SCHEMA_VERSION = 3
LINEAR_ALGORITHM = "hog_linear_svm"
RBF_ALGORITHM = "hog_pca_rbf_svm"
RBF_FEATURE_CONFIG = HOG_PRESETS["orient12"]
FOCUS_FEATURE_CONFIG = HOG_PRESETS["symmetric"]
FOCUS_OFFSETS = {"disgust": 0.15, "fear": 0.25}
FOCUS_VECTOR = tuple(FOCUS_OFFSETS.get(label, 0.0) for label in CLASSES)


def pairwise_scores(margins, offsets):
    """Convert SVC's pairwise margins to votes with a bounded tie-break."""
    size = len(offsets)
    left, right = np.triu_indices(size, 1)
    offsets = np.asarray(offsets)
    adjusted = margins + (offsets[left] - offsets[right])
    votes = np.zeros((len(margins), size))
    confidence = np.zeros_like(votes)
    for column, (i, j) in enumerate(zip(left, right)):
        margin = adjusted[:, column]
        votes[:, i] += margin >= 0
        votes[:, j] += margin < 0
        confidence[:, i] += margin
        confidence[:, j] -= margin
    return votes + confidence / (3 * (1 + np.abs(confidence)))


class FocusPipeline(Pipeline):
    """Keep training, evaluation and live ranking on the same decision rule."""

    def __init__(self, steps, *, offsets=FOCUS_VECTOR, memory=None, verbose=False):
        super().__init__(steps, memory=memory, verbose=verbose)
        self.offsets = offsets

    def decision_function(self, X):
        return pairwise_scores(super().decision_function(X), self.offsets)

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]

    def score(self, X, y, sample_weight=None):
        return accuracy_score(y, self.predict(X), sample_weight=sample_weight)


def build_model(*, c: float = 0.1, seed: int = 42, max_iter: int = 10000) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", LinearSVC(C=c, class_weight="balanced", dual="auto",
                          random_state=seed, max_iter=max_iter)),
    ])


def build_estimator(model: str, c: float, pca_components: int, seed: int, max_iter: int,
                    *, focus=False) -> Pipeline:
    if model == "linear":
        return build_model(c=c, seed=seed, max_iter=max_iter)
    steps = [
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=pca_components, svd_solver="randomized", random_state=seed)),
        ("svm", SVC(C=c, kernel="rbf", gamma="scale", class_weight="balanced", cache_size=1000,
                    decision_function_shape="ovo" if focus else "ovr")),
    ]
    if focus:
        return FocusPipeline(steps)
    return Pipeline(steps)


def save_model(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".joblib.tmp")
    joblib.dump(payload, temporary)
    temporary.replace(path)


def predict_with_margin(estimator: Pipeline, features):
    # Use the same tie-break as the live desktop ranking, including tied SVM votes.
    scores = estimator.decision_function(features)
    columns = scores.argmax(axis=1)
    predictions = estimator.classes_[columns]
    rows = np.arange(len(predictions))
    chosen_scores = scores[rows, columns].copy()
    scores[rows, columns] = -np.inf
    return predictions, chosen_scores - scores.max(axis=1)


def load_model(path: Path) -> dict:
    # joblib/pickle files must only be loaded from a trusted, locally created run.
    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise ValueError("Model biçimi uyumsuz.")
    focus = payload.get("configuration", {}).get("profile") == "yunet-focus"
    if payload.get("algorithm") == RBF_ALGORITHM:
        classes = CLASSES if focus or payload.get("classes") == list(CLASSES) else SIX_CLASSES
        schema_version = RBF_SCHEMA_VERSION
        feature_config = FOCUS_FEATURE_CONFIG if focus else RBF_FEATURE_CONFIG
        step_types = (("scaler", StandardScaler), ("pca", PCA), ("svm", SVC))
    else:
        schema_version, classes, feature_config = LINEAR_SCHEMA_VERSION, CLASSES, FEATURE_CONFIG
        step_types = (("scaler", StandardScaler), ("svm", LinearSVC))
    if (payload.get("algorithm") not in (LINEAR_ALGORITHM, RBF_ALGORITHM)
            or payload.get("schema_version") != schema_version
            or payload.get("classes") != list(classes)
            or payload.get("feature_config") != feature_config):
        raise ValueError("Model sürümü, algoritması, sınıfları veya HOG ayarları uyumsuz.")
    estimator = payload.get("estimator")
    if (not isinstance(estimator, Pipeline)
            or isinstance(estimator, FocusPipeline) != focus
            or (focus and (estimator.offsets != FOCUS_VECTOR or payload["algorithm"] != RBF_ALGORITHM
                           or payload["configuration"].get("pairwise_offsets") != FOCUS_OFFSETS))
            or tuple(estimator.named_steps) != tuple(name for name, _ in step_types)
            or any(not isinstance(estimator[name], kind) for name, kind in step_types)
            or (isinstance(estimator["svm"], SVC) and estimator["svm"].kernel != "rbf")
            or (isinstance(estimator["svm"], SVC)
                and estimator["svm"].decision_function_shape != ("ovo" if focus else "ovr"))
            or getattr(estimator, "n_features_in_", None) != make_descriptor(feature_config).getDescriptorSize()
            or list(getattr(estimator, "classes_", ())) != [CLASSES.index(label) for label in classes]):
        raise ValueError("Model eğitim sözleşmesi uyumsuz.")
    return payload
