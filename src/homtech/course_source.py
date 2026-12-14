"""Presentation topics and read-only project source excerpts, independent of Qt."""

import ast
from pathlib import Path

HERE = Path(__file__).parent
TOPICS = ("Proje", "Veri seti", "Yüz ve HOG", "Eğitim kodu", "Model seçimi",
          "SVM ayarları", "Test sonuçları", "Sınıf farkları", "Hata analizi", "Canlı demo")

# Only named functions from the installed project are displayed. No code is executed.
SOURCES = {
    1: (("rafdb", "split_samples"), ("rafdb", "read_samples")),
    2: (("features", "extract_image_features"), ("predict", "YuNetDetector"),
        ("capture_data", "fit_alignment_template")),
    3: (("model", "build_estimator"), ("train", "train"), ("model", "FocusPipeline")),
    4: (("experiment", "run"), ("model", "build_model")),
    5: (("model", "pairwise_scores"), ("train", "train")),
    6: (("evaluate", "evaluate"), ("train", "suggestion_policy")),
    7: (("metrics", "classification_metrics"),),
    8: (("metrics", "classification_metrics"),),
    9: (("live", "LiveConsensus"), ("predict", "ExpressionAnalyzer")),
}

def source_text(module, name):
    path = HERE / "ml" / f"{module}.py"
    try:
        text = path.read_text(encoding="utf-8")
        for obj in ast.parse(text).body:
            if isinstance(obj, (ast.FunctionDef, ast.ClassDef)) and obj.name == name:
                return ast.get_source_segment(text, obj)
    except (OSError, SyntaxError):
        pass
    return f"{path.name} içinde {name} kaynağı bulunamadı."
