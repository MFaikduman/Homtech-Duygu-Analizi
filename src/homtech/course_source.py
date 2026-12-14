"""Presentation topics and read-only project source excerpts, independent of Qt."""

import ast
from pathlib import Path

HERE = Path(__file__).parent
TOPICS = ("HOMTECH", "Literatür", "Veri seti", "Özellik çıkarımı", "PCA ve SVM",
          "Doğrusal ve RBF", "C parametresi", "Test doğruluğu", "İki model", "Hata matrisi", "Canlı demo")

MATRIX_TOPICS = ("Test doğruluğu", "İki model", "Hata matrisi")

# The classroom deck is code-free. Project sources remain accessible in the repository.
SOURCES = {}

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
