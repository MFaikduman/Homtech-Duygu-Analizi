"""Build the same slide viewer for Streamlit and a portable classroom HTML file."""
import base64
import json
from io import BytesIO
from pathlib import Path
import sys

import pypdfium2 as pdfium

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
sys.path.insert(0, str(ROOT / "src"))
from homtech.course_source import TOPICS, MATRIX_TOPICS, SOURCES, source_text

PDF = ROOT / "output/pdf/HOMTECH_EmotionAI_Proje_Sunumu.pdf"
OFFLINE = ROOT / "output/web/HOMTECH_Sunum.html"


def slide_data():
    pages = []
    with pdfium.PdfDocument(PDF) as document:
        if len(document) != len(TOPICS):
            raise ValueError("Sunum sayfaları ile konu listesi uyuşmuyor.")
        for page in document:
            bitmap = page.render(scale=2)
            buffer = BytesIO()
            bitmap.to_pil().save(buffer, "WEBP", quality=93, method=4)
            pages.append("data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"))
            bitmap.close()
            page.close()
    snippets = {f"{module}.py / {name}": source_text(module, name)
                for group in SOURCES.values() for module, name in group}
    links = {i: [f"{module}.py / {name}" for module, name in group]
             for i, group in SOURCES.items()}
    return dict(pages=pages, topics=TOPICS, matrixTopics=MATRIX_TOPICS, snippets=snippets, links=links)


def viewer(content=None):
    data = json.dumps(content or slide_data(), ensure_ascii=False).replace("<", r"\u003c")
    return (WEB / "viewer.html").read_text(encoding="utf-8").replace("/*DATA*/", data)


def offline_html(body):
    return ('<!doctype html><html lang="tr"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>HOMTECH · BİL4011</title><body style="margin:0;background:#27292e">'
            + body.replace('id="ht-deck"', 'id="ht-deck" class="offline"', 1)
            + '</body></html>')


if __name__ == "__main__":
    OFFLINE.parent.mkdir(exist_ok=True, parents=True)
    OFFLINE.write_text(offline_html(viewer()), encoding="utf-8")
    print(OFFLINE)
