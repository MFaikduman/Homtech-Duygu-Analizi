"""HOMTECH classroom web app. Run from the repository root with Streamlit."""
import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path
import sys

import streamlit as st
from PIL import Image, ImageDraw

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
sys.path[:0] = [str(WEB), str(ROOT / "src")]
from homtech.scenes import BALANCED, EXPRESSIONS, HOME_MODES
from presentation import viewer, offline_html, PDF

st.set_page_config(page_title="HOMTECH · EmotionAI", layout="wide", initial_sidebar_state="collapsed")
st.html(WEB / "theme.css")
state = st.session_state


@st.cache_data(show_spinner=False)
def slides():
    return viewer()


@st.cache_resource(show_spinner=False)
def analyzer():
    from runtime import Analyzer
    return Analyzer()


@st.cache_data(show_spinner=False)
def room():
    with Image.open(ROOT / "src/homtech/living-room.png") as image:
        image.thumbnail((1750, 1200))
        output = BytesIO()
        image.convert("RGB").save(output, "JPEG", quality=90)
        return base64.b64encode(output.getvalue()).decode("ascii")


def clear_input():
    for key in ("result", "signature", "failure", "preview", "live"):
        state.pop(key, None)
    state.serial = state.get("serial", 0) + 1


def set_scene(scene=None, apply=False):
    if apply:
        state.active = scene
    state.preview = None if apply else scene


def show_room():
    current = state.get("active", BALANCED)
    shown = state.get("preview") or current
    preview = shown != current
    brightness = 0.45 + shown.brightness / 100
    tag = f"Önizleme &nbsp; / &nbsp; Etkin mod · {current.title}" if preview else "Etkin mod"
    st.html(f'''<div class="room">
      <div class="interior" style="background-image:url(data:image/jpeg;base64,{room()});
        filter:brightness({brightness});background-color:{shown.color}99"></div>
      <div class="shade"><div>{tag}</div><strong>{shown.title}</strong><span>{shown.settings}</span></div>
    </div>''')
    cols = st.columns(4, gap="small")
    for col, scene in zip(cols, HOME_MODES):
        col.button(scene.title, type="primary" if shown == scene else "secondary",
                   width="stretch", on_click=set_scene, args=(scene,), help=scene.settings)
    if preview:
        left, cancel, apply = st.columns([2, 1, 1])
        left.caption(f"{shown.purpose} · Önizleme açık")
        cancel.button("Vazgeç", on_click=set_scene, width="stretch")
        apply.button("Modu uygula", on_click=set_scene, args=(shown, True), type="primary", width="stretch")


def analyze(upload, camera):
    from runtime import photo, ImageInputError
    raw = upload.getvalue()
    digest = (hashlib.sha256(raw).digest(), camera)
    if state.get("signature") != digest:
        state.signature = digest
        state.pop("failure", None)
        state.pop("result", None)
        try:
            with st.spinner("Yüz inceleniyor…"):
                image = photo(raw)
                prediction = analyzer().predict(image, camera)
                bounds = prediction.face
                draw = ImageDraw.Draw(image)
                x, y, w, h = bounds
                draw.rectangle((x*image.width, y*image.height, (x+w)*image.width, (y+h)*image.height),
                               outline="#65edb8", width=3)
                image.thumbnail((460, 270))
                state.result = (prediction.label, prediction.second_label, prediction.uncertain, image)
        except ImageInputError as exc:
            state.failure = str(exc)
        except (FileNotFoundError, OSError, ValueError, RuntimeError):
            state.failure = "Analiz tamamlanamadı. Model dosyalarını veya fotoğrafı kontrol edin."
    if state.get("failure"):
        st.warning(state.failure)
    elif state.get("result"):
        st.image(state.result[3])
        return state.result[:3]


def analysis():
    # Keep the camera mounted when preview controls appear or disappear.
    with st.container(key="room_controls"):
        show_room()
    choice = st.segmented_control("Görüntü kaynağı", ["Örnek", "Fotoğraf", "Tek kare", "Canlı"],
                                  default="Örnek", key="source", required=True, on_change=clear_input,
                                  label_visibility="collapsed", width="stretch")
    if choice == "Canlı":
        from live_camera import show_camera
        st.html("<style>.shade{min-height:clamp(122px,19vh,200px);padding:1rem 2rem}"
                ".shade strong{font-size:34px;margin:0}</style>")
        show_camera(analyzer)
        st.caption("Yüz ifadesi kişinin ruh hâlini kesin olarak göstermez. Işık değişikliği yalnızca oda önizlemesinde uygulanır.")
        return
    left, right = st.columns([1.1, 1], gap="medium")
    result = None
    with left.container(border=True):
        st.subheader("Görüntü kaynağı")
        if choice == "Örnek":
            records = json.loads((WEB / "examples.json").read_text(encoding="utf-8"))
            name = st.selectbox("RAF-DB test örneği", list(records),
                                format_func=lambda k: EXPRESSIONS[k][0], on_change=clear_input)
            item = records[name]
            st.caption(f"{item['file']} · Eğitimden sonra kaydettiğimiz model çıktısı. Örnek fotoğraflar paylaşılmıyor.")
            result = item["label"], item["second"], item["uncertain"]
        else:
            st.caption("Görüntü analiz için sunucuya gönderilir. Uygulama fotoğrafı dosyaya kaydetmez. "
                       "Yalnızca paylaşma izniniz olan bir fotoğraf kullanın.")
            key = "input_" + str(state.get("serial", 0))
            if choice == "Tek kare":
                upload = st.camera_input("Kameradan tek kare al", key=key)
            else:
                upload = st.file_uploader("Tek yüz içeren bir fotoğraf", type=["jpg", "jpeg", "png", "webp"],
                                          key=key, max_upload_size=10)
            if upload is not None:
                result = analyze(upload, choice == "Tek kare")
                st.button("Görüntüyü temizle", on_click=clear_input)
            else:
                state.pop("result", None)
                state.pop("signature", None)
    with right.container(border=True):
        st.subheader("İfade analizi")
        if result is None:
            st.write("Net ve önden çekilmiş bir yüz fotoğrafı seçin.")
            st.caption("Yüz ifadesi kişinin ruh hâlini kesin olarak göstermez.")
            return
        label, second, uncertain = result
        name, scene = EXPRESSIONS[label]
        st.html(f'<div class="prediction">{"Olası ifade · " if uncertain else ""}{name}</div>')
        st.caption("İkinci tahmin · " + EXPRESSIONS[second][0])
        if scene is None:
            st.write("İğrenme için ışık önerisi tanımlanmadı.")
        elif uncertain:
            st.write("Tahmin kararsız olduğu için ışık önerisi yok.")
        elif scene == state.get("active", BALANCED):
            st.success(f"Önerilen {scene.title} modu zaten etkin.")
        else:
            st.button(f"{scene.title} modunu önizle", type="primary", width="stretch",
                      on_click=set_scene, args=(scene,))
        st.caption("Işık değişikliği yalnızca oda önizlemesinde uygulanır.")


def presentation():
    body = slides()
    st.iframe('<!doctype html><html lang="tr"><body style="margin:0">' + body + '</body></html>',
              height=740, alt="HOMTECH sunumu")
    with st.expander("Sunumu indir"):
        a,b = st.columns(2)
        a.download_button("PDF", PDF.read_bytes(), file_name=PDF.name, mime="application/pdf",
                          width="stretch", on_click="ignore")
        b.download_button("Çevrimdışı sunum", offline_html(body).encode("utf-8"), file_name="HOMTECH_Sunum.html",
                          mime="text/html", width="stretch", on_click="ignore")


brand, tabs = st.columns([1.25, 1], vertical_alignment="center")
brand.html('<div class="brand">HOMTECH <span>EmotionAI</span></div>')
page = tabs.segmented_control("Bölüm", ["Sunum", "Uygulama"], default="Sunum", key="view",
                              required=True, label_visibility="collapsed", width="stretch", on_change=clear_input)
if page == "Sunum":
    presentation()
else:
    analysis()
