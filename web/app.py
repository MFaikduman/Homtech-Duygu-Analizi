"""Streamlit host for the HOMTECH desktop-style workspace."""
import base64
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path
import sys
from time import monotonic

from PIL import Image
import streamlit as st

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
sys.path[:0] = [str(WEB), str(ROOT / "src")]
from homtech.ml.live import LiveConsensus
from homtech.scenes import EXPRESSIONS, HOME_MODES
from homtech.symbols import PATHS
from homtech.portraits import CELLS
from live_camera import LiveSession, analyze_still
from presentation import slide_data, PDF

st.set_page_config(page_title="HOMTECH · EmotionAI", layout="wide", initial_sidebar_state="collapsed")
st.html(WEB / "theme.css")


def read(name):
    return (WEB / name).read_text(encoding="utf8")


@st.cache_resource(show_spinner=False)
def analyzer():
    from runtime import Analyzer
    return Analyzer()


@st.cache_data(show_spinner=False)
def workspace():
    with Image.open(ROOT / "src/homtech/living-room.png") as image:
        image.thumbnail((2160, 1600))
        output = BytesIO()
        image.convert("RGB").save(output, "JPEG", quality=94)
    return dict(room=base64.b64encode(output.getvalue()).decode("ascii"), paths=PATHS,
                scenes=[dict(asdict(s), settings=s.settings) for s in HOME_MODES],
                expressions={k: dict(name=name, mode=HOME_MODES.index(s) if s else None)
                             for k, (name, s) in EXPRESSIONS.items()},
                examples=list(CELLS), interval=round(LiveConsensus.frame_interval * 1000))


@st.cache_data(show_spinner=False)
def slides():
    return dict(content=slide_data(), pdf=base64.b64encode(PDF.read_bytes()).decode("ascii"),
                template=read("viewer.html"), reports=json.loads(read("reports.json")))


ui = st.components.v2.component("homtech_workspace", html=read("camera.html"),
                                css=read("camera.css"), js=read("camera.js") + "\n" + read("course.js"))
state = st.session_state
if "live" not in state:
    state.live = LiveSession()


def receive():
    state.live.accept(state.dashboard.frame, analyzer, monotonic())


def still():
    state.live.reset()
    state.response = analyze_still(state.dashboard.still, analyzer)


def open_course():
    state.live.reset()
    state.load_course = True


# Send large assets only when mounting the workspace or opening the course.
data = dict(result=state.pop("response", None) or state.live.reply)
if not data["result"]:
    data["workspace"] = workspace()
if state.pop("load_course", False):
    data["course"] = slides()
ui(key="dashboard", data=data, on_frame_change=receive, on_still_change=still,
   on_course_change=open_course)
