"""One live stream per browser session. Only scores and the last reply survive a frame."""
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from time import monotonic

from PIL import Image
import streamlit as st

from homtech.ml.live import LiveConsensus
from homtech.ml.predict import FaceNotFound, ImageInputError
from homtech.scenes import BALANCED, EXPRESSIONS

WEB = Path(__file__).resolve().parent
camera = st.components.v2.component(
    "homtech_camera",
    html=(WEB / "camera.html").read_text(encoding="utf8"),
    css=(WEB / "camera.css").read_text(encoding="utf8"),
    js=(WEB / "camera.js").read_text(encoding="utf8"),
)


def decode_frame(encoded):
    if not isinstance(encoded, str) or len(encoded) > 900_000:
        raise ValueError("Invalid frame")
    with Image.open(BytesIO(b64decode(encoded, validate=True)), formats=("JPEG",)) as image:
        if min(image.size) < 48 or max(image.size) > 720:
            raise ValueError("Invalid frame dimensions")
        return image.convert("RGB")


class LiveSession:
    def __init__(self):
        self.consensus = LiveConsensus()
        self.reset()

    def reset(self):
        self.consensus.reset()
        self.reply = {}
        self.last = None
        self.stream = None
        self.scene = None

    def accept(self, event, model, now):
        if not isinstance(event, dict):
            self.reset()
            return
        stream, seq = event.get("stream"), event.get("seq")
        if not isinstance(stream, str) or len(stream) > 64 or type(seq) is not int:
            return
        if self.stream != stream or self.last is None or now - self.last > self.consensus.window:
            self.consensus.reset()
        if self.stream == stream and seq <= self.reply.get("seq", -1):
            return
        self.stream, self.last = stream, now
        self.reply = {"stream": stream, "seq": seq}
        self.scene = None
        try:
            image = decode_frame(event.get("jpeg"))
            pred = model().predict(image, camera=True)
        except FaceNotFound:
            message = "Yüz bulunamadı. Kameraya dönün ve yüzünüzü kadraja alın."
        except ImageInputError as exc:
            message = str(exc)
        except (ValueError, OSError, RuntimeError, Image.DecompressionBombError, SyntaxError):
            message = "Kare işlenemedi. Kamerayı kapatıp tekrar açın."
        else:
            self.consensus.expire(now)
            stable = self.consensus.observe(None if pred.uncertain else pred.label, now)
            pred = self.consensus.smooth(pred, now)
            confirmed = stable == pred.label and not pred.uncertain
            name, scene = EXPRESSIONS[pred.label]
            self.scene = scene if confirmed else None
            self.reply.update(name=name, second=EXPRESSIONS[pred.second_label][0],
                              face=list(map(float, pred.face)), confirmed=bool(confirmed))
            return
        self.consensus.reset()
        self.reply["message"] = message


@st.fragment
def show_camera(model):
    state = st.session_state
    if "live" not in state:
        state.live = LiveSession()
    live = state.live
    key = f"live_camera_{state.get('serial', 0)}"

    def receive():
        if state.get("source") == "Canlı" and state.get("view") == "Uygulama":
            live.accept(state[key].frame, model, monotonic())

    def preview():
        if (live.scene and live.last is not None and monotonic() - live.last < LiveConsensus.window
                and state[key].preview == live.scene.title):
            state.preview = live.scene
            st.rerun(scope="app")

    scene = live.scene
    camera(key=key, on_frame_change=receive, on_preview_change=preview,
           data=dict(live.reply, interval=round(LiveConsensus.frame_interval * 1000),
                     scene=scene.title if scene else None,
                     active=state.get("active", BALANCED).title,
                     preview=state.preview.title if state.get("preview") else None))
