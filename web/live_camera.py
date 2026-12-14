"""One live stream per browser session. Only scores and the last reply survive a frame."""
from base64 import b64decode, b64encode
from io import BytesIO
from PIL import Image

from homtech.ml.live import LiveConsensus
from homtech.ml.predict import FaceNotFound, ImageInputError
from homtech.scenes import EXPRESSIONS
from homtech.portraits import CELLS, portrait

def decode_frame(encoded, photo=False):
    if not isinstance(encoded, str) or len(encoded) > (2_400_000 if photo else 900_000):
        raise ValueError("Invalid frame")
    with Image.open(BytesIO(b64decode(encoded, validate=True)), formats=("JPEG", "PNG") if photo else ("JPEG",)) as image:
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
                              face=list(map(float, pred.face)), confirmed=bool(confirmed), uncertain=bool(pred.uncertain), label=pred.label)
            return
        self.consensus.reset()
        self.reply["message"] = message

def analyze_still(event, model):
    """Analyze a capture, file or normalized selection. Never keep the source pixels."""
    if not isinstance(event, dict) or type(event.get("id")) is not int:
        return {}
    reply = {"id": event["id"]}
    try:
        key = event.get("example")
        if key is not None:
            if not isinstance(key, str) or key not in CELLS:
                raise ValueError("Unknown example")
            image, origin = example_photo(key)
            buf = BytesIO()
            image.save(buf, "PNG")
            reply.update(photo=b64encode(buf.getvalue()).decode("ascii"), origin=origin)
        else:
            image = decode_frame(event.get("image"), photo=True)
        region = event.get("region")
        if region is not None:
            if not isinstance(region, list) or len(region) != 4 or not all(type(v) in (float, int) and 0 <= v <= 1 for v in region):
                raise ValueError("Invalid region")
            region = tuple(region)
        pred = model().predict(image, camera=key is not None or event.get("camera") is True, region=region)
        reply.update(label=pred.label, second=pred.second_label, uncertain=bool(pred.uncertain),
                     close=bool(pred.close_portrait), confirmed=not pred.uncertain,
                     face=list(map(float, pred.face)))
    except ImageInputError as exc:
        reply.update(message=str(exc), select=True)
    except (ValueError, OSError, RuntimeError, Image.DecompressionBombError, SyntaxError):
        reply["message"] = "Görüntü işlenemedi. Başka bir fotoğraf deneyin."
    return reply

def example_photo(label):
    """Use the local archive only in a full desktop checkout. Cloud has no archive."""
    from homtech.ml.capture_data import DEFAULT_ORIGINAL_ARCHIVE
    if DEFAULT_ORIGINAL_ARCHIVE.is_file():
        from homtech.demo_examples import EXAMPLES
        try:
            return next(e for e in EXAMPLES if e.label == label).read(), "RAF-DB örneği"
        except ImageInputError:
            pass
    return portrait(CELLS[label]), "Sentetik portre"
