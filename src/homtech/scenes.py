"""Lighting modes shared by the desktop and the classroom web app."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Scene:
    title: str
    kelvin: int
    brightness: int
    color: str
    purpose: str

    @property
    def settings(self) -> str:
        return f"{self.kelvin:,} K  ·  %{self.brightness} parlaklık".replace(",", ".")


BALANCED = Scene("Günlük", 3500, 55, "#F5D9A4", "Dengeli ışık")
WARM = Scene("Sıcak ortam", 3000, 68, "#F4BA66", "Sohbet ve mola")
SOFT = Scene("Rahatlama", 2700, 33, "#F19A62", "Yumuşak, loş ışık")
BRIGHT = Scene("Odak", 4200, 78, "#F4E9D0", "Okuma ve ders")
HOME_MODES = (BALANCED, WARM, SOFT, BRIGHT)

EXPRESSIONS = {
    "happy": ("Mutluluk", WARM),
    "angry": ("Kızgınlık", SOFT),
    "fear": ("Korku", SOFT),
    "sad": ("Üzüntü", WARM),
    "surprise": ("Şaşkınlık", BRIGHT),
    "neutral": ("Nötr", BALANCED),
    "disgust": ("İğrenme", None),
}
