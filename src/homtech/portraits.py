"""Photo examples created for the public demo, independent of RAF-DB and test metrics."""
from pathlib import Path
from PIL import Image

SHEET = Path(__file__).with_name("portraits.png")
CELLS = {"happy": 0, "angry": 1, "neutral": 10, "sad": 11, "surprise": 12, "fear": 5, "disgust": 6}


def portrait(index):
    with Image.open(SHEET) as sheet:
        x, y = index % 4, index // 4
        left, top = round(x * sheet.width / 4), round(y * sheet.height / 4)
        right, bottom = round((x+1) * sheet.width / 4), round((y+1) * sheet.height / 4)
        return sheet.crop((left+6, top+6, right-6, bottom-6)).convert("RGB")
