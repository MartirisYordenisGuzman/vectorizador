import io
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # como en server.py, antes de importar numpy
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SAMPLES = ROOT / "muestras"


def encode(img, fmt="PNG", **kw):
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


@pytest.fixture(scope="session")
def logo():
    """Logo pequeño en JPEG muy comprimido: el caso de baja calidad."""
    img = Image.new("RGB", (400, 400), "#1e3a8a")
    d = ImageDraw.Draw(img)
    d.ellipse((60, 60, 340, 340), fill="white")
    d.ellipse((130, 130, 270, 270), fill="#1e3a8a")
    d.rectangle((180, 100, 220, 300), fill="#38bdf8")
    return encode(img.resize((90, 90), Image.BILINEAR), "JPEG", quality=25)


@pytest.fixture(scope="session")
def dark_bg_bar():
    """Degradado sobre fondo azul marino, JPEG q40: el caso de «quitar fondo» con muchos colores."""
    im = Image.new("RGB", (160, 100), (13, 20, 36))
    dr = ImageDraw.Draw(im)
    for x in range(30, 130):
        dr.line([(x, 20), (x, 80)], fill=(60 + x, 120, 230))
    return encode(im, "JPEG", quality=40)
