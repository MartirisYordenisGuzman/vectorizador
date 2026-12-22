"""Regresiones con las imágenes reales que motivaron cada corrección (muestras/)."""
import numpy as np
import pytest
from conftest import SAMPLES

import server


def sample(name):
    path = SAMPLES / name
    if not path.exists():
        pytest.skip(f"falta {name}")
    return path.read_bytes()


def lightness(hex_color):
    return server.rgb_to_lab(np.array([server.hex_to_rgba(hex_color)[:3]], float))[0][0]


def test_bars_keep_middle_color_and_size():
    doc = server.vectorize(sample("barras.jpg"))
    assert (doc["width"], doc["height"]) == (2000, 2000) or doc["width"] > 1900
    assert len(doc["palette"]) >= 4  # la barra del medio no se funde con la alta


def test_thin_swoosh_is_not_a_circle():
    doc = server.vectorize(sample("publimarca.png"))
    # un círculo perfecto sale como M + 4 C + Z: ninguna forma debe ser un círculo aislado
    for s in doc["shapes"]:
        subs = server.parse_d(s["d"])
        for sub in subs:
            assert not (len(sub) == 6 and all(c[0] == "C" for c in sub[1:5]) and len(subs) == 1 and
                        s["c"].lower() in ("#000000", "#050616"))


@pytest.mark.parametrize("k", [8, 16, 32, 64])
@pytest.mark.parametrize("ai_model", ["off", "light", "full"])
def test_md_logo_without_background_has_no_black(k, ai_model):
    import ai
    if ai_model != "off" and not ai.installed(ai_model):
        pytest.skip(f"modelo {ai_model} no descargado")
    doc = server.vectorize(sample("md.jpg"), {"remove_background": True, "max_colors": k, "ai": ai_model})
    assert not [p["c"] for p in doc["palette"] if lightness(p["c"]) < 25]
