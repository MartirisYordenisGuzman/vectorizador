"""Motor: paleta, degradados, fondo, ajuste geométrico y exportación."""
import numpy as np
import pytest
from conftest import encode
from PIL import Image

import fitting
import server


def lightness(hex_color):
    return server.rgb_to_lab(np.array([server.hex_to_rgba(hex_color)[:3]], float))[0][0]


def test_parsers():
    assert server.parse_d("M1,1c1,0,2,0,3,0l0,2Z") == [[("M", 1, 1), ("C", 2, 1, 3, 1, 4, 1), ("L", 4, 3), ("Z",)]]
    assert server.parse_palette("#ff0000 -> #00ff00 ~ 0.5; #000000") == [
        ((255, 0, 0, 255), (0, 255, 0, 255)), ((0, 0, 0, 255), None)]


def test_low_quality_logo_has_no_ghost_colors(logo):
    doc = server.vectorize(logo)
    assert 3 <= len(doc["palette"]) <= 4, doc["palette"]  # sin colores del antialiasing/JPEG
    assert (doc["width"], doc["height"]) == (90, 90)


@pytest.fixture(scope="module")
def ramp():
    g = np.zeros((100, 300, 3), np.uint8)
    g[..., 0] = np.linspace(0, 255, 300)[None, :]
    g[..., 2] = 255 - g[..., 0]
    return encode(Image.fromarray(g))


def test_gradients(ramp):
    soft = server.vectorize(ramp, {"max_colors": 64, "gradients": True})
    flat = server.vectorize(ramp, {"max_colors": 64})
    assert 20 <= len(soft["palette"]) <= 64
    assert len(flat["palette"]) >= 30  # 64 es un máximo: se funden tonos indistinguibles


def test_high_fidelity_keeps_more_tones(dark_bg_bar):
    hf = server.vectorize(dark_bg_bar, {"gradients": True, "max_colors": 64, "high_fidelity": True})
    nm = server.vectorize(dark_bg_bar, {"gradients": True, "max_colors": 64})
    assert len(hf["palette"]) > len(nm["palette"])


@pytest.mark.parametrize("k", [16, 32])
def test_remove_background_leaves_no_dark_tones(dark_bg_bar, k):
    doc = server.vectorize(dark_bg_bar, {"remove_background": True, "max_colors": k})
    assert not [p["c"] for p in doc["palette"] if lightness(p["c"]) < 25]


def test_overshoot_ring_is_fringe():
    cen = server.rgb_to_lab(np.array([[45, 40, 42], [25, 20, 22], [255, 255, 255]], np.uint8))  # logo, aro, fondo
    lbl = np.full((60, 60), 2, np.int32)
    lbl[10:50, 10:50] = 1
    lbl[12:48, 12:48] = 0
    assert server.fringe_colors(lbl, cen, 2, 1.0) == [1]


def test_fitting_square_and_circle():
    sq = []
    for (x0, y0), (dx, dy) in zip([(0, 0), (40, 0), (40, 40), (0, 40)], [(1, 0), (0, 1), (-1, 0), (0, -1)]):
        sq += [(x0 + dx * u, y0 + dy * u) for u in np.linspace(0, 40, 115, endpoint=False)]
    sq = np.array(sq) + np.random.default_rng(1).normal(0, 0.05, (len(sq), 2))
    ops = fitting.refine_loop(sq, [], 0.25, 4.0)
    corners = {(round(o[1]), round(o[2])) for o in ops if o[0] in "ML"}
    assert [o[0] for o in ops].count("C") == 0 and corners == {(0, 0), (40, 0), (40, 40), (0, 40)}
    t = np.linspace(0, 1, 400, endpoint=False)
    circ = np.c_[20 + 15 * np.cos(t * 2 * np.pi), 20 + 15 * np.sin(t * 2 * np.pi)]
    assert len(fitting.refine_loop(circ, [], 0.25, 4.0)) == 6  # M + 4 C + Z
    # un arco fino (un «swoosh») se parece a un círculo pero no debe convertirse en uno
    a = np.linspace(np.radians(250), np.radians(290), 300)
    arc = np.r_[np.c_[500 * np.cos(a), 500 * np.sin(a)], np.c_[497 * np.cos(a[::-1]), 497 * np.sin(a[::-1])]]
    assert not fitting._surrounds(arc, np.zeros(2)) and fitting._surrounds(circ, np.array([20, 20]))


def test_reverse_ops():
    rev = fitting.reverse_ops([("M", 0, 0), ("L", 10, 0), ("C", 12, 0, 12, 2, 12, 4), ("L", 0, 4), ("Z",)])
    assert rev == [("M", 0, 4), ("L", 12, 4), ("C", 12, 2, 12, 0, 10, 0), ("L", 0, 0), ("Z",)]


@pytest.mark.parametrize("fmt", ["svg", "pdf", "eps", "dxf"])
@pytest.mark.parametrize("opts", [{}, {"unit": "mm", "width": 50}, {"draw_style": "stroke_shapes"},
                                  {"draw_style": "stroke_edges"}, {"group_by": "color"}])
def test_render_formats(logo, fmt, opts):
    out, ctype = server.render(server.vectorize(logo), fmt, opts)
    assert len(out) > 200 and ctype
    if fmt == "pdf":
        assert out.startswith(b"%PDF-1.4")


def test_noisy_image_is_fast():
    """Ruido puro: miles de contornos van al motor rápido en vez de tardar minutos."""
    noise = np.random.default_rng(0).integers(0, 255, (200, 200, 3), dtype=np.uint8)
    assert server.vectorize(encode(Image.fromarray(noise)))["seconds"] < 30


@pytest.mark.parametrize("arr", [np.full((1, 1, 3), 200, np.uint8), np.full((100, 100, 3), 77, np.uint8),
                                 np.zeros((1, 400, 3), np.uint8)], ids=["1x1", "solid", "1px-line"])
def test_degenerate_images(arr):
    assert server.vectorize(encode(Image.fromarray(arr)))["width"] == arr.shape[1]


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="transparente"):
        server.vectorize(encode(Image.new("RGBA", (40, 40))))
    with pytest.raises(OSError):
        server.vectorize(b"not an image")
    with pytest.raises(ValueError, match="demasiado grande"):
        server.vectorize(encode(Image.new("L", (10000, 10000))))


def test_render_sanitizes_client_documents():
    doc = {"width": 10, "height": 10, "shapes": [
        {"c": "#ff0000", "d": 'M0 0"/><script>alert(1)</script>'},
        {"c": 'red"><x', "d": "M0 0"}, {"c": "#00ff00", "d": "M0 0 L5 5 Z"}]}
    svg = server.render(doc, "svg", {"stroke_color": '"><x', "draw_style": "stroke_shapes"})[0]
    assert b"<script" not in svg and b'"><x' not in svg and b"M0 0 L5 5 Z" in svg
    with pytest.raises(ValueError):
        server.render({**doc, "width": '10"><script>'}, "svg", {})


def test_ai_light_keeps_original_size(logo):
    import ai
    if not ai.installed("light"):
        pytest.skip("modelo ligero no descargado")
    big = server.vectorize(logo, {"ai": "light"})
    assert big["ai"] == "light" and (big["width"], big["height"]) == (90, 90)
