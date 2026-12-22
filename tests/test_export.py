"""Exportación: cada formato con cada combinación de opciones de la ventana «Descargar».

Los archivos se validan con lectores independientes (XML, estructura PDF/xref, ezdxf con auditoría)
y su tamaño y colocación se comparan con el contrato de las opciones, no con el código que los genera.
"""
import io
import itertools
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zlib

import ezdxf
import ezdxf.bbox
import numpy as np
import pytest
from PIL import Image

import server

UPI = {"in": 1, "cm": 2.54, "mm": 25.4, "pt": 72}
UNITS = ["none", "px", "pt", "in", "cm", "mm"]
STYLES = ["fill_shapes", "stroke_shapes", "stroke_edges"]
ASPECTS = ["preserve_inset", "preserve_overflow", "stretch"]
SIZINGS = [{}, {"scale": 2}, {"width": 50}, {"height": 30}, {"width": 40, "height": 20}]
SVG_NS = "{http://www.w3.org/2000/svg}"


@pytest.fixture(scope="module")
def doc(logo):
    return server.vectorize(logo)


def box(d, unit, sizing, in_dpi=None):
    """Tamaño de la página en la unidad pedida, según lo que promete la interfaz."""
    iw, ih, dpi = d["width"], d["height"], in_dpi or d.get("dpi") or 72
    per = UPI[unit] / dpi if unit in UPI else 1
    W, H = sizing.get("width", 0), sizing.get("height", 0)
    if "scale" in sizing:
        return iw * sizing["scale"] * per, ih * sizing["scale"] * per
    if W and not H:
        return W, W * ih / iw
    if H and not W:
        return H * iw / ih, H
    return (W, H) if W and H else (iw * per, ih * per)


def to_pt(v, unit, d):
    return v * 72 / UPI[unit] if unit in UPI else v * 72 / (d.get("dpi") or 72)


def placed(d, W, H, aspect, ax=0.5, ay=0.5):
    """Rectángulo que ocupa la imagen dentro de la página."""
    sx, sy = W / d["width"], H / d["height"]
    if aspect != "stretch":
        sx = sy = (min if aspect == "preserve_inset" else max)(sx, sy)
    w, h = d["width"] * sx, d["height"] * sy
    x0, y0 = (W - w) * ax, (H - h) * ay
    return x0, y0, x0 + w, y0 + h


def check_pdf(out):
    assert out.startswith(b"%PDF-1.4") and out.rstrip().endswith(b"%%EOF")
    xref = int(re.search(rb"startxref\n(\d+)", out).group(1))
    assert out[xref:xref + 4] == b"xref"
    offs = [int(m) for m in re.findall(rb"(\d{10}) 00000 n", out)]
    for i, off in enumerate(offs, 1):  # la tabla xref apunta exactamente a cada objeto
        assert out[off:].startswith(f"{i} 0 obj".encode())
    w, h = map(float, re.search(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", out).groups())
    length = int(re.search(rb"/Length (\d+)", out).group(1))
    start = out.index(b"stream\n") + 7
    content = zlib.decompress(out[start:start + length]).decode()
    assert content.startswith("q\n") and content.endswith("Q\n")
    return w, h, content


def check_eps(out):
    t = out.decode()
    assert t.startswith("%!PS-Adobe-3.0 EPSF-3.0\n") and t.rstrip().endswith("%%EOF") and "showpage" in t
    assert t.count("gsave") == t.count("grestore")
    w, h = map(float, re.search(r"%%HiResBoundingBox: 0 0 ([\d.]+) ([\d.]+)", t).groups())
    bw, bh = map(int, re.search(r"%%BoundingBox: 0 0 (\d+) (\d+)", t).groups())
    assert (bw, bh) == (int(np.ceil(w)), int(np.ceil(h)))
    return w, h, t


def check_dxf(out):
    dxf = ezdxf.read(io.StringIO(out.decode()))
    assert not dxf.audit().has_errors
    return dxf


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("sizing", SIZINGS, ids=lambda s: "-".join(f"{k}{v}" for k, v in s.items()) or "auto")
@pytest.mark.parametrize("aspect", ASPECTS)
@pytest.mark.parametrize("style", STYLES)
def test_every_format_size_and_layout(doc, unit, sizing, aspect, style):
    opts = {"unit": unit, "aspect": aspect, "draw_style": style, **sizing}
    W, H = box(doc, unit, sizing)
    shapes = len(server.visible_shapes(doc["shapes"]))
    # el fondo del logo es una forma que cubre toda la imagen: su caja es la imagen colocada
    x0, y0, x1, y1 = placed(doc, W, H, aspect)

    svg = ET.fromstring(server.render(doc, "svg", opts)[0])
    assert svg.tag == SVG_NS + "svg" and svg.get("viewBox") == f"0 0 {doc['width']} {doc['height']}"
    paths = sum(1 for _ in svg.iter(SVG_NS + "path"))
    assert paths == shapes * (2 if style == "fill_shapes" else 1)  # el relleno de huecos duplica cada forma
    if unit != "none" or sizing:
        u = "" if unit in ("none", "px") else unit
        assert svg.get("width") == f"{W:.6g}{u}" and svg.get("height") == f"{H:.6g}{u}"
    assert (svg.get("preserveAspectRatio") == "none") == (aspect == "stretch")

    for fmt, check in (("pdf", check_pdf), ("eps", check_eps)):
        w, h, body = check(server.render(doc, fmt, opts)[0])
        assert w == pytest.approx(to_pt(W, unit, doc), abs=2e-3) and h == pytest.approx(to_pt(H, unit, doc), abs=2e-3)
        paint = len(re.findall(r" (?:f|B|S|F grestore)$" if fmt == "pdf" else r"(?: F| S)$", body, re.M))
        assert paint == shapes

    dxf = check_dxf(server.render(doc, "dxf", opts)[0])
    assert dxf.header["$INSUNITS"] == {"in": 1, "mm": 4, "cm": 5}.get(unit, 0)
    msp = dxf.modelspace()
    kinds = {e.dxftype() for e in msp}
    assert kinds <= ({"HATCH"} if style == "fill_shapes" else {"LWPOLYLINE"}) and kinds
    ext = ezdxf.bbox.extents(msp)
    tol = max(W, H) * 0.01
    assert ext.extmin.x == pytest.approx(x0, abs=tol) and ext.extmax.x == pytest.approx(x1, abs=tol)
    assert ext.extmin.y == pytest.approx(H - y1, abs=tol) and ext.extmax.y == pytest.approx(H - y0, abs=tol)


@pytest.mark.parametrize("fmt", ["pdf", "eps", "dxf"])
@pytest.mark.parametrize("ax,ay", list(itertools.product([0, 0.5, 1], repeat=2)))
def test_alignment(doc, fmt, ax, ay):
    opts = {"unit": "mm", "width": 100, "height": 20, "align_x": ax, "align_y": ay}
    W, H = box(doc, "mm", opts)
    x0, y0, x1, y1 = placed(doc, W, H, "preserve_inset", ax, ay)
    out = server.render(doc, fmt, opts)[0]
    if fmt == "dxf":
        ext = ezdxf.bbox.extents(check_dxf(out).modelspace())
        assert ext.extmin.x == pytest.approx(x0, abs=0.5) and ext.extmax.y == pytest.approx(H - y0, abs=0.5)
    else:  # la matriz de colocación lleva el desplazamiento horizontal en puntos
        body = (check_pdf if fmt == "pdf" else check_eps)(out)[2]
        m = re.search(r"([-\d.]+) ([-\d.]+) ([-\d.]+) ([-\d.]+) ([-\d.]+) ([-\d.]+)(?: cm|\] concat)", body)
        assert float(m.group(5)) == pytest.approx(to_pt(x0, "mm", doc), abs=0.01)


@pytest.mark.parametrize("version,head", [("svg_1_0", 'version="1.0"'), ("svg_1_1", 'version="1.1"'),
                                          ("svg_tiny_1_2", 'baseProfile="tiny"')])
def test_svg_versions(doc, version, head):
    out = server.render(doc, "svg", {"svg_version": version})[0].decode()
    assert head in out and ET.fromstring(out.encode()) is not None


def test_svg_adobe_and_flags(doc):
    sized = lambda o: ET.fromstring(server.render(doc, "svg", o)[0]).get("width") is not None
    adobe = server.render(doc, "svg", {"adobe": True, "svg_version": "svg_1_1"})[0].decode()
    assert "vector-effect" not in adobe and sized({"adobe": True})  # Illustrator: sin non-scaling y con tamaño
    assert sized({"fixed_size": True}) and not sized({})
    assert 'shape-rendering="crispEdges"' in server.render(doc, "svg", {"aliased": True})[0].decode()


def test_svg_fill_options(doc):
    n = len(server.visible_shapes(doc["shapes"]))
    count = lambda o: len(re.findall(r"<path", server.render(doc, "svg", o)[0].decode()))
    assert count({"gap_filler": False}) == n
    grouped = server.render(doc, "svg", {"group_by": "color", "gap_filler": False})[0].decode()
    assert grouped.count('<g fill="') == len({s["c"] for s in server.visible_shapes(doc["shapes"])})
    assert 'stroke-width="4"' in server.render(doc, "svg", {"gap_width": 4})[0].decode()
    plain = server.render(doc, "svg", {"gap_non_scaling": False})[0].decode()
    assert "vector-effect" not in plain


def test_stroke_options(doc):
    o = {"draw_style": "stroke_shapes", "stroke_width": 3, "stroke_override": True, "stroke_color": "#ff0000"}
    svg = server.render(doc, "svg", o)[0].decode()
    assert 'stroke-width="3"' in svg and set(re.findall(r'stroke="(#\w+)"', svg)) == {"#ff0000"}
    assert "vector-effect" not in server.render(doc, "svg", {**o, "stroke_non_scaling": False})[0].decode()
    assert "1 0 0 RG 3 w" in check_pdf(server.render(doc, "pdf", o)[0])[2]
    assert "1 0 0 RGB N" in check_eps(server.render(doc, "eps", o)[0])[2]
    colors = {e.dxf.true_color for e in check_dxf(server.render(doc, "dxf", o)[0]).modelspace()}
    assert colors == {ezdxf.colors.rgb2int((255, 0, 0))}
    # color propio de cada forma cuando no se fuerza
    svg = server.render(doc, "svg", {**o, "stroke_override": False})[0].decode()
    assert len(set(re.findall(r'stroke="(#\w+)"', svg))) > 1
    # un color de trazo malicioso no llega al archivo
    assert "<script" not in server.render(doc, "svg", {**o, "stroke_color": '"/><script>'})[0].decode()


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("level", ["lines_only", "lines_and_arcs", "lines_arcs_and_splines"])
def test_dxf_levels(doc, style, level):
    kinds = {e.dxftype() for e in check_dxf(server.render(doc, "dxf", {"draw_style": style, "dxf_level": level})[0])
             .modelspace()}
    if style == "fill_shapes":
        assert kinds == {"HATCH"}
    elif level == "lines_arcs_and_splines":
        assert kinds <= {"SPLINE", "LWPOLYLINE", "POLYLINE"} and "SPLINE" in kinds
    else:
        assert kinds == {"LWPOLYLINE"}


def test_input_dpi(doc):
    w, _, _ = check_pdf(server.render(doc, "pdf", {"unit": "in", "input_dpi": 300})[0])
    assert w == pytest.approx(doc["width"] / 300 * 72, abs=1e-3)


def test_hidden_and_edited_shapes(doc):
    d = {**doc, "shapes": [{**s, "c": "#00ff00"} if i == 0 else {**s, "hidden": i == 1}
                           for i, s in enumerate(doc["shapes"])]}
    svg = server.render(d, "svg", {"gap_filler": False})[0].decode()
    assert svg.count("<path") == len(doc["shapes"]) - 1 and 'fill="#00ff00"' in svg


@pytest.mark.skipif(not shutil.which("sips"), reason="sips (macOS) rasteriza el PDF con el motor del sistema")
@pytest.mark.parametrize("gap", [True, False])
def test_pdf_looks_like_the_original(doc, logo, tmp_path, gap):
    pdf, png = tmp_path / "a.pdf", tmp_path / "a.png"
    pdf.write_bytes(server.render(doc, "pdf", {"gap_filler": gap})[0])
    subprocess.run(["sips", "-s", "format", "png", str(pdf), "--out", str(png)], check=True, capture_output=True)
    got = np.asarray(Image.open(png).convert("RGB").resize((doc["width"], doc["height"])), float)
    ref = np.asarray(Image.open(io.BytesIO(logo)).convert("RGB"), float)
    # macOS aplica su perfil de color (≈5 niveles por canal); un archivo roto o vacío daría > 60
    assert np.abs(got - ref).mean() < 20
    assert np.abs(got - np.full_like(ref, 255)).mean() > 60
