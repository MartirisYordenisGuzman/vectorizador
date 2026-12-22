"""Vectorizador: imagen raster -> SVG / PDF / EPS / DXF (PNG se rasteriza en el navegador).

Pipeline de procesado:
  1. Limpieza de ruido/artefactos JPEG que conserva bordes (NL-means).
  2. Super-muestreo hasta ~2000 px de lado: el trazado trabaja con sub-píxel.
  3. Paleta por k-means en espacio Lab (perceptual). En modo automático se fusionan
     colores casi iguales y se descartan los colores "de mezcla" del antialiasing.
  4. Suavizado de fronteras: cada color se difumina y gana el más fuerte en cada píxel,
     así los bordes escalonados de una imagen pequeña salen como curvas limpias.
  5. Trazado con potrace + ajuste geométrico (fitting.py: rectas, esquinas, círculos, Bézier);
     vtracer cuando hay muchos colores o contornos. Vuelta a coordenadas de la imagen original.

API:
  POST /vectorize?<opciones de procesado>            cuerpo: imagen -> JSON {width,height,shapes,palette}
  POST /vectorize?...&format=svg|pdf|eps|dxf&...      cuerpo: imagen -> archivo (opciones de salida en la query)
  POST /render?format=svg|pdf|eps|dxf                 cuerpo: JSON {width,height,shapes,options} -> archivo
"""
import io
import json
import logging
import math
import os
import re
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# antes de importar numpy: el paralelismo viene de atender varias peticiones a la vez, y
# OpenBLAS con sus propios hilos dentro de varios hilos de Python falla en Windows
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2  # noqa: E402
import ezdxf
import ezdxf.path
import numpy as np
import potrace
import vtracer

import ai
import fitting
from PIL import Image, ImageOps

__version__ = "1.2.0"
INDEX = Path(__file__).parent / "index.html"

MAX_BYTES = 25 * 1024 * 1024
MAX_INPUT_PIXELS = 3_145_828  # mismo tope que vectorizer.ai
WORK_SIDE = 2000              # lado largo de trabajo tras el super-muestreo
TOLERANCE = {  # line fit: (length_threshold vtracer, opttolerance potrace, decimales, error máx. de ajuste en px)
    "coarse": (10.0, 0.5, 1, 0.45), "medium": (6.0, 0.2, 2, 0.25),
    "fine": (4.0, 0.1, 2, 0.15), "superfine": (3.5, 0.05, 3, 0.08),
}
# (umbral vtracer, alphamax potrace, redondeo máx. en px que se convierte en esquina viva)
CORNERS = {"auto": (60, 1.0, 4.0), "sharp": (35, 0.6, 8.0), "rounded": (110, 1.25, 0.0)}
POTRACE_MAX_LAYERS = 48  # potrace es Python puro: con más colores se usa vtracer
POTRACE_MAX_PATHS = 1500  # ni con más contornos (ruido, fotos): tardaría minutos
MAX_DECODE_PIXELS = 40_000_000  # por encima ni se decodifica (bombas de descompresión)
Image.MAX_IMAGE_PIXELS = MAX_DECODE_PIXELS
SAFE_D_RE = re.compile(r"[MLCZmlcz0-9eE.,+\-\s]*")
TRACE_SCALE = 2.0        # potrace rinde mejor cerca de la resolución nativa
DENOISE = [0, 3, 6, 10]

HEX_RE = re.compile(r"#([0-9a-fA-F]{6})([0-9a-fA-F]{2})?")


# ---------------------------------------------------------------- utilidades de color

def hex_to_rgba(h):
    m = HEX_RE.fullmatch(h.strip())
    if not m:
        raise ValueError(f"Color no válido: {h}")
    v = m.group(1)
    return (int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16), int(m.group(2) or "ff", 16))


def rgb_to_hex(c):
    return "#%02x%02x%02x" % tuple(int(x) for x in c[:3])


def rgb_to_lab(rgb):
    """rgb uint8 (...,3) -> Lab float32 con rangos reales (L 0..100)."""
    a = np.asarray(rgb, np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(np.shape(rgb)[:-1] + (3,))


def lab_to_rgb(lab):
    a = np.asarray(lab, np.float32).reshape(-1, 1, 3)
    return np.clip(cv2.cvtColor(a, cv2.COLOR_LAB2RGB).reshape(-1, 3) * 255 + 0.5, 0, 255).astype(np.uint8)


def parse_palette(s):
    """'#ff0000 -> #00ff00 ~ 0.02; #000000; #ffffff -> #00000000' -> [(rgba, rgba_destino|None)]."""
    out = []
    for entry in filter(None, (e.strip() for e in (s or "").split(";"))):
        entry = entry.split("~")[0]  # shortcut: la tolerancia se ignora, todo se ajusta al color más cercano
        src, _, dst = entry.partition("->")
        out.append((hex_to_rgba(src), hex_to_rgba(dst) if dst.strip() else None))
    return out


# ---------------------------------------------------------------- procesado

def load_image(data):
    try:
        img = Image.open(io.BytesIO(data))
    except Image.DecompressionBombError:
        img = None
    if img is None or img.size[0] * img.size[1] > MAX_DECODE_PIXELS:
        raise ValueError(f"Imagen demasiado grande (máx. {MAX_DECODE_PIXELS // 1_000_000} megapíxeles)")
    img = ImageOps.exif_transpose(img)
    dpi = img.info.get("dpi", (72, 72))[0] or 72
    img = img.convert("RGBA")
    w, h = img.size
    if w * h > MAX_INPUT_PIXELS:
        f = math.sqrt(MAX_INPUT_PIXELS / (w * h))
        img = img.resize((max(1, int(w * f)), max(1, int(h * f))), Image.LANCZOS)
    return np.array(img), float(dpi), (w, h)


def enhance(arr, model):
    """Real-ESRGAN ×4 over the color; the alpha is enlarged with a classic filter (the model is RGB)."""
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr[..., :3])).save(buf, "PNG")
    rgb = np.array(Image.open(io.BytesIO(ai.upscale(buf.getvalue(), model))).convert("RGB"))
    alpha = cv2.resize(arr[..., 3], (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
    return np.dstack([rgb, alpha])


def nearest(lab_px, centers):
    """Índice del centro más cercano para cada píxel (por bloques para no agotar memoria)."""
    out = np.empty(len(lab_px), np.int32)
    centers = centers.astype(np.float64)
    c2 = (centers ** 2).sum(1)
    for i in range(0, len(lab_px), 65536):
        x = lab_px[i:i + 65536].astype(np.float64)
        # producto escalar a mano (3 canales): sin BLAS, que falla con varios hilos en Windows
        dot = x[:, :1] * centers[:, 0] + x[:, 1:2] * centers[:, 1] + x[:, 2:3] * centers[:, 2]
        out[i:i + 65536] = np.argmin(c2[None, :] - 2 * dot, axis=1)
    return out


def auto_palette(samples, k0=48):
    """k-means con muchos colores y luego simplificación al estilo de un diseñador."""
    k0 = min(k0, len(np.unique(samples.round(1), axis=0)))
    if k0 < 2:
        return samples[:1].copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2)
    _, lbl, centers = cv2.kmeans(samples, k0, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    w = np.bincount(lbl.ravel(), minlength=k0).astype(np.float64)
    centers = centers.astype(np.float64)

    # 1) fusionar colores casi iguales (ΔE < 10) salvo que sean dos nubes bien separadas: el ruido
    #    JPEG parte una zona plana en grupos que se solapan (distancia ~ su dispersión); dos
    #    colores reales cercanos (dos azules de barras vecinas) son nubes compactas y separadas.
    lbl = lbl.ravel()
    spread = np.array([np.sqrt(((samples[lbl == i] - centers[i]) ** 2).sum(1).mean()) if w[i] else 0
                       for i in range(k0)])
    while len(centers) > 1:
        d = np.linalg.norm(centers[:, None] - centers[None], axis=2)
        apart = (d >= 4) & (d > 2.5 * (spread[:, None] + spread[None])) & \
                (np.minimum(w[:, None], w[None]) / w.sum() >= 0.01)
        d = np.where(apart, np.inf, d)
        np.fill_diagonal(d, np.inf)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        if d[i, j] > 10:
            break
        spread[i] = max(spread[i], spread[j], d[i, j] / 2)  # la nube fusionada abarca ambas
        spread = np.delete(spread, j)
        centers[i] = (centers[i] * w[i] + centers[j] * w[j]) / (w[i] + w[j])
        w[i] += w[j]
        centers, w = np.delete(centers, j, 0), np.delete(w, j)

    # 2) descartar restos minúsculos (los bordes ya no entran: se muestrea sólo en zonas planas)
    keep = w / w.sum() >= 5e-4
    return centers[keep].astype(np.float32)


LEVEL_KEY = np.array([1 << 40, 1 << 20, 1])


def detect_background(lab, opaque):
    """Fondo = color dominante y uniforme del borde de la imagen. Devuelve (color Lab,
    tolerancia ΔE) o None. La tolerancia crece con el ruido del propio fondo (JPEG, viñeteado),
    así todos sus tonos cuentan como fondo y no sólo uno."""
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bmask = np.concatenate([opaque[0], opaque[-1], opaque[:, 0], opaque[:, -1]])
    if bmask.mean() < 0.5:
        return None  # ya es transparente
    px = border[bmask].astype(np.float64)
    bg = np.median(px, axis=0)
    d = np.linalg.norm(px - bg, axis=1)
    if (d < 12).mean() < 0.6:
        return None  # el borde no es un fondo liso (foto, recorte)
    noise = np.percentile(d[d < 12], 90)
    return bg, float(np.clip(3 * noise + 4, 8, 16))


def weighted_sample(pool_lab, n, rng):
    """Muestra que no deja que las zonas grandes y lisas acaparen la paleta: cada color (en
    celdas Lab de 2 unidades) pesa ~raíz de su área, no su área. Así los colores extra van a
    lo que se ve distinto (detalles, pasos de degradado) y no a partir el fondo en tonos iguales."""
    keys = np.floor(pool_lab / 2).astype(np.int64) @ LEVEL_KEY
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    p = 1.0 / np.sqrt(cnt[inv.ravel()])
    return pool_lab[rng.choice(len(pool_lab), min(len(pool_lab), n), replace=False, p=p / p.sum())]


def merge_close(centers, min_de=3.5):
    """Funde colores que el ojo no distingue (ΔE < 3.5): N colores es un máximo, no una obligación."""
    centers = [c for c in centers.astype(np.float64)]
    merged = True
    while merged and len(centers) > 1:
        merged = False
        for i in range(len(centers)):
            for j in range(i):
                if np.linalg.norm(centers[i] - centers[j]) < min_de:
                    centers[j] = (centers[i] + centers[j]) / 2
                    del centers[i]
                    merged = True
                    break
            if merged:
                break
    return np.array(centers, np.float32)


def fringe_colors(labels, centers, bg_idx, scale):
    """Colores que sólo existen como franja pegada al fondo: una mezcla entre el fondo y otro
    color, o un tono cercano al fondo en una tira fina (halo de antialiasing o de compresión
    JPEG). No son colores del logo: se quitan y sus píxeles van al color más cercano."""
    near_bg = cv2.dilate((labels == bg_idx).astype(np.uint8),
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(3 * scale) + 1,) * 2)).astype(bool)
    bgc = centers[bg_idx].astype(np.float64)
    out = []
    for i in range(len(centers)):
        if i == bg_idx:
            continue
        m = labels == i
        n = m.sum()
        if not n or near_bg[m].mean() < 0.7:
            continue
        c = centers[i].astype(np.float64)
        if np.linalg.norm(c - bgc) < 25:  # parecido al fondo y sólo como franja fina: halo JPEG
            width = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)[m]
            if np.percentile(width, 95) < 2.5 * scale:
                out.append(i)
                continue
        thin = None
        for j in range(len(centers)):
            if j in (i, bg_idx):
                continue
            seg = centers[j].astype(np.float64) - bgc
            t = np.dot(c - bgc, seg) / max(np.dot(seg, seg), 1e-9)
            if 0.05 < t < 0.95 and np.linalg.norm(bgc + t * seg - c) < 8:
                out.append(i)
                break
            # sobreafilado (IA, JPEG): aro fino un poco más allá del color vecino, lejos del fondo
            if 1 < t < 1.6 and np.linalg.norm(c - centers[j]) < 15 and np.linalg.norm(bgc + t * seg - c) < 8:
                if thin is None:
                    thin = np.percentile(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)[m], 95) < 2.5 * scale
                if thin:
                    out.append(i)
                    break
    return out


def posterize(lab_px, valid, k):
    """Niveles uniformes en Lab: contornos limpios en degradados. Busca el paso que da
    como mucho k colores entre los píxeles `valid`; cada píxel va a su nivel (o al color
    más cercano si su nivel no quedó en la paleta) y cada nivel toma su color medio."""
    vals = lab_px[valid].astype(np.float64)
    sample = vals[:: max(1, len(vals) // 300_000)]
    keys = lambda x, step: np.floor(x / step).astype(np.int64) @ LEVEL_KEY
    def visible_levels(step):  # sólo cuentan niveles con área visible (>0,1 %), no celdas que
        _, c = np.unique(keys(sample, step), return_counts=True)  # el degradado roza de refilón
        return int((c >= 0.001 * len(sample)).sum())
    lo, hi = 1.5, 80.0  # bajo ΔE 1.5 los pasos ya no se distinguen: más colores sólo fragmentan
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if visible_levels(mid) > k else (lo, mid)
    uk, inv, cnt = np.unique(keys(vals, hi), return_inverse=True, return_counts=True)
    inv = inv.ravel()
    centers = np.stack([np.bincount(inv, weights=vals[:, i]) / cnt for i in range(3)], 1)
    top = np.sort(np.argsort(-cnt)[:k])
    uk, centers = uk[top], centers[top].astype(np.float32)
    all_keys = keys(lab_px.astype(np.float64), hi)
    pos = np.clip(np.searchsorted(uk, all_keys), 0, len(uk) - 1)
    labels = pos.astype(np.int32)
    miss = uk[pos] != all_keys
    if miss.any():
        labels[miss] = nearest(lab_px[miss], centers)
    # niveles casi idénticos (una zona lisa partida por un umbral) se funden; el umbral es
    # relativo al paso: dos pasos reales de un degradado fino nunca se funden entre sí
    remap = np.arange(len(centers))
    tol = max(2.3, min(4.0, 0.5 * hi))  # bajo ΔE 2.3 (umbral de percepción) siempre se funden
    for i in range(len(centers)):
        for j in range(i):
            if remap[j] == j and np.linalg.norm(centers[i] - centers[j]) < tol:
                remap[i] = j
                break
    return centers, remap[labels]


def edge_mask(lab_px, shape, scale, reach=1.0):
    """Píxeles de borde: salto de color fuerte por píxel ORIGINAL (un degradado cambia
    poco por píxel, el borde de un logo mucho), ampliado a una franja proporcional."""
    h, w = shape
    lab = lab_px.reshape(h, w, 3)
    mag = np.zeros((h, w), np.float32)
    for i in range(3):
        gx = cv2.Sobel(lab[..., i], cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(lab[..., i], cv2.CV_32F, 0, 1, ksize=3) / 8
        mag += gx * gx + gy * gy
    win = 2 * int(round(scale * reach)) + 1
    edge = (np.sqrt(mag) * scale > 10).astype(np.uint8)
    edge = cv2.dilate(edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win)))
    return edge.ravel().astype(bool), win


def edge_aware_labels(lab_px, centers, shape, scale, labels=None, edge=None):
    """Los píxeles de borde (antialiasing) sólo pueden elegir entre los colores que tienen
    cerca en zonas planas: así un borde fondo/logo se parte justo por la mitad de la mezcla
    y no aparecen tiras finas de un tercer color a lo largo del contorno."""
    h, w = shape
    labels = nearest(lab_px, centers) if labels is None else labels.copy()
    if edge is None:
        edge, win = edge_mask(lab_px, shape, scale)
    else:
        edge, win = edge
    if not edge.any():
        return labels
    idx = np.flatnonzero(edge)
    px = lab_px[idx].astype(np.float64)
    best_d = np.full(len(idx), np.inf)
    best_l = labels[idx].copy()
    reach = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * win + 1, 2 * win + 1))
    flat_labels = np.where(edge, -1, labels).reshape(h, w)
    for c in np.unique(labels[~edge]):
        near = cv2.dilate((flat_labels == c).astype(np.uint8), reach).ravel()[idx].astype(bool)
        d = ((px - centers[c]) ** 2).sum(1)
        upd = near & (d < best_d)
        best_d[upd], best_l[upd] = d[upd], c
    labels[idx] = best_l
    return labels


def smooth_labels(labels, valid, sigma, open_px):
    """Fronteras suaves: gana en cada píxel el color con más presencia difuminada.
    Antes, cada color pierde sus partes más finas que open_px (bandas de antialiasing
    y halos JPEG entre dos colores); esos píxeles se los reparten los vecinos."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px)) if open_px > 1 else None
    best = np.full(labels.shape, 1e-3, np.float32)  # sin vecino claro: se queda su color
    out = labels.copy()
    for i in np.unique(labels[valid]):
        m = (labels == i).astype(np.uint8)
        if kernel is not None:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma)
        upd = m > best
        best[upd] = m[upd]
        out[upd] = i
    return out


def vectorize(data, opt=None):
    o = Opts(opt or {})
    t0 = time.time()
    arr, dpi, (src_w, src_h) = load_image(data)
    ai_used = None
    model = o.str("ai", "off")
    if model in ai.MODELS and ai.installed(model):
        if arr.shape[0] * arr.shape[1] <= ai.MAX_PIXELS:
            arr = enhance(arr, model)
            ai_used = model
        else:
            ai_used = "skipped"  # ya es grande: ampliarla no aporta y tardaría mucho
    oh, ow = arr.shape[:2]
    rgb, alpha = np.ascontiguousarray(arr[..., :3]), arr[..., 3]

    # alta fidelidad: conserva texturas y tonos finos (menos limpieza, más niveles, manchas
    # más pequeñas); para degradados complejos e ilustraciones, a costa de un SVG más pesado
    hifi = o.bool("high_fidelity", False)
    denoise = o.int("denoise", 2, 0, 3)
    if hifi:
        denoise = min(denoise, 1)
    level = DENOISE[denoise]
    if level:
        if ow * oh <= 1_600_000:
            rgb = cv2.fastNlMeansDenoisingColored(rgb, None, level, level, 5, 15)
        else:
            rgb = cv2.bilateralFilter(rgb, 7, level * 6, 5)

    palette = parse_palette(o.str("palette", ""))
    max_colors = o.int("max_colors", 0, 0, 256)
    gradients = o.bool("gradients", False) and not palette
    if gradients:
        # en un degradado el color cambia tan despacio que el ruido mínimo desplaza los
        # contornos decenas de píxeles: se alisa fuerte dentro de cada zona, sin cruzar bordes
        rgb = cv2.edgePreservingFilter(rgb, flags=cv2.RECURS_FILTER, sigma_s=15 if hifi else 60,
                                       sigma_r=0.1 if hifi else 0.25)

    # la paleta se aprende sólo de zonas planas: los píxeles de borde (antialiasing,
    # halos JPEG) son mezclas y meterían colores fantasma
    lab0 = rgb_to_lab(rgb)
    k3 = np.ones((3, 3), np.uint8)
    local_range = sum(cv2.dilate(lab0[..., i], k3) - cv2.erode(lab0[..., i], k3) for i in range(3))
    pool = (alpha > 127) & (local_range < 16)
    if pool.sum() < 0.02 * max(1, (alpha > 127).sum()):
        pool = alpha > 127
    # quitar fondo: se detecta ANTES de la paleta y los colores se aprenden sólo del logo
    # (con 8 colores, los 8 son del logo; el fondo no gasta ninguno ni se parte en tonos)
    bg = detect_background(lab0, alpha > 127) if o.bool("remove_background", False) and not palette else None
    if bg is not None:
        not_bg = np.linalg.norm(lab0 - bg[0], axis=2) >= bg[1]
        if (pool & not_bg).sum() >= 50:
            pool &= not_bg
        else:
            bg = None  # la imagen es (casi) sólo fondo: no hay logo que separar
    pool_lab = lab0[pool].astype(np.float32)

    scale = min(4.0, max(1.0, WORK_SIDE / max(ow, oh)))
    if scale > 1:
        size = (round(ow * scale), round(oh * scale))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_CUBIC)
        alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_LINEAR)
    h, w = rgb.shape[:2]
    sigma = max(0.7, 0.45 * scale)
    opaque = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), sigma) > 127

    lab = rgb_to_lab(rgb)
    sharp_lab = lab.reshape(-1, 3)
    if gradients:  # quita la escalera de 8 bits; en float para no volver a cuantizar
        lab = cv2.GaussianBlur(lab, (0, 0), scale * (0.5 if hifi else 1))
    lab = lab.reshape(-1, 3)
    flat_opaque = opaque.ravel()
    if not flat_opaque.any():
        raise ValueError("La imagen es completamente transparente")

    if palette:
        centers = rgb_to_lab(np.array([p[0][:3] for p in palette], np.uint8))
    else:
        if not len(pool_lab):
            raise ValueError("La imagen es completamente transparente")
        rng = np.random.default_rng(0)
        samples = pool_lab[rng.choice(len(pool_lab), min(len(pool_lab), 150_000), replace=False)]
        bg_px = (np.linalg.norm(lab - bg[0], axis=1) < bg[1]) if bg is not None else np.zeros(len(lab), bool)
        if gradients:
            # el desenfoque de degradado ensancha los bordes ~2σ: la zona de borde también
            edges = edge_mask(sharp_lab, (h, w), scale, reach=2.5)
            valid = flat_opaque & ~edges[0] & ~bg_px
            if hifi:  # paleta adaptativa (k-means): sigue de cerca degradados de muchos tonos
                vals = lab[valid].astype(np.float32)
                vals = vals[rng.choice(len(vals), min(len(vals), 80_000), replace=False)]
                k = max(2, min(max_colors or 128, len(np.unique(vals.round(1), axis=0))))
                crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
                _, _, centers = cv2.kmeans(vals, k, None, crit, 1, cv2.KMEANS_PP_CENTERS)
                centers = merge_close(centers, 1.5)
                level_labels = nearest(lab, centers).astype(np.int32)
            else:  # niveles uniformes: contornos limpios y estables
                centers, level_labels = posterize(lab, valid, max_colors or 128)
        elif max_colors:
            samples = weighted_sample(pool_lab, 150_000, rng)
            k = max(2, min(max_colors, len(np.unique(samples.round(1), axis=0))))
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2)
            _, _, centers = cv2.kmeans(samples, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
            centers = merge_close(centers, 1.5 if hifi else 3.5)
        else:
            centers = auto_palette(samples)
        if bg is not None:  # el fondo vuelve como un color propio, aparte de los N del logo
            centers = np.vstack([centers, bg[0][None].astype(np.float32)])
            if gradients:
                level_labels = np.where(bg_px, len(centers) - 1, level_labels)

    if gradients:
        labels = edge_aware_labels(sharp_lab, centers.astype(np.float64), (h, w), scale,
                                   labels=level_labels, edge=edges).reshape(h, w)
    else:
        labels = edge_aware_labels(lab, centers.astype(np.float64), (h, w), scale).reshape(h, w)
        if bg is not None:
            # el halo se mide en píxeles de la imagen original: tras ampliar con IA (×4)
            # un halo de 1 px mide 4 y parecería una forma real
            src_scale = scale * (ai.SCALE if ai_used in ai.MODELS else 1)
            fringe = fringe_colors(labels, centers, len(centers) - 1, src_scale)
            if fringe:  # franjas de mezcla fondo/logo (JPEG): se quitan y se reetiqueta
                centers = np.delete(centers, fringe, 0)
                labels = edge_aware_labels(lab, centers.astype(np.float64), (h, w), scale).reshape(h, w)
    open_px = 1 if gradients else int(round(scale * [0, 0, 0.75, 1.25][denoise])) | 1
    fine = smooth_labels(labels, opaque, max(sigma, open_px / 2), open_px)
    # lejos de los bordes nítidos (dentro de un degradado) las fronteras entre tonos siguen
    # al ruido: ahí se suavizan mucho más; los bordes del logo conservan su precisión
    edges = edge_mask(sharp_lab, (h, w), scale, reach=1.5)[0].reshape(h, w)
    if (~edges & opaque).any() and len(centers) > 2:
        coarse = smooth_labels(labels, opaque, (1.0 if hifi else 2.5) * scale, 1)
        labels = np.where(edges, fine, coarse)
    else:
        labels = fine

    colors = np.concatenate([lab_to_rgb(centers), np.full((len(centers), 1), 255, np.uint8)], 1)
    for i, (src, dst) in enumerate(palette):
        colors[i] = dst if dst else src[:3] + (255,)

    if bg is not None:
        # todos los tonos del fondo (no sólo uno) y, si se pide, también los huecos interiores
        # del mismo color (el interior de una «D» o una «O»)
        bg_set = np.flatnonzero(np.linalg.norm(centers - bg[0], axis=1) < bg[1])
        n, comp = cv2.connectedComponents(np.isin(labels, bg_set).astype(np.uint8), connectivity=4)
        if o.bool("background_holes", True):
            opaque &= comp == 0
        else:
            touching = np.unique(np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]]))
            opaque &= ~np.isin(comp, touching[touching > 0])

    length, opttol, decimals, fit_tol = TOLERANCE.get(o.str("tolerance", "medium"), TOLERANCE["medium"])
    if hifi and fit_tol > TOLERANCE["fine"][3]:  # como mínimo, ajuste fino
        length, opttol, decimals, fit_tol = TOLERANCE["fine"]
    corner_deg, alphamax, corner_gap = CORNERS.get(o.str("corners", "auto"), CORNERS["auto"])
    min_area = o.float("min_area", 2.0, 0.0, 100.0)
    if hifi:
        min_area = min(min_area, 0.5)
    stacked = o.str("stacking", "cutouts") == "stacked"
    curves = o.bool("curves", True)
    visible = opaque & (colors[labels][..., 3] >= 128)
    present = np.unique(labels[visible])
    engine = o.str("engine", "auto")
    if engine == "auto" and len(present) <= POTRACE_MAX_LAYERS:
        paths = sum(cv2.connectedComponents((labels == i).astype(np.uint8) & visible, connectivity=8)[0] - 1
                    for i in present)
        engine = "potrace" if paths <= POTRACE_MAX_PATHS else "vtracer"
    if engine == "potrace":
        shapes = trace_potrace(labels, visible, colors, present, scale, stacked,
                               alphamax if curves else 0.0, opttol, min_area, decimals,
                               fit_tol if o.bool("geometry", True) else None, corner_gap)
    else:
        rgba = colors[labels]
        rgba[~visible] = 0
        cfg = vtracer.Config(
            clustering="color-cluster",
            hierarchical="stacked" if stacked else "cutout",
            mode="spline" if curves else "polygon",
            filter_speckle=max(1, round(math.sqrt(min_area) * scale)),
            color_precision=8,
            layer_difference=1,  # los colores ya son exactos: cada uno es su propia capa
            corner_threshold=corner_deg,
            length_threshold=length,
            splice_threshold=45,
            path_precision=3,
        )
        svg = cfg.convert_pixels(np.ascontiguousarray(rgba).tobytes(), w, h)
        shapes = parse_vtracer_svg(svg, 1 / scale, decimals)

    # vtracer promedia el color de cada región: la paleta se expresa con los colores de salida
    counts = np.bincount(labels[opaque], minlength=len(colors)).astype(np.float64)
    used = sorted({s["c"] for s in shapes})
    if used:
        u = np.array([hex_to_rgba(c)[:3] for c in used], np.float64)
        owner = np.argmin(((colors[:, None, :3] - u[None]) ** 2).sum(2), axis=1)
        share = np.bincount(owner, weights=counts, minlength=len(used)) / max(1, counts.sum())
    else:
        share = []
    pal = sorted(({"c": c, "share": round(float(v), 5)} for c, v in zip(used, share)), key=lambda p: -p["share"])
    if (src_w, src_h) != (ow, oh):  # se procesó reducida: el vector conserva el tamaño original
        fx, fy = src_w / ow, src_h / oh
        for sh in shapes:
            sh["d"] = format_d([[(c[0], *[v * (fx if i % 2 == 0 else fy) for i, v in enumerate(c[1:])])
                                 for c in sub] for sub in parse_d(sh["d"])], decimals)
        ow, oh = src_w, src_h
    return {
        "ai": ai_used,
        "width": ow, "height": oh, "dpi": dpi, "shapes": shapes,
        "palette": pal,
        "seconds": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------- trazados

def trace_potrace(labels, visible, colors, present, scale, stacked, alphamax, opttol, min_area, decimals,
                  fit_tol=None, corner_gap=0.0):
    """Potrace por color: rectas exactas y esquinas nítidas. Trabaja a TRACE_SCALE× la imagen
    original (máscaras reducidas con promedio de área: conservan la posición sub-píxel).
    Apilado: cada capa incluye todas las de encima, así no quedan rendijas entre colores."""
    h, w = labels.shape
    f = min(1.0, TRACE_SCALE / scale)
    size = (max(1, round(w * f)), max(1, round(h * f)))
    k = 1 / (scale * f)  # px de trazado -> px originales
    counts = np.bincount(labels[visible], minlength=len(colors))
    order = sorted(present, key=lambda c: -counts[c])  # el área mayor queda abajo
    rank = np.full(len(colors), -1)
    rank[order] = np.arange(len(order))
    r_map = np.where(visible, rank[labels], -1)
    turd = max(0, int(min_area * (scale * f) ** 2))
    if fit_tol:
        return _trace_fitted(r_map, order, colors, size, k, turd, stacked, alphamax, opttol, decimals,
                             fit_tol, corner_gap)
    shapes = []
    for r, c in enumerate(order):
        mask = (r_map >= r) if stacked else (r_map == r)
        m = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.5
        if not m.any():
            continue
        path = potrace.Bitmap(~m).trace(turdsize=turd, alphamax=alphamax, opticurve=True,
                                        opttolerance=opttol)
        subs = []
        for curve in path:
            p = curve.start_point
            sub = [("M", p.x * k, p.y * k)]
            for seg in curve.segments:
                if seg.is_corner:
                    sub += [("L", seg.c.x * k, seg.c.y * k), ("L", seg.end_point.x * k, seg.end_point.y * k)]
                else:
                    sub.append(("C", seg.c1.x * k, seg.c1.y * k, seg.c2.x * k, seg.c2.y * k,
                                seg.end_point.x * k, seg.end_point.y * k))
            sub.append(("Z",))
            subs.append(sub)
        if subs:
            shapes.append({"c": rgb_to_hex(colors[c]), "d": format_d(subs, decimals)})
    return shapes


def _trace_fitted(r_map, order, colors, size, k, turd, stacked, alphamax, opttol, decimals, fit_tol, gap):
    """Geometric fitting. Each layer "rank ≥ r" is traced and fitted ONCE; a cutout is
    its contour minus the next layer's (the same curves backward as a hole), so two
    neighboring colors share exactly the same edge: no seams or misalignment."""
    outlines = []
    for r in range(len(order)):
        m = cv2.resize((r_map >= r).astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.5
        subs = []
        if m.any():
            for curve in potrace.Bitmap(~m).trace(turdsize=turd, alphamax=alphamax, opticurve=True,
                                                  opttolerance=opttol):
                pts, corners = fitting.sample_potrace(curve, k)
                if len(pts) >= 3:
                    subs.append(fitting.refine_loop(pts, corners, fit_tol, gap))
        outlines.append(subs)
    shapes = []
    for r, c in enumerate(order):
        subs = outlines[r]
        if not stacked and r + 1 < len(order):
            subs = subs + [fitting.reverse_ops(s) for s in outlines[r + 1]]
        if outlines[r] and (stacked or (r_map == r).sum() * (size[0] / r_map.shape[1]) ** 2 >= max(turd, 1)):
            shapes.append({"c": rgb_to_hex(colors[c]), "d": format_d(subs, decimals)})
    return shapes


PATH_RE = re.compile(r'<path d="([^"]*)" fill="(#[0-9A-Fa-f]{6})"(?: transform="translate\(([-\d.]+),([-\d.]+)\)")?')
TOKEN_RE = re.compile(r"[MmLlCcZz]|-?(?:\d+\.?\d*|\.\d+)(?:[eE]-?\d+)?")


def parse_d(d):
    """Path SVG (M/L/C/Z, absolutos o relativos) -> lista de subtrazados con comandos absolutos."""
    toks = TOKEN_RE.findall(d)
    subs, cur, cmd, i = [], None, None, 0
    x = y = sx = sy = 0.0
    while i < len(toks):
        if toks[i].isalpha():
            cmd = toks[i]
            i += 1
            if cmd in "Zz":
                if cur:
                    cur.append(("Z",))
                x, y = sx, sy
                continue
        n = {"M": 2, "L": 2, "C": 6}[cmd.upper()]
        v = [float(t) for t in toks[i:i + n]]
        i += n
        if cmd.islower():
            v = [c + (x if k % 2 == 0 else y) for k, c in enumerate(v)]
        if cmd in "Mm":
            cur = [("M", v[0], v[1])]
            subs.append(cur)
            sx, sy = v[0], v[1]
            cmd = "l" if cmd == "m" else "L"  # pares implícitos tras M son líneas
        elif cmd in "Ll":
            cur.append(("L", v[0], v[1]))
        else:
            cur.append(("C", *v))
        x, y = v[-2], v[-1]
    return subs


def format_d(subs, decimals=2):
    f = lambda n: ("%.*f" % (decimals, n)).rstrip("0").rstrip(".") or "0"
    return " ".join(c[0] + " ".join(f(n) for n in c[1:]) if len(c) > 1 else c[0] for s in subs for c in s)


def parse_vtracer_svg(svg, k, decimals):
    shapes = []
    for d, fill, tx, ty in PATH_RE.findall(svg):
        tx, ty = float(tx or 0), float(ty or 0)
        subs = [[(c[0], *[(n + (tx if j % 2 == 0 else ty)) * k for j, n in enumerate(c[1:])]) for c in s]
                for s in parse_d(d)]
        if subs:
            shapes.append({"c": fill.lower(), "d": format_d(subs, decimals)})
    return shapes


# ---------------------------------------------------------------- opciones de salida

class Opts:
    """Lee opciones de un dict (JSON) o de una query (strings) con tipos y límites."""

    def __init__(self, d):
        self.d = {k: (v[0] if isinstance(v, list) else v) for k, v in d.items()}

    def str(self, k, default):
        v = self.d.get(k)
        return default if v in (None, "") else str(v)

    def float(self, k, default, lo=-1e12, hi=1e12):
        v = self.d.get(k)
        if v in (None, ""):
            return default
        return min(hi, max(lo, float(v)))

    def int(self, k, default, lo, hi):
        return int(self.float(k, default, lo, hi))

    def bool(self, k, default):
        v = self.d.get(k)
        if v in (None, ""):
            return default
        return v is True or str(v).lower() in ("1", "true", "on", "yes")


UNIT_PER_INCH = {"in": 1, "cm": 2.54, "mm": 25.4, "pt": 72}


def layout(o, iw, ih, dpi):
    """Tamaño de salida (en la unidad elegida) y transformación imagen -> caja."""
    unit = o.str("unit", "none")
    in_dpi = o.float("input_dpi", dpi or 72, 1)
    per_px = UNIT_PER_INCH[unit] / in_dpi if unit in UNIT_PER_INCH else 1.0  # unidades por px de imagen
    scale = o.float("scale", 0, 0, 1000)
    W, H = o.float("width", 0, 0), o.float("height", 0, 0)
    if scale:
        W, H = iw * scale * per_px, ih * scale * per_px
    elif W and not H:
        H = W * ih / iw
    elif H and not W:
        W = H * iw / ih
    elif not (W and H):
        W, H = iw * per_px, ih * per_px
    aspect = o.str("aspect", "preserve_inset")
    sx, sy = W / iw, H / ih
    if aspect != "stretch":
        sx = sy = (min if aspect == "preserve_inset" else max)(sx, sy)
    ax, ay = o.float("align_x", 0.5, 0, 1), o.float("align_y", 0.5, 0, 1)
    return {"unit": unit, "W": W, "H": H, "sx": sx, "sy": sy,
            "ox": (W - iw * sx) * ax, "oy": (H - ih * sy) * ay, "aspect": aspect, "ax": ax, "ay": ay,
            "per_px": per_px, "in_dpi": in_dpi}


def visible_shapes(shapes):
    # el documento puede venir del cliente: sólo colores y trazados válidos llegan al archivo
    return [s for s in shapes if isinstance(s, dict) and not s.get("hidden")
            and HEX_RE.fullmatch(str(s.get("c", ""))) and SAFE_D_RE.fullmatch(str(s.get("d", "")))]


def render_svg(doc, o):
    iw, ih = doc["width"], doc["height"]
    L = layout(o, iw, ih, doc.get("dpi"))
    adobe = o.bool("adobe", False)
    version = "svg_1_1" if adobe else o.str("svg_version", "svg_1_1")
    head = {"svg_1_0": 'version="1.0"', "svg_1_1": 'version="1.1"',
            "svg_tiny_1_2": 'version="1.2" baseProfile="tiny"'}.get(version, 'version="1.1"')
    attrs = [f'xmlns="http://www.w3.org/2000/svg" {head}', f'viewBox="0 0 {iw} {ih}"']
    sized = any(o.d.get(k) for k in ("width", "height", "scale"))
    if o.bool("fixed_size", False) or adobe or L["unit"] != "none" or sized:
        u = "" if L["unit"] in ("none", "px") else L["unit"]
        attrs.append(f'width="{L["W"]:.6g}{u}" height="{L["H"]:.6g}{u}"')
    if L["aspect"] == "stretch":
        attrs.append('preserveAspectRatio="none"')
    else:
        pos = lambda a: "Min" if a < 0.34 else "Max" if a > 0.66 else "Mid"
        attrs.append(f'preserveAspectRatio="x{pos(L["ax"])}Y{pos(L["ay"])} '
                     f'{"meet" if L["aspect"] == "preserve_inset" else "slice"}"')
    if o.bool("aliased", False):
        attrs.append('shape-rendering="crispEdges"')

    nse = "" if adobe else ' vector-effect="non-scaling-stroke"'
    style = o.str("draw_style", "fill_shapes")
    preview = o.bool("preview", False)
    shapes = visible_shapes(doc["shapes"])
    idx = {id(s): i for i, s in enumerate(doc["shapes"])}

    def path(s, extra=""):
        di = f' data-i="{idx[id(s)]}"' if preview else ""
        return f'<path{di} d="{s["d"]}"{extra}/>'

    body = []
    if style == "fill_shapes":
        if o.bool("gap_filler", True):
            gw = o.float("gap_width", 2.0, 0, 5)
            ns = nse if o.bool("gap_non_scaling", True) else ""
            body.append(f'<g fill="none" stroke-width="{gw:g}" stroke-linejoin="round">'
                        + "".join(path(s, f' stroke="{s["c"]}"{ns}') for s in shapes) + "</g>")
        if o.str("group_by", "none") == "color":
            for c in dict.fromkeys(s["c"] for s in shapes):
                body.append(f'<g fill="{c}">' + "".join(path(s) for s in shapes if s["c"] == c) + "</g>")
        else:
            body += [path(s, f' fill="{s["c"]}"') for s in shapes]
    else:
        sw = o.float("stroke_width", 1.0, 0, 5)
        ns = nse if o.bool("stroke_non_scaling", True) else ""
        over = o.bool("stroke_override", style == "stroke_edges")
        oc = o.str("stroke_color", "#000000")
        oc = oc if HEX_RE.fullmatch(oc) else "#000000"
        body.append(f'<g fill="none" stroke-width="{sw:g}" stroke-linejoin="round">'
                    + "".join(path(s, f' stroke="{oc if over else s["c"]}"{ns}') for s in shapes) + "</g>")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<svg {" ".join(attrs)}>\n' + "\n".join(body) + "\n</svg>\n"


def paint_ops(doc, o, kind):
    """Operadores comunes a PDF y PostScript. Devuelve (ancho_pt, alto_pt, cuerpo)."""
    iw, ih = doc["width"], doc["height"]
    L = layout(o, iw, ih, doc.get("dpi"))
    k = 72 / UNIT_PER_INCH[L["unit"]] if L["unit"] in UNIT_PER_INCH else 72 / L["in_dpi"]  # unidad -> pt
    Wp, Hp = L["W"] * k, L["H"] * k
    m = (L["sx"] * k, 0, 0, -L["sy"] * k, L["ox"] * k, Hp - L["oy"] * k)
    f = lambda n: ("%.3f" % n).rstrip("0").rstrip(".")
    pdf = kind == "pdf"
    op = {"M": "m", "L": "l", "C": "c", "Z": "h"} if pdf else {"M": "M", "L": "L", "C": "C", "Z": "Z"}
    out = [("%s %s %s %s re W n" if pdf else "%s %s %s %s rectclip") % (0, 0, f(Wp), f(Hp))]
    out.append(("%s cm" if pdf else "[%s] concat") % " ".join(f(v) for v in m))
    style = o.str("draw_style", "fill_shapes")
    gap = style == "fill_shapes" and o.bool("gap_filler", True)
    gw = o.float("gap_width", 2.0, 0, 5)
    sw = o.float("stroke_width", 1.0, 0, 5)
    over = o.bool("stroke_override", style == "stroke_edges")
    oc = hex_to_rgba(o.str("stroke_color", "#000000"))
    out.append("1 j" if pdf else "1 setlinejoin")
    for s in visible_shapes(doc["shapes"]):
        rgb = hex_to_rgba(s["c"])[:3]
        col = " ".join(f(c / 255) for c in rgb)
        geo = " ".join(" ".join(f(n) for n in c[1:]) + " " + op[c[0]] for sub in parse_d(s["d"]) for c in sub)
        if style == "fill_shapes":
            if pdf:
                out.append(f"{col} rg " + (f"{col} RG {f(gw)} w {geo} B" if gap else f"{geo} f"))
            else:
                out.append(f"{col} RGB N {geo} " + (f"gsave F grestore {f(gw)} W S" if gap else "F"))
        else:
            sc = " ".join(f(c / 255) for c in (oc[:3] if over else rgb))
            out.append(f"{sc} RG {f(sw)} w {geo} S" if pdf else f"{sc} RGB N {geo} {f(sw)} W S")
    return Wp, Hp, "\n".join(out)


def render_pdf(doc, o):
    Wp, Hp, body = paint_ops(doc, o, "pdf")
    stream = zlib.compress(("q\n" + body + "\nQ\n").encode())
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {Wp:.3f} {Hp:.3f}] /Contents 4 0 R >>".encode(),
        f"<< /Length {len(stream)} /Filter /FlateDecode >>\nstream\n".encode() + stream + b"\nendstream",
    ]
    out, offs = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"), []
    for i, ob in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n".encode() + ob + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o_:010d} 00000 n \n".encode() for o_ in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def render_eps(doc, o):
    Wp, Hp, body = paint_ops(doc, o, "eps")
    return (f"%!PS-Adobe-3.0 EPSF-3.0\n%%Creator: Vectorizador\n%%BoundingBox: 0 0 {math.ceil(Wp)} {math.ceil(Hp)}\n"
            f"%%HiResBoundingBox: 0 0 {Wp:.3f} {Hp:.3f}\n%%EndComments\n"
            "/M {moveto} bind def /L {lineto} bind def /C {curveto} bind def /Z {closepath} bind def\n"
            "/N {newpath} bind def /F {fill} bind def /S {stroke} bind def /W {setlinewidth} bind def\n"
            "/RG {setrgbcolor} bind def /RGB {setrgbcolor} bind def\n"
            f"gsave\n{body}\ngrestore\nshowpage\n%%EOF\n").encode()


DXF_UNITS = {"in": 1, "mm": 4, "cm": 5}


def render_dxf(doc_, o):
    iw, ih = doc_["width"], doc_["height"]
    L = layout(o, iw, ih, doc_.get("dpi"))
    level = o.str("dxf_level", "lines_and_arcs")  # sin arcos detectados: lines_and_arcs == lines_only
    dxf = ezdxf.new("R2007")
    dxf.header["$INSUNITS"] = DXF_UNITS.get(L["unit"], 0)
    msp = dxf.modelspace()
    tx = lambda x, y: (L["ox"] + x * L["sx"], L["H"] - (L["oy"] + y * L["sy"]))
    style = o.str("draw_style", "fill_shapes")
    over = o.bool("stroke_override", style == "stroke_edges")
    oc = hex_to_rgba(o.str("stroke_color", "#000000"))[:3]
    tol = max(L["W"], L["H"]) / 4000
    for s in visible_shapes(doc_["shapes"]):
        paths = []
        for sub in parse_d(s["d"]):
            p = ezdxf.path.Path(tx(*sub[0][1:3]))
            for c in sub[1:]:
                if c[0] == "L":
                    p.line_to(tx(c[1], c[2]))
                elif c[0] == "C":
                    p.curve4_to(tx(c[5], c[6]), tx(c[1], c[2]), tx(c[3], c[4]))
                else:
                    p.close()
            paths.append(p)
        rgb = hex_to_rgba(s["c"])[:3]
        attribs = {"true_color": ezdxf.colors.rgb2int(oc if over and style != "fill_shapes" else rgb)}
        if style == "fill_shapes":
            for hatch in ezdxf.path.render_hatches(msp, paths, edge_path=level == "lines_arcs_and_splines",
                                                   distance=tol, dxfattribs=attribs):
                hatch.set_solid_fill(rgb=rgb)
        elif level == "lines_arcs_and_splines":
            ezdxf.path.render_splines_and_polylines(msp, paths, dxfattribs=attribs)
        else:
            ezdxf.path.render_lwpolylines(msp, paths, distance=tol, dxfattribs=attribs)
    buf = io.StringIO()
    dxf.write(buf)
    return buf.getvalue().encode()


RENDERERS = {
    "svg": (render_svg, "image/svg+xml"),
    "pdf": (render_pdf, "application/pdf"),
    "eps": (render_eps, "application/postscript"),
    "dxf": (render_dxf, "image/vnd.dxf"),
}


def render(doc, fmt, options):
    fn, ctype = RENDERERS[fmt]
    doc = {**doc, "width": float(doc["width"]), "height": float(doc["height"])}
    if not (0 < doc["width"] < 1e6 and 0 < doc["height"] < 1e6):
        raise ValueError("Tamaño de documento no válido")
    doc["width"], doc["height"] = (int(v) if v.is_integer() else v for v in (doc["width"], doc["height"]))
    out = fn(doc, Opts(options))
    return (out.encode() if isinstance(out, str) else out), ctype


# ---------------------------------------------------------------- servidor HTTP

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8765"))
# trabajos de vectorizado a la vez: cada uno usa ~1 núcleo y hasta ~1 GB; el resto espera
_jobs = threading.BoundedSemaphore(int(os.environ.get("MAX_JOBS") or max(1, min(4, os.cpu_count() or 1))))
QUEUE_WAIT = 120  # s que una petición espera turno antes de responder «ocupado»
log = logging.getLogger("vectorizador")


def csp():
    """Sin recursos externos: la interfaz sólo habla con este servidor. La app de escritorio
    necesita 'unsafe-eval': pywebview crea su puente con JavaScript (window.pywebview.api)
    mediante new Function, y sin él no hay diálogo nativo para guardar."""
    script = "'self' 'unsafe-inline'" + (" 'unsafe-eval'" if os.environ.get("VECTORIZADOR_DESKTOP") == "1" else "")
    return (f"default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            f"script-src {script}; frame-ancestors 'self' https://huggingface.co")


class Handler(BaseHTTPRequestHandler):
    server_version = f"Vectorizador/{__version__}"
    timeout = 60  # conexiones lentas o colgadas no retienen un hilo para siempre

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/ai":
            return self._json(200, ai.status())
        if path == "/health":
            return self._json(200, {"ok": True, "version": __version__,
                                    "desktop": os.environ.get("VECTORIZADOR_DESKTOP") == "1"})
        if path != "/":
            return self._json(404, {"error": "No encontrado"})
        self._send(200, "text/html; charset=utf-8", INDEX.read_bytes())

    def do_POST(self):
        try:
            self._post()
        except BrokenPipeError:
            pass  # el cliente cerró la conexión
        except Exception:  # noqa: BLE001 — nunca se corta la conexión sin respuesta
            log.exception("Error inesperado en %s", self.path)
            self._json(500, {"error": "Error interno del servidor"})

    def _post(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if url.path in ("/ai/install", "/ai/remove"):
            # cabecera propia: otra web no puede lanzar descargas con un POST simple
            if self.headers.get("X-Vectorizador") != "1":
                return self._json(403, {"error": "Falta la cabecera X-Vectorizador"})
            try:
                model = (q.get("model") or [""])[0]
                ai.install(model) if url.path == "/ai/install" else ai.remove(model)
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            return self._json(200, ai.status())
        if url.path not in ("/vectorize", "/render"):
            return self._json(404, {"error": "No encontrado"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if not 0 < n <= MAX_BYTES:
            return self._json(413, {"error": "Archivo vacío o mayor de 25 MB"})
        body = self.rfile.read(n)
        fmt = (q.get("format") or [""])[0]
        if fmt and fmt not in RENDERERS:
            return self._json(400, {"error": f"Formato no soportado: {fmt}"})
        if not _jobs.acquire(timeout=QUEUE_WAIT):
            return self._json(503, {"error": "El servidor está ocupado; inténtalo en unos segundos"})
        try:
            if url.path == "/vectorize":
                doc = vectorize(body, q)
                if not fmt:
                    return self._json(200, doc)
                return self._send(200, *reversed(render(doc, fmt, q)))
            req = json.loads(body)
            if not isinstance(req, dict) or not isinstance(req.get("shapes"), list):
                raise ValueError("El documento debe ser un objeto con «shapes»")
            opts = req.get("options") if isinstance(req.get("options"), dict) else {}
            return self._send(200, *reversed(render(req, fmt or "svg", opts)))
        except (ValueError, OSError, KeyError, TypeError) as e:
            return self._json(400, {"error": f"No se pudo procesar: {e}"})
        finally:
            _jobs.release()

    def _json(self, code, obj):
        self._send(code, "application/json", json.dumps(obj).encode())

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if ctype.startswith("text/html"):
            # sin recursos externos: la interfaz sólo habla con este servidor
            self.send_header("Content-Security-Policy", csp())
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        log.debug("%s " + fmt, self.address_string(), *args)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128  # el valor por defecto (5) hace que Windows descarte conexiones en ráfagas


def make_server(host=HOST, port=PORT):
    return Server((host, port), Handler)


def main():
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
    srv = make_server()
    log.info("Vectorizador %s en http://%s:%d", __version__, *srv.server_address[:2])
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
