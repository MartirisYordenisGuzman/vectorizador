"""Optional AI enhancement: Real-ESRGAN (ncnn + Vulkan, uses the Mac's GPU).

Nothing is downloaded or run until the user asks: each model is installed from the
interface, and only works on the images it is turned on for. The download is the
official Real-ESRGAN release (xinntao/Real-ESRGAN v0.2.5.0) and its SHA-256 is verified;
only the binary and the files of the chosen model are extracted.
"""
import hashlib
import os
import shutil
import ssl
import sys
import subprocess
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path

# the app bundle is read-only: the desktop app points this at the user's data folder
DIR = Path(os.environ.get("VECTORIZADOR_DATA") or Path(__file__).parent) / "modelos_ia"
_RELEASE = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-"
# platform -> (zip, SHA-256 of the official zip, MB, files to extract besides the models)
_PLATFORMS = {
    "darwin": ("macos.zip", "e0ad05580abfeb25f8d8fb55aaf7bedf552c375b5b4d9bd3c8d59764d2cc333a", 51.8,
               ["realesrgan-ncnn-vulkan"]),
    "win32": ("windows.zip", "abc02804e17982a3be33675e4d471e91ea374e65b70167abc09e31acb412802d", 45.5,
              ["realesrgan-ncnn-vulkan.exe", "vcomp140.dll"]),
    "linux": ("ubuntu.zip", "e5aa6eb131234b87c0c51f82b89390f5e3e642b7b70f2b9bbe95b6a285a40c96", 46.9,
              ["realesrgan-ncnn-vulkan"]),
}
_zip, SHA256, DOWNLOAD_MB, _EXTRA = _PLATFORMS.get(sys.platform, _PLATFORMS["linux"])
URL = _RELEASE + _zip
BIN = DIR / _EXTRA[0]
MODELS = {  # id -> (ncnn name, description)
    "light": ("realesr-animevideov3-x4", "Rápido, ideal para logos de colores planos"),
    "full": ("realesrgan-x4plus", "Más detalle en fotos e imágenes complejas"),
}
# web version: models come preinstalled in the image and nobody can download or remove them
READONLY = os.environ.get("VECTORIZADOR_WEB") == "1"
if os.environ.get("VECTORIZADOR_AI_MODELS"):
    MODELS = {m: v for m, v in MODELS.items() if m in os.environ["VECTORIZADOR_AI_MODELS"].split(",")}
SCALE = 4
MAX_PIXELS = 786_432  # beyond this (~890×890) ×4 exceeds the work cap: there's no gain

_lock = threading.Lock()
_job = {"model": None, "status": "idle", "progress": 0.0, "error": None}


def _files(model):
    name = MODELS[model][0]
    return [DIR / "models" / f"{name}.param", DIR / "models" / f"{name}.bin"]


def installed(model):
    return BIN.exists() and all(f.exists() for f in _files(model))


def status():
    with _lock:
        job = dict(_job)
    return {
        "models": {m: {"installed": installed(m), "description": d,
                       "size_mb": round(sum(f.stat().st_size for f in _files(m) if f.exists()) / 1e6, 1)}
                   for m, (_, d) in MODELS.items()},
        "engine_mb": round(BIN.stat().st_size / 1e6, 1) if BIN.exists() else 0,
        "download_mb": DOWNLOAD_MB,
        "job": job,
        "readonly": READONLY,
    }


def install(model):
    if READONLY:
        raise ValueError("En la versión web los modelos vienen instalados")
    if model not in MODELS:
        raise ValueError(f"Modelo desconocido: {model}")
    with _lock:
        if _job["status"] == "downloading":
            raise ValueError("Ya hay una descarga en curso")
        _job.update(model=model, status="downloading", progress=0.0, error=None)
    threading.Thread(target=_install, args=(model,), daemon=True).start()


def _tls():
    """La app empaquetada no ve los certificados del sistema: usa los de certifi si está."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def _install(model):
    try:
        DIR.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DIR) as tmp:
            zpath = Path(tmp) / "esrgan.zip"
            h = hashlib.sha256()
            with urllib.request.urlopen(URL, timeout=60, context=_tls()) as r, open(zpath, "wb") as out:
                total = int(r.headers.get("Content-Length") or DOWNLOAD_MB * 1e6)
                done = 0
                while chunk := r.read(1 << 16):
                    out.write(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    with _lock:
                        _job["progress"] = min(0.99, done / total)
            if h.hexdigest() != SHA256:
                raise ValueError("La descarga no coincide con la versión oficial (SHA-256)")
            name = MODELS[model][0]
            wanted = {*_EXTRA, f"models/{name}.param", f"models/{name}.bin"}
            with zipfile.ZipFile(zpath) as z:  # only known names: never paths from the zip
                for member in wanted:
                    dest = DIR / member
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(member) as src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            BIN.chmod(0o755)
        with _lock:
            _job.update(status="done", progress=1.0)
    except Exception as e:  # noqa: BLE001 — se informa a la interfaz
        with _lock:
            _job.update(status="error", error=str(e))


def remove(model):
    if READONLY:
        raise ValueError("En la versión web los modelos vienen instalados")
    if model not in MODELS:
        raise ValueError(f"Modelo desconocido: {model}")
    for f in _files(model):
        f.unlink(missing_ok=True)
    if not any(installed(m) for m in MODELS):  # without models the engine is no longer needed
        shutil.rmtree(DIR, ignore_errors=True)


def upscale(png_bytes, model):
    """PNG (RGB) -> PNG ×4 enhanced. Only runs here: no resident process remains."""
    if not installed(model):
        raise ValueError("El modelo de IA no está descargado")
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.png", Path(tmp) / "out.png"
        src.write_bytes(png_bytes)
        subprocess.run([str(BIN), "-i", str(src), "-o", str(dst), "-n", MODELS[model][0],
                        "-s", str(SCALE), "-m", str(DIR / "models")],
                       check=True, capture_output=True, timeout=300,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # no console on Windows
        return dst.read_bytes()
