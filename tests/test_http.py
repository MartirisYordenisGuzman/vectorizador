"""Servidor HTTP: rutas, límites, errores y cabeceras."""
import json
import threading
import urllib.error
import urllib.request

import pytest

import server


@pytest.fixture(scope="module")
def base():
    srv = server.make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def call(url, body=None, headers=None):
    req = urllib.request.Request(url, data=body, headers=headers or {}, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_index_and_health(base):
    code, headers, body = call(base + "/")
    assert code == 200 and b"<html" in body.lower()
    assert "Content-Security-Policy" in headers and headers["X-Content-Type-Options"] == "nosniff"
    code, _, body = call(base + "/health")
    assert code == 200 and json.loads(body)["version"] == server.__version__
    assert call(base + "/nada")[0] == 404


def test_vectorize_json_and_file(base, logo):
    code, _, body = call(base + "/vectorize", logo)
    doc = json.loads(body)
    assert code == 200 and doc["shapes"] and doc["palette"]
    code, headers, svg = call(base + "/vectorize?format=svg", logo)
    assert code == 200 and headers["Content-Type"] == "image/svg+xml" and svg.startswith(b"<?xml")
    code, headers, pdf = call(base + "/render?format=pdf", json.dumps({**doc, "options": {}}).encode())
    assert code == 200 and pdf.startswith(b"%PDF")


@pytest.mark.parametrize("path,body,code", [
    ("/vectorize", b"", 413),
    ("/vectorize", b"garbage", 400),
    ("/vectorize?format=exe", b"x", 400),
    ("/vectorize?max_colors=abc", None, 400),
    ("/render", b"[]", 400),
    ("/render", b"{", 400),
    ("/render", b'{"shapes": "x"}', 400),
    ("/otra", b"x", 404),
])
def test_errors_are_json(base, logo, path, body, code):
    got, headers, out = call(base + path, logo if body is None else body)
    assert got == code and headers["Content-Type"] == "application/json" and "error" in json.loads(out)


def test_ai_endpoints_need_header(base):
    assert call(base + "/ai/install?model=light", b"")[0] == 403
    code, _, body = call(base + "/ai/install?model=nope", b"", {"X-Vectorizador": "1"})
    assert code == 400
    status = json.loads(call(base + "/ai")[2])
    assert set(status["models"]) <= {"light", "full"} and "readonly" in status


def test_concurrent_requests(base, logo):
    results = []
    threads = [threading.Thread(target=lambda: results.append(call(base + "/vectorize", logo)[0])) for _ in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results == [200] * 12


def test_csp_allows_eval_only_on_desktop(monkeypatch):
    assert "unsafe-eval" not in server.csp()
    monkeypatch.setenv("VECTORIZADOR_DESKTOP", "1")
    assert "'unsafe-eval'" in server.csp()  # pywebview crea window.pywebview.api con new Function
