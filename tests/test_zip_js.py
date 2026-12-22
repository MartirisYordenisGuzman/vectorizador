"""El ZIP de «Todas las pestañas» se arma en el navegador: se ejecuta ese mismo código con Node
y se abre con lectores independientes (zipfile de Python y, si está, unzip)."""
import io
import re
import shutil
import subprocess
import zipfile

import pytest

from conftest import ROOT

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="necesita Node para ejecutar el JS")


def test_browser_zip_opens_everywhere(tmp_path):
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    js = re.search(r"\nconst CRC = .*?\n}\n", html, re.S).group(0)  # CRC, crc32 y makeZip
    script = js + """
const files = [
  { name: "logo.svg", data: new TextEncoder().encode("<svg xmlns='http://www.w3.org/2000/svg'/>") },
  { name: "logo (2).svg", data: new TextEncoder().encode("x".repeat(70000)) },
  { name: "año ñandú.pdf", data: Uint8Array.from({ length: 3000 }, (_, i) => (i * 7) & 255) },
];
makeZip(files).arrayBuffer().then(b => process.stdout.write(Buffer.from(b)));
"""
    out = subprocess.run(["node", "-e", script], capture_output=True, check=True).stdout
    z = zipfile.ZipFile(io.BytesIO(out))
    assert z.testzip() is None  # todos los CRC correctos
    assert z.namelist() == ["logo.svg", "logo (2).svg", "año ñandú.pdf"]
    assert z.read("logo (2).svg") == b"x" * 70000
    assert z.read("año ñandú.pdf") == bytes((i * 7) & 255 for i in range(3000))
    if shutil.which("unzip"):
        (tmp_path / "a.zip").write_bytes(out)
        assert subprocess.run(["unzip", "-t", str(tmp_path / "a.zip")], capture_output=True).returncode == 0
