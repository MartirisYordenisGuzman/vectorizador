# PyInstaller: app de escritorio (Mac .app / Windows carpeta con .exe).
#   pyinstaller packaging/vectorizador.spec --noconfirm
import sys
from pathlib import Path

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT))
from server import __version__  # noqa: E402

a = Analysis(
    [str(ROOT / "desktop.py")],
    pathex=[str(ROOT)],
    datas=[(str(ROOT / n), ".") for n in ("index.html", "LICENSE", "THIRD_PARTY_NOTICES.md")],
    hiddenimports=["server", "ai", "fitting", "potrace", "certifi"],
    excludes=["tkinter", "pytest", "matplotlib"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="Vectorizador",
    console=False,
    icon=str(ROOT / "packaging" / ("icon.ico" if sys.platform == "win32" else "icon.icns")),
    version=None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Vectorizador")

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Vectorizador.app",
        icon=str(ROOT / "packaging" / "icon.icns"),
        bundle_identifier="dev.martiris.vectorizador",
        version=__version__,
        info_plist={
            "CFBundleShortVersionString": __version__,
            "CFBundleVersion": __version__,
            "LSMinimumSystemVersion": "13.0",
            "NSHighResolutionCapable": True,
            "LSApplicationCategoryType": "public.app-category.graphics-design",
            "NSHumanReadableCopyright": "GPL-3.0",
        },
    )
