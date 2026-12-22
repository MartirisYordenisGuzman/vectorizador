"""Desktop app (Mac/Windows): the same engine and interface in a native window.

The server listens only on 127.0.0.1, on a free port, and stops when the window closes.
AI models are stored in the user's data folder: the app bundle is read-only.
"""
import base64
import os
import sys
import threading
from pathlib import Path


def data_dir():
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    path = base / "Vectorizador"
    path.mkdir(parents=True, exist_ok=True)
    return path


class Api:
    """Exposed to the page as window.pywebview.api: native «Save as» for exports."""

    _window = None  # private: pywebview does not expose names starting with _

    def save(self, filename, data_b64):
        import webview
        name = Path(str(filename)).name or "vector"  # only a file name, never a path from the page
        result = self._window.create_file_dialog(webview.FileDialog.SAVE, save_filename=name)
        if not result:
            return None
        path = Path(result if isinstance(result, str) else result[0])
        path.write_bytes(base64.b64decode(data_b64))
        return str(path)


def main():
    os.environ.setdefault("VECTORIZADOR_DATA", str(data_dir()))  # before importing ai
    os.environ["VECTORIZADOR_DESKTOP"] = "1"  # CSP that lets pywebview build its JS bridge
    import webview

    import server

    srv = server.make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    api = Api()
    api._window = webview.create_window("Vectorizador", f"http://127.0.0.1:{srv.server_address[1]}/", js_api=api,
                                       width=1280, height=820, min_size=(900, 600))
    webview.start()
    srv.shutdown()


if __name__ == "__main__":
    main()
