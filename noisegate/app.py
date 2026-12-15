"""Local page: pick a WAV or MP3 file, pick a folder, write a cleaned copy."""

from __future__ import annotations

import json
import secrets
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from noisegate.denoise import DenoiseError, denoise_file

CHOOSE_FILE = "Datei wählen"
CHOOSE_FOLDER = "Zielordner"
START = "Start"
TITLE = "Rauschreduzierung"
NEED_FILE = "Bitte eine Datei wählen."
NEED_FOLDER = "Bitte einen Zielordner wählen."
WAIT = "Bitte warten…"
UNCHANGED = "Originaldatei bleibt unverändert."
NO_AUDIO = "Keine WAV- oder MP3-Datei in diesem Ordner."
_AUDIO_SUFFIXES = {".wav", ".mp3"}

_PAGE = """<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="noisegate-token" content="__TOKEN__">
<title>__TITLE__</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 40rem;
         padding: 0 1rem; color: #1c1c1c; line-height: 1.4; }
  h1 { font-size: 1.4rem; margin-bottom: 0.3rem; }
  button { font: inherit; padding: 0.45rem 0.8rem; cursor: pointer; }
  .row { display: flex; justify-content: space-between; gap: 1rem; align-items: center; }
  .path { word-break: break-all; }
  .browser { border: 1px solid #ccc; border-radius: 6px; margin: 0.5rem 0 1rem;
             max-height: 16rem; overflow: auto; }
  .browser button, .browser .here, .browser .empty {
    display: block; width: 100%; text-align: left; box-sizing: border-box;
    background: #fff; border: 0; border-bottom: 1px solid #eee; padding: 0.45rem 0.7rem; }
  .here { color: #444; font-size: 0.9rem; }
  #start { width: 100%; margin-top: 0.6rem; padding: 0.65rem; }
  #status { min-height: 1.4rem; }
</style>
</head>
<body>
  <h1>__TITLE__</h1>
  <p id="status">__UNCHANGED__</p>
  <p>Eingabedatei</p>
  <div class="row">
    <span class="path" id="file-path">Keine Datei gewählt</span>
    <button type="button" id="choose-file">__CHOOSE_FILE__</button>
  </div>
  <div id="file-browser" class="browser" hidden></div>
  <p>Zielordner</p>
  <div class="row">
    <span class="path" id="folder-path">Kein Ordner gewählt</span>
    <button type="button" id="choose-folder">__CHOOSE_FOLDER__</button>
  </div>
  <div id="folder-browser" class="browser" hidden></div>
  <button type="button" id="start">__START__</button>
<script>
const token = document.querySelector('meta[name="noisegate-token"]').content;
const filePath = document.getElementById("file-path");
const folderPath = document.getElementById("folder-path");
const fileBrowser = document.getElementById("file-browser");
const folderBrowser = document.getElementById("folder-browser");
const status = document.getElementById("status");
const start = document.getElementById("start");
const folderLabel = document.getElementById("choose-folder").textContent;
let source = "";
let outputDir = "";

document.getElementById("choose-file").addEventListener("click", () => {
  folderBrowser.hidden = true;
  fileBrowser.hidden = !fileBrowser.hidden;
  if (!fileBrowser.hidden) loadList(fileBrowser, directoryOf(source), "file");
});
document.getElementById("choose-folder").addEventListener("click", () => {
  fileBrowser.hidden = true;
  folderBrowser.hidden = !folderBrowser.hidden;
  if (!folderBrowser.hidden) loadList(folderBrowser, outputDir, "folder");
});

function directoryOf(path) {
  if (!path) return "";
  const index = path.lastIndexOf("/");
  if (index <= 0) return "/";
  return path.slice(0, index);
}

function clearPrompt() {
  const text = status.textContent;
  if (text === "__NEED_FILE__" || text === "__NEED_FOLDER__") {
    status.textContent = "__UNCHANGED__";
  }
}

async function loadList(container, path, kind) {
  const url = "/api/list?kind=" + encodeURIComponent(kind) + "&path=" + encodeURIComponent(path || "");
  const response = await fetch(url);
  const data = await response.json();
  container.replaceChildren();
  if (!response.ok) {
    status.textContent = data.message || "Fehler: Der Ordner konnte nicht gelesen werden.";
    return;
  }
  if (kind === "folder") {
    const use = document.createElement("button");
    use.type = "button";
    use.id = "use-folder";
    use.textContent = folderLabel;
    use.addEventListener("click", () => {
      outputDir = data.path;
      folderPath.textContent = data.path;
      folderBrowser.hidden = true;
      clearPrompt();
    });
    container.appendChild(use);
  }
  if (data.parent) {
    const up = document.createElement("button");
    up.type = "button";
    up.textContent = "..";
    up.addEventListener("click", () => loadList(container, data.parent, kind));
    container.appendChild(up);
  }
  const here = document.createElement("div");
  here.className = "here";
  here.textContent = data.path;
  container.appendChild(here);
  for (const entry of data.directories) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = entry.name + "/";
    button.addEventListener("click", () => loadList(container, entry.path, kind));
    container.appendChild(button);
  }
  const files = data.files || [];
  if (kind === "file" && files.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "__NO_AUDIO__";
    container.appendChild(empty);
  }
  for (const entry of files) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = entry.name;
    button.addEventListener("click", () => {
      source = entry.path;
      filePath.textContent = entry.path;
      fileBrowser.hidden = true;
      clearPrompt();
    });
    container.appendChild(button);
  }
}

start.addEventListener("click", async () => {
  if (!source) { status.textContent = "__NEED_FILE__"; return; }
  if (!outputDir) { status.textContent = "__NEED_FOLDER__"; return; }
  start.disabled = true;
  status.textContent = "__WAIT__";
  try {
    const response = await fetch("/api/run", {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Noisegate-Token": token},
      body: JSON.stringify({source: source, output_dir: outputDir})
    });
    const data = await response.json();
    status.textContent = data.message;
  } catch (error) {
    status.textContent = "Fehler: Die Datei konnte nicht verarbeitet werden.";
  } finally {
    start.disabled = false;
  }
});
</script>
</body>
</html>
"""


def list_directory(raw: str, kind: str) -> dict:
    """List a directory the page can browse. `kind` is `file` or `folder`."""
    if raw.strip():
        path = Path(raw).expanduser().resolve()
    else:
        path = Path.home()
    if not path.is_dir():
        raise DenoiseError("Fehler: Der Zielordner wurde nicht gefunden.")
    directories: list[dict[str, str]] = []
    files: list[dict[str, str]] = []
    try:
        children = list(path.iterdir())
    except OSError as exc:
        raise DenoiseError("Fehler: Der Ordner konnte nicht gelesen werden.") from exc
    for child in children:
        if child.name.startswith("."):
            continue
        try:
            if child.is_dir():
                directories.append({"name": child.name, "path": str(child.resolve())})
            elif (
                kind == "file"
                and child.is_file()
                and child.suffix.lower() in _AUDIO_SUFFIXES
            ):
                files.append({"name": child.name, "path": str(child.resolve())})
        except OSError:
            continue
    directories.sort(key=lambda item: item["name"].casefold())
    files.sort(key=lambda item: item["name"].casefold())
    parent = None if path.parent == path else str(path.parent)
    return {
        "path": str(path),
        "parent": parent,
        "directories": directories,
        "files": files,
    }


def run_job(payload: dict) -> dict:
    """Denoise the chosen file and return the status message for the page."""
    source = str(payload.get("source") or "").strip()
    folder = str(payload.get("output_dir") or "").strip()
    if not source:
        return {"ok": False, "message": NEED_FILE}
    if not folder:
        return {"ok": False, "message": NEED_FOLDER}
    try:
        destination = denoise_file(Path(source), Path(folder))
    except DenoiseError as exc:
        return {"ok": False, "message": exc.user_message}
    except Exception:
        traceback.print_exc()
        return {"ok": False, "message": "Fehler: Die Datei konnte nicht verarbeitet werden."}
    return {"ok": True, "message": f"Fertig: {destination.name}"}


def page_html(token: str) -> str:
    return (
        _PAGE.replace("__TOKEN__", token)
        .replace("__TITLE__", TITLE)
        .replace("__CHOOSE_FILE__", CHOOSE_FILE)
        .replace("__CHOOSE_FOLDER__", CHOOSE_FOLDER)
        .replace("__START__", START)
        .replace("__UNCHANGED__", UNCHANGED)
        .replace("__NO_AUDIO__", NO_AUDIO)
        .replace("__NEED_FILE__", NEED_FILE)
        .replace("__NEED_FOLDER__", NEED_FOLDER)
        .replace("__WAIT__", WAIT)
    )


class AppHandler(BaseHTTPRequestHandler):
    server: AppServer

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = page_html(self.server.token).encode("utf-8")
            self._send(200, body, "text/html; charset=utf-8")
            return
        if parsed.path == "/api/list":
            query = parse_qs(parsed.query)
            raw = (query.get("path") or [""])[0]
            kind = (query.get("kind") or ["file"])[0]
            if kind not in {"file", "folder"}:
                kind = "file"
            try:
                payload = list_directory(raw, kind)
            except DenoiseError as exc:
                self._send_json(400, {"ok": False, "message": exc.user_message})
                return
            self._send_json(200, payload)
            return
        self._send(404, b"Not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/run":
            self._send(404, b"Not found", "text/plain; charset=utf-8")
            return
        if self.headers.get("X-Noisegate-Token") != self.server.token:
            self._send_json(
                403,
                {"ok": False, "message": "Fehler: Die Datei konnte nicht verarbeitet werden."},
            )
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length < 0 or length > 1_000_000:
            self._send_json(
                400,
                {"ok": False, "message": "Fehler: Die Datei konnte nicht verarbeitet werden."},
            )
            return
        raw = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(
                400,
                {"ok": False, "message": "Fehler: Die Datei konnte nicht verarbeitet werden."},
            )
            return
        if not isinstance(payload, dict):
            self._send_json(
                400,
                {"ok": False, "message": "Fehler: Die Datei konnte nicht verarbeitet werden."},
            )
            return
        result = run_job(payload)
        self._send_json(200 if result["ok"] else 400, result)

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")


class AppServer(ThreadingHTTPServer):
    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        super().__init__((host, port), AppHandler)
        self.token = secrets.token_urlsafe(18)


def make_server(host: str = "127.0.0.1", port: int = 0) -> AppServer:
    return AppServer(host, port)


def run() -> None:
    server = make_server()
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/"
    print(url, flush=True)
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
