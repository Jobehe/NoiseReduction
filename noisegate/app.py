"""Small window: pick a WAV or MP3 file, pick a folder, write a cleaned copy."""

from __future__ import annotations

import queue
import threading
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from noisegate.denoise import DenoiseError, denoise_file

CHOOSE_FILE = "Datei wählen"
CHOOSE_FOLDER = "Zielordner"
START = "Start"

_AUDIO_TYPES = [
    ("WAV und MP3", "*.wav *.mp3 *.WAV *.MP3"),
    ("WAV", "*.wav *.WAV"),
    ("MP3", "*.mp3 *.MP3"),
]


class NoiseApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.input_path: Path | None = None
        self.output_dir: Path | None = None
        self._running = False
        self._results: queue.Queue[tuple[Path | None, str | None]] = queue.Queue()

        root.title("Rauschreduzierung")
        root.minsize(520, 300)
        frame = ttk.Frame(root, padding=(16, 14))
        frame.grid(row=0, column=0, sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        ttk.Label(frame, text="Rauschreduzierung", font=("", 14, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 10)
        )

        ttk.Label(frame, text="Eingabedatei").grid(row=1, column=0, columnspan=2, sticky="w")
        self.input_text = tk.StringVar(value="Keine Datei gewählt")
        ttk.Label(frame, textvariable=self.input_text, wraplength=360).grid(
            row=2, column=0, sticky="ew", pady=(2, 8)
        )
        self.file_button = ttk.Button(frame, text=CHOOSE_FILE, command=self.choose_file)
        self.file_button.grid(row=2, column=1, sticky="e", padx=(8, 0), pady=(2, 8))

        ttk.Label(frame, text=CHOOSE_FOLDER).grid(row=3, column=0, columnspan=2, sticky="w")
        self.output_text = tk.StringVar(value="Kein Ordner gewählt")
        ttk.Label(frame, textvariable=self.output_text, wraplength=360).grid(
            row=4, column=0, sticky="ew", pady=(2, 8)
        )
        self.folder_button = ttk.Button(frame, text=CHOOSE_FOLDER, command=self.choose_folder)
        self.folder_button.grid(row=4, column=1, sticky="e", padx=(8, 0), pady=(2, 8))

        self.start_button = ttk.Button(frame, text=START, command=self.start)
        self.start_button.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(8, 10))

        self.status = tk.StringVar(value="Originaldatei bleibt unverändert.")
        ttk.Label(frame, textvariable=self.status, wraplength=480).grid(
            row=6, column=0, columnspan=2, sticky="ew"
        )

    def choose_file(self) -> None:
        initial = self._initial_dir()
        selected = filedialog.askopenfilename(
            parent=self.root,
            title=CHOOSE_FILE,
            filetypes=_AUDIO_TYPES,
            initialdir=initial,
        )
        if not selected:
            return
        self.input_path = Path(selected).expanduser().resolve()
        self.input_text.set(str(self.input_path))

    def choose_folder(self) -> None:
        initial = self._initial_dir()
        selected = filedialog.askdirectory(
            parent=self.root,
            title=CHOOSE_FOLDER,
            initialdir=initial,
        )
        if not selected:
            return
        self.output_dir = Path(selected).expanduser().resolve()
        self.output_text.set(str(self.output_dir))

    def start(self) -> None:
        if self._running:
            return
        if self.input_path is None:
            self.status.set("Bitte eine Datei wählen.")
            return
        if self.output_dir is None:
            self.status.set("Bitte einen Zielordner wählen.")
            return

        source = self.input_path
        folder = self.output_dir
        self._running = True
        self._set_busy(True)
        self.status.set("Bitte warten…")
        threading.Thread(
            target=self._worker,
            args=(source, folder),
            daemon=False,
        ).start()
        # Poll from the Tk thread. The worker must not touch the window.
        self.root.after(100, self._poll)

    def _worker(self, source: Path, folder: Path) -> None:
        try:
            destination: Path | None = denoise_file(source, folder)
            message = None
        except DenoiseError as exc:
            destination = None
            message = exc.user_message
        except Exception:
            traceback.print_exc()
            destination = None
            message = "Fehler: Die Datei konnte nicht verarbeitet werden."
        self._results.put((destination, message))

    def _poll(self) -> None:
        try:
            alive = bool(self.root.winfo_exists())
        except tk.TclError:
            return
        if not alive or not self._running:
            return
        try:
            destination, message = self._results.get_nowait()
        except queue.Empty:
            self.root.after(100, self._poll)
            return
        self._finish(destination, message)

    def _finish(self, destination: Path | None, message: str | None) -> None:
        try:
            if not self.root.winfo_exists():
                return
        except tk.TclError:
            return
        self._running = False
        self._set_busy(False)
        if message is not None:
            self.status.set(message)
            return
        name = destination.name if destination is not None else ""
        self.status.set(f"Fertig: {name}")

    def _set_busy(self, busy: bool) -> None:
        state = ["disabled"] if busy else ["!disabled"]
        for button in (self.file_button, self.folder_button, self.start_button):
            button.state(state)

    def _initial_dir(self) -> str | None:
        if self.input_path is not None:
            return str(self.input_path.parent)
        if self.output_dir is not None:
            return str(self.output_dir)
        return None


def run() -> None:
    root = tk.Tk()
    NoiseApp(root)
    root.mainloop()
