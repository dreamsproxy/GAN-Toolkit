"""Local, read-only previews for files discovered by the desktop run browser."""

import json
import os
import stat
import subprocess
import sys
import webbrowser
from datetime import datetime
from itertools import islice
from pathlib import Path


TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".tsv", ".txt", ".md", ".log",
                 ".yaml", ".yml", ".toml", ".ini", ".cfg", ".sha256", ".sfv"}
PREVIEW_BYTES = 160_000
DIRECTORY_LIMIT = 120


def _json_summary(path, text):
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return ""
    if path.name.lower() == "history.json" and isinstance(data, list) and data and isinstance(data[-1], dict):
        row = data[-1]
        labels = {"epoch": "Last epoch", "generator_loss": "Generator loss", "critic_loss": "Critic loss"}
        return f"{len(data):,} history records   " + _number_labels(row, labels)
    if isinstance(data, dict):
        labels = {"fid": "FID", "kid_mean": "KID", "roc_auc": "ROC AUC",
                  "n_real": "Real images", "n_fake": "Generated images"}
        return _number_labels(data, labels)
    return ""


def _number_labels(data, labels):
    values = []
    for key, label in labels.items():
        value = data.get(key)
        if type(value) in (int, float):
            values.append(f"{label} {value:.6g}" if isinstance(value, float) else f"{label} {value}")
    return "   ".join(values)


def artifact_preview(path):
    """Return a description and bounded text preview. Model and array files are never loaded."""
    path = Path(path)
    info = path.stat()
    if stat.S_ISDIR(info.st_mode):
        with os.scandir(path) as directory:
            entries = list(islice(directory, DIRECTORY_LIMIT + 1))
        names = sorted(entry.name + ("/" if entry.is_dir(follow_symlinks=False) else "")
                       for entry in entries[:DIRECTORY_LIMIT])
        if len(entries) > DIRECTORY_LIMIT:
            names.append(f"\nShowing the first {DIRECTORY_LIMIT} entries. Open the folder to see all files.")
        return "Directory", "\n".join(names) or "This directory is empty."
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular file or directory: {path}")
    suffix = path.suffix.lower()
    description = f"{info.st_size:,} bytes   Modified {datetime.fromtimestamp(info.st_mtime):%Y-%m-%d %H:%M}"
    if suffix not in TEXT_SUFFIXES and path.name.lower() not in {"manifest", "checkpoint"}:
        kinds = {".keras": "Keras model", ".h5": "HDF5 model or weights", ".npz": "NumPy archive",
                 ".npy": "NumPy array", ".index": "Checkpoint index"}
        kind = kinds.get(suffix, "File")
        return description, f"{kind}\n\n{path.name}\n\nOpen the containing folder to inspect this artifact."
    with path.open("rb") as stream:
        data = stream.read(PREVIEW_BYTES + 1)
    truncated = len(data) > PREVIEW_BYTES
    content = data[:PREVIEW_BYTES].decode("utf-8-sig", errors="replace")
    if truncated:
        content += f"\n\nPreview limited to the first {PREVIEW_BYTES:,} bytes."
    elif suffix == ".json":
        summary = _json_summary(path, content)
        if summary:
            description += "\n" + summary
    return description, content


def _show_folder(folder):
    if sys.platform == "win32":
        os.startfile(str(folder))
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def open_artifact(parent, path):
    """Open HTML in the browser or display a local artifact in a Tk preview."""
    import tkinter as tk
    from tkinter import messagebox, ttk
    from tkinter.scrolledtext import ScrolledText

    path = Path(path).absolute()
    try:
        if path.suffix.lower() in {".html", ".htm"} and path.is_file():
            if not webbrowser.open(path.as_uri()):
                raise ValueError(f"Could not open a browser for {path}")
            return
        description, content = artifact_preview(path)
    except (OSError, ValueError) as exc:
        messagebox.showerror("Cannot open artifact", str(exc), parent=parent)
        return

    window = tk.Toplevel(parent)
    window.title(path.name)
    window.geometry("820x500")
    top = ttk.Frame(window, padding=10)
    top.pack(fill="x")
    entry = ttk.Entry(top)
    entry.insert(0, str(path))
    entry.configure(state="readonly")
    entry.pack(fill="x")
    ttk.Label(top, text=description).pack(anchor="w", pady=(5, 0))

    def browse():
        try:
            _show_folder(path if path.is_dir() else path.parent)
        except OSError as exc:
            messagebox.showerror("Cannot open folder", str(exc), parent=window)

    def copy():
        window.clipboard_clear()
        window.clipboard_append(str(path))

    actions = ttk.Frame(window, padding=6)
    actions.pack(side="bottom", fill="x")
    ttk.Button(actions, text="Open folder", command=browse).pack(side="left", padx=3)
    ttk.Button(actions, text="Copy path", command=copy).pack(side="left", padx=3)
    text = ScrolledText(window, font="TkFixedFont", wrap="none")
    bar = ttk.Scrollbar(window, orient="horizontal", command=text.xview)
    bar.pack(side="bottom", fill="x")
    text.configure(xscrollcommand=bar.set)
    text.pack(fill="both", expand=True)
    text.insert("1.0", content)
    text.configure(state="disabled")
