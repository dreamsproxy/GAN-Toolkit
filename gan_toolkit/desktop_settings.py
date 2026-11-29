"""Remember the working directory and explicit per-run choices outside experiment data."""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path


def _directory():
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData/Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "gan-toolkit"


def _read(path):
    try:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(path, settings):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(settings, stream, default=str, allow_nan=False)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def initial_workspace(explicit=None):
    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"Working directory does not exist: {path}")
        return path
    last = _read(_directory() / "desktop.json").get("workspace")
    if isinstance(last, str) and last:
        try:
            path = Path(last).resolve()
            if path.is_dir():
                return path
        except (OSError, ValueError, RuntimeError):
            pass
    return Path.cwd()


def remember_workspace(root):
    _save(_directory() / "desktop.json", {"workspace": str(root)})


def _run_file(root, run):
    paths = [os.path.normcase(str(Path(p).resolve())) for p in (root, run)]
    key = hashlib.sha256(json.dumps(paths).encode()).hexdigest()
    return _directory() / "runs" / f"{key}.json"


def load_options(root, run):
    options = _read(_run_file(root, run)).get("options")
    return options if isinstance(options, dict) else {}


def save_options(root, run, options):
    _save(_run_file(root, run), {"workspace": str(root), "run": str(run), "options": options})
