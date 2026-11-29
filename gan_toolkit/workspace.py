"""Read a local GAN workspace without loading Keras models or opening images."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import CancelledError
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Callable

from .features import IMAGE_EXTENSIONS


@dataclass(frozen=True)
class Asset:
    path: Path
    kind: str
    role: str = "unknown"
    model_path: str | None = field(default=None, compare=False)
    file_mtime_ns: int | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    epoch: int
    generator: Path | None = None
    critic: Path | None = None


@dataclass(frozen=True)
class Run:
    path: Path
    generator: Path | None = None
    critic: Path | None = None
    checkpoints: tuple[Checkpoint, ...] = ()
    assets: tuple[Asset, ...] = ()
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Workspace:
    root: Path
    runs: tuple[Run, ...] = ()
    assets: tuple[Asset, ...] = ()
    warnings: tuple[str, ...] = ()


# Each tuple starts with the preferred human-readable entry point.
_BUNDLES = {
    "fields": ("fields.html", "fields.json", "fields.npz"),
    "neighbors": ("gallery.html", "summary.json", "neighbors.csv"),
    "agreement": ("agreement.html", "agreement.json", "paired_scores.csv"),
    "corruption": ("corruption.html", "corruption.json", "corruption.csv"),
    "timeline": ("timeline.html", "timeline.json", "timeline.csv", "timeline-images.csv"),
    "compare": ("summary.csv", "comparison.json"),
}
_GENERATORS = ("generator.keras", "g_model.keras")
_CRITICS = ("critic.keras", "c_model.keras")
_EPOCH = re.compile(r"(?:epoch-)?([0-9]+)$")
_SKIP = {"node_modules", "__pycache__", "site-packages", "venv", "env", "dist", "build"}
_IMAGE_ROLES = {
    "train": "train", "training": "train", "real": "real", "validation": "real",
    "val": "real", "heldout": "real", "held-out": "real", "test": "real",
    "calibration": "calibration", "fake": "generated", "generated": "generated",
    "clean": "real", "corrupted": "corrupted", "masks": "masks",
}
_JSON_LIMIT = 1024 * 1024
_FILE_SUFFIXES = {".json", ".csv", ".tsv", ".html", ".npz", ".npy", ".keras", ".h5", ".jsonl", ".index",
                  ".log", ".sha256", ".sfv", ".yaml", ".yml"}
_MANIFEST_NAMES = ("manifest", "config", "settings", "checksums", "provenance", "receipt")



def _read_json(path):
    try:
        with path.open("rb") as source:
            # Large timelines contain every input hash; oversized documents
            # remain browsable, without decoding a potentially unbounded file.
            if os.fstat(source.fileno()).st_size > _JSON_LIMIT:
                return {}
            data = source.read(_JSON_LIMIT + 1)
        if len(data) <= _JSON_LIMIT:
            document = json.loads(data)
            return document if isinstance(document, dict) else {}
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _standalone_role(data):
    if "roc_auc" in data and "inputs" in data:
        return "auc"
    if "alignment_ratio" in data and "terms" in data:
        return "gradients"
    if "expected_failure" in data and "reproduced" in data:
        return "replay"
    if any(key in data for key in ("fid", "kid_mean", "prdc")):
        return "evaluate"
    return None


def _source_paths(data):
    """Inspect known provenance keys, never an inferred matching run basename."""
    for key in ("model", "model_path", "generator", "critic", "fake"):
        value = data.get(key)
        if isinstance(value, dict):
            value = value.get("path", value.get("model"))
        if isinstance(value, str):
            yield value
    inputs = data.get("inputs")
    if isinstance(inputs, dict):
        for key in ("model", "fake"):
            if isinstance(inputs.get(key), str):
                yield inputs[key]
    for key in ("critics", "checkpoints"):
        collection = data.get(key)
        if isinstance(collection, dict):
            collection = collection.values()
        elif not isinstance(collection, list):
            continue
        for entry in collection:
            if isinstance(entry, dict) and isinstance(entry.get("model"), str):
                yield entry["model"]


def _pool(directory, root, sampling_dirs):
    # Keep a class-organized split (e.g. validation/cats, validation/dogs)
    # as one selection. Never combine multiple runs' sampling manifests.
    ancestors = [directory, *directory.parents]
    for index, path in enumerate(ancestors):
        if not path.is_relative_to(root):
            break
        if path in sampling_dirs:
            return Asset(path, "images", "generated")
        name = path.name.lower()
        if name in _IMAGE_ROLES:
            return Asset(path, "images", _IMAGE_ROLES[name])
        if name == "samples":
            return Asset(ancestors[max(0, index - 1)], "images", "generated")
    return Asset(directory, "images")


def scan_workspace(root, *, cancelled: Callable[[], bool] | None = None):
    """Index recognized artifacts. Paths are absolute and directory symlinks are skipped."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Working folder does not exist or is not a directory: {root}")

    files_by_dir = {}
    image_dirs = []
    warnings = []
    pending = [root]

    def check_cancelled():
        if cancelled is not None and cancelled():
            raise CancelledError()

    while pending:
        check_cancelled()
        directory = pending.pop()
        names, children = set(), []
        has_images = False
        try:
            with os.scandir(directory) as entries:
                for index, entry in enumerate(entries):
                    if index % 256 == 0:
                        check_cancelled()
                    if entry.name.startswith(".") or entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name not in _SKIP:
                            children.append(Path(entry.path))
                        continue
                    suffix = os.path.splitext(entry.name)[1].lower()
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    if suffix in IMAGE_EXTENSIONS:
                        has_images = True
                    elif (suffix in _FILE_SUFFIXES or entry.name == "checkpoint" or
                          (suffix in {".txt", ".md"} and any(key in entry.name.lower() for key in _MANIFEST_NAMES))):
                        names.add(entry.name)
        except OSError as error:
            if directory == root:
                raise ValueError(f"Cannot scan working folder {directory}: {error}") from error
            warnings.append(f"Cannot fully scan {directory}: {error}")
        if names:
            files_by_dir[directory] = names
        if has_images:
            image_dirs.append(directory)
        # Each corruption pair archive is enumerated in the parent CSV. Don't
        # turn thousands of mask arrays into thousands of feature-cache entries.
        if "corruption.json" in names:
            children = [child for child in children if child.name != "pairs"]
        pending.extend(children)

    # Infer an epoch folder's owner structurally. The working folder can
    # itself be an individual run or an exports directory.
    models = {}
    checkpoints = defaultdict(list)
    for directory, names in files_by_dir.items():
        gen = next((directory / name for name in _GENERATORS if name in names), None)
        critic = next((directory / name for name in _CRITICS if name in names), None)
        if not (gen or critic or "run.json" in names):
            continue
        epoch = _EPOCH.fullmatch(directory.name)
        if epoch and directory != root and "run.json" not in names:
            parent = directory.parent
            if parent != root and parent.name.lower() in {"exports", "checkpoints"}:
                parent = parent.parent
            checkpoints[parent].append(Checkpoint(directory, int(epoch[1]), gen, critic))
            models.setdefault(parent, (None, None))
        else:
            models[directory] = gen, critic

    source_owners = {}
    for path, (gen, critic) in models.items():
        for candidate in (gen, critic):
            if candidate:
                source_owners[candidate] = path
        for checkpoint in checkpoints[path]:
            for candidate in (checkpoint.generator, checkpoint.critic):
                if candidate:
                    source_owners[candidate] = path

    assets = set()
    run_assets = defaultdict(set)

    def add(asset, owners=()):
        assets.add(asset)
        for owner in owners:
            run_assets[owner].add(asset)

    def location_owner(directory):
        # Nested projects prefer their closest owning run.
        return next((p for p in (directory, *directory.parents) if p in models), None)

    def associations(directory, data):
        local = location_owner(directory)
        if local is not None:
            return {local}
        owners = set()
        for name in _source_paths(data):
            if "\x00" in name:
                continue
            p = Path(name)
            candidates = {p} if p.is_absolute() else {
                Path(os.path.abspath(base / p)) for base in (directory, root)
            }
            # The same relative reference could name two distinct models.
            matches = {source_owners[c] for c in candidates if c in source_owners}
            if len(matches) == 1:
                owners.update(matches)
        return owners

    run_configs = {}
    sampling = {}
    # Metric JSON can identify a run through the saved input sample pool.
    # Register proven sample sources first, independent of filesystem order.
    for directory, names in files_by_dir.items():
        if "sampling.json" in names:
            path = directory / "sampling.json"
            data = _read_json(path)
            owners = associations(directory, data)
            sampling[directory] = owners
            if len(owners) == 1:
                source_owners[directory] = next(iter(owners))
            model_path = data.get("model_path")
            try:
                mtime = path.stat().st_mtime_ns
            except OSError:
                mtime = None
            add(Asset(path, "manifest", "sample", model_path if isinstance(model_path, str) else None, mtime), owners)

    for directory, names in files_by_dir.items():
        check_cancelled()
        handled = {"sampling.json"}
        for role, bundle in _BUNDLES.items():
            present = [name for name in bundle if name in names]
            # summary.json / summary.csv also occur in unrelated analyses.
            if not present or (role == "neighbors" and "gallery.html" not in names and "neighbors.csv" not in names
                               or role == "compare" and "comparison.json" not in names):
                continue
            metadata_name = next((name for name in present if name.endswith(".json")), None)
            data = _read_json(directory / metadata_name) if metadata_name else {}
            owners = associations(directory, data)
            for i, name in enumerate(present):
                kind = "report" if i == 0 else "manifest" if name.endswith(".json") else "data"
                add(Asset(directory / name, kind, role), owners)
            handled.update(present)

        for name in names - handled:
            path = directory / name
            suffix = path.suffix.lower()
            data = _read_json(path) if suffix == ".json" and name != "history.json" else {}
            owners = associations(directory, data)
            if suffix == ".json" and _EPOCH.fullmatch(path.stem) and (
                    "comparison.json" in names or ("summary.csv" in names and "epoch" in data and "checkpoint" in data)):
                # Embedded FID/KID values describe an epoch within this comparison.
                kind, role = "data", "compare"
            elif name == "run.json":
                run_configs[directory] = data
                kind, role = "manifest", "train"
            elif name == "failure.json":
                add(Asset(directory, "failure", "replay"), owners)
                kind, role = "manifest", "failure"
            elif (name.lower().startswith("history") or suffix == ".log" or
                  name in {"training.csv", "train_log.csv", "training_log.csv"}):
                kind, role = "history", "train"
            elif suffix in {".keras", ".h5"}:
                role = "generator" if name in _GENERATORS else "critic" if name in _CRITICS else "unknown"
                kind = "model"
            elif name == "checkpoint" or suffix == ".index":
                kind, role = "data", "checkpoint"
            elif any(key in name.lower() for key in _MANIFEST_NAMES) or suffix in {".jsonl", ".sha256", ".sfv", ".yaml", ".yml"}:
                kind, role = "manifest", "unknown"
            elif suffix in {".npz", ".npy"}:
                is_state = directory.name == "first-failure" or name in {"state.npz", "inputs.npz"}
                kind, role = ("data", "state") if is_state else ("cache", "unknown")
            else:
                kind = "report" if suffix in {".json", ".html", ".csv", ".tsv"} else "data"
                role = _standalone_role(data) or "unknown"
            add(Asset(path, kind, role), owners)

    # The train manifest records the actual data directory on newer runs.
    # Match it even if the dataset is organized into arbitrary class folders.
    training_dirs = defaultdict(set)
    for run, config in run_configs.items():
        source = config.get("data_dir")
        if isinstance(source, str) and source and "\x00" not in source:
            path = Path(os.path.abspath(root / source))
            if path.is_relative_to(root):
                training_dirs[path].add(run)

    for directory in image_dirs:
        check_cancelled()
        training = next((p for p in (directory, *directory.parents) if p in training_dirs), None)
        asset = Asset(training, "images", "train") if training else _pool(directory, root, sampling)
        owner = location_owner(asset.path)
        owners = set(sampling.get(asset.path, ())) | training_dirs.get(asset.path, set())
        if owner is not None:
            owners.add(owner)
        add(asset, owners)

    def ordered(items):
        return tuple(sorted(items, key=lambda a: (str(a.path).casefold(), str(a.path), a.kind)))

    runs = tuple(Run(path, *models[path],
                     tuple(sorted(checkpoints[path], key=lambda c: (c.epoch, str(c.path)))),
                     ordered(run_assets[path]), run_configs.get(path, {}))
                 for path in sorted(models, key=lambda p: (str(p).casefold(), str(p))))
    return Workspace(root, runs, ordered(assets), tuple(sorted(warnings)))
