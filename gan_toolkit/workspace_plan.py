"""Plan repeatable local diagnostics from a discovered run without importing model code."""

import hashlib
import json
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

from . import __version__
from .features import image_paths


@dataclass(frozen=True)
class Inputs:
    real: Path | None = None
    train: Path | None = None
    generated: Path | None = None
    definitions: Path | None = None
    field_output: str | None = None
    spatial: bool = False
    count: int = 64
    seed: int = 0
    reducer: str | None = None


@dataclass(frozen=True)
class Source:
    path: Path
    limit: int | None
    seed: int
    fingerprint: str
    count: int
    export_index: bool = False


@dataclass(frozen=True)
class Action:
    key: str
    label: str
    status: str
    reason: str
    argv: tuple = ()
    output: Path | None = None
    dependencies: tuple = ()
    signature: str = ""
    artifacts: tuple = ()
    receipt: Path | None = None
    sources: tuple = ()
    prior_report: Path | None = None


def infer_inputs(workspace, run):
    def candidates(assets, role):
        return {a.path for a in assets if a.kind == "images" and a.role == role
                and not a.path.is_relative_to(run.path / "analysis")}

    def unique(role, *, workspace_fallback=True):
        paths = candidates(run.assets, role)
        if workspace_fallback and len(workspace.runs) == 1 and not paths and role in {"real", "train"}:
            paths = candidates(workspace.assets, role)
        return next(iter(paths)) if len(paths) == 1 else None

    stored = run.metadata.get("data_dir")
    train = Path(stored) if isinstance(stored, str) and Path(stored).is_absolute() and Path(stored).is_dir() else unique("train")
    associated_train = train and (str(train) == stored or any(a.path == train and a.role == "train" for a in run.assets))
    real = unique("real", workspace_fallback=not associated_train)
    if real is None and train and associated_train and not any(a.kind == "images" and a.role == "real" for a in run.assets):
        # Multiple runs can share a recorded dataset. A single sibling split
        # under that dataset is a stronger association than workspace-wide names.
        siblings = {a.path for a in workspace.assets if a.kind == "images" and a.role == "real"
                    and a.path.parent == train.parent}
        if len(siblings) == 1:
            real = siblings.pop()
    if train and real and _overlap(train, real):
        real = None
    generated = _generated_pool(run, candidates(run.assets, "generated"))
    return Inputs(real=real, train=train, generated=generated)


def _generated_pool(run, pools):
    generators = [c for c in run.checkpoints if c.generator]
    generator = run.generator or (max(generators, key=lambda c: c.epoch).generator if generators else None)
    if generator and pools:
        # Prior epochs often live below the same run. Only reuse samples from
        # the selected generator that were written after that model version.
        try:
            model_stat = generator.stat()
        except OSError:
            return None
        last_change = max(model_stat.st_mtime_ns, model_stat.st_ctime_ns)
        pools = pools.intersection(a.path.parent for a in run.assets if a.kind == "manifest" and a.role == "sample"
                                   and a.model_path and Path(a.model_path) == generator
                                   and a.file_mtime_ns is not None and a.file_mtime_ns >= last_change)
    return next(iter(pools)) if len(pools) == 1 else None


def _digest(values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def _stamp(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _source(path, limit=None, seed=0, *, export_index=False):
    if export_index:
        from .comparison import _checkpoints
        names = [model.relative_to(path).as_posix() for _, model in _checkpoints(path)]
        return Source(path, None, seed, _digest(names), len(names), export_index=True)
    if limit is None:
        if not path.is_file():
            raise ValueError(f"Missing file: {path}")
        return Source(path, None, seed, _digest(_stamp(path)), 1)
    paths = image_paths(path, limit=limit, seed=seed)
    marks = [(p.relative_to(path).as_posix(), _stamp(p)) for p in paths]
    return Source(path, limit, seed, _digest(marks), len(paths))


def unchanged(action):
    try:
        return all(_source(s.path, s.limit, s.seed, export_index=s.export_index) == s for s in action.sources)
    except (ValueError, OSError):
        return False


def _overlap(a, b):
    return a.is_relative_to(b) or b.is_relative_to(a)


def _output_fingerprint(action):
    """Detect incomplete or modified artifacts, including samples and per-image bundles."""
    output = action.output
    if output.is_symlink() or not all(p.is_file() and not p.is_symlink() for p in action.artifacts):
        return None
    if output.is_file():
        return _digest(_stamp(output))
    if not output.is_dir():
        return None
    records = []
    for root, dirs, files in os.walk(output):
        root = Path(root)
        if any((root / name).is_symlink() for name in dirs):
            return None
        for name in files:
            path = root / name
            if path.is_symlink():
                return None
            records.append((path.relative_to(output).as_posix(), _stamp(path)))
    return _digest(sorted(records)) if records else None


def current(action):
    if not action.receipt or not action.receipt.is_file() or action.receipt.is_symlink():
        return False
    try:
        if action.receipt.stat().st_size > 16384:
            return False
        info = json.loads(action.receipt.read_text(encoding="utf-8"))
        if not isinstance(info, dict) or info.get("signature") != action.signature or not info.get("outputs"):
            return False
        return info["outputs"] == _output_fingerprint(action)
    except (ValueError, OSError):
        return False


def record_success(action):
    if action.key == "sample":
        count = int(action.argv[action.argv.index("--count") + 1])
        if not all((action.output / f"{i:08d}.png").is_file() for i in range(count)):
            raise ValueError("Generator did not emit every requested sample.")
    fingerprint = _output_fingerprint(action)
    if not fingerprint:
        raise ValueError(f"Required outputs missing for {action.label}.")
    payload = {"version": 1, "action": action.key, "signature": action.signature, "outputs": fingerprint}
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=action.receipt.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(payload, f)
            f.close()
            tmp.replace(action.receipt)
        finally:
            tmp.unlink(missing_ok=True)


def _shape_kind(shape):
    if not isinstance(shape, (list, tuple)):
        return "unknown"
    if len(shape) in (2, 3) and (len(shape) == 2 or shape[-1] == 1):
        if all(isinstance(x, int) and x >= 1 for x in shape[:2]):
            return "spatial" if shape[0] * shape[1] > 1 else "scalar"
    return "scalar" if len(shape) <= 1 else "unknown"


def _head_kind(path):
    """Read a bounded Keras Functional config; keep opaque/custom layouts unresolved."""
    if path is None:
        return "unknown"
    try:
        with zipfile.ZipFile(path) as archive:
            entry = archive.getinfo("config.json")
            if entry.file_size > 2_000_000:
                return "unknown"
            config = json.loads(archive.read(entry)).get("config", {})
        output = config.get("output_layers")
        if isinstance(output, dict):
            return "multi"
        if not isinstance(output, list) or not output:
            return "unknown"
        if isinstance(output[0], list):
            if len(output) != 1:
                return "multi"
            output = output[0]
        layer = next(v for v in config["layers"] if v["config"].get("name") == output[0])
        settings = layer["config"]
        kind = layer.get("class_name")
        if not str(layer.get("module", "")).startswith("keras.layers"):
            return "unknown"
        shape = layer.get("build_config", {}).get("input_shape", [])
        if kind == "Dense" and len(shape) == 2:
            return "scalar"
        if kind == "Conv2D" and len(shape) == 4 and settings.get("filters") == 1 and settings.get("data_format") == "channels_last":
            h, w = shape[1:3]
            if not all(isinstance(n, int) and n > 0 for n in (h, w)):
                return "unknown"
            grid = []
            for n, kernel, stride, dilation in zip((h, w), settings["kernel_size"], settings["strides"], settings["dilation_rate"]):
                padding = settings["padding"]
                if padding not in ("same", "valid"):
                    return "unknown"
                cells = (n + stride - 1) // stride if padding == "same" else (n - (kernel - 1) * dilation - 1) // stride + 1
                grid.append(cells)
            return _shape_kind(grid)
    except (OSError, ValueError, KeyError, TypeError, IndexError, ZeroDivisionError, StopIteration, zipfile.BadZipFile, RuntimeError):
        pass
    return "unknown"


_OUTPUT = object()


def build_plan(workspace, run, inputs):
    count, seed = int(inputs.count), int(inputs.seed)
    if count < 1 or seed < 0:
        raise ValueError("Use a positive sample count and a nonnegative seed.")
    def resolve(value):
        if value is None or value == "":
            return None
        return (workspace.root / Path(value).expanduser()).resolve()
    real, train, supplied, definitions = map(resolve, (inputs.real, inputs.train, inputs.generated, inputs.definitions))
    checkpoints = sorted(run.checkpoints, key=lambda c: c.epoch)
    generator = run.generator or next((c.generator for c in reversed(checkpoints) if c.generator), None)
    critic = run.critic or next((c.critic for c in reversed(checkpoints) if c.critic), None)
    matched = ((run.generator is not None and run.critic is not None) or
               any(c.generator == generator and c.critic == critic for c in checkpoints))
    reducer = inputs.reducer if inputs.reducer is not None else run.metadata.get("score_reduction", "mean")
    if reducer not in ("mean", "sum"):
        raise ValueError("Choose mean or sum for the critic score reduction.")
    objective = run.metadata.get("objective")
    head = (_shape_kind(run.metadata.get("critic_output_shape")) if critic == run.critic else "unknown")
    if head == "unknown":
        head = _head_kind(critic)
    field_output = str(inputs.field_output or "").strip()
    spatial = bool(field_output or inputs.spatial or head == "spatial")
    defs = ["--definitions", definitions] if definitions else []
    field = ["--field-output", field_output] if field_output else []
    plans = {}
    source_cache = {}

    def add(key, label, args=(), *, deps=(), files=(), pools=(), names=(), filename="result", why="", detail="", extra_sources=()):
        sources = list(extra_sources)
        reason = why
        if not reason:
            reason = next((f"Requires {plans[d].label}: {plans[d].reason}" for d in deps if plans[d].status == "blocked"), "")
        if not reason:
            for p, limit in [*((p, None) for p in files if p), *((p, count) for p in pools if p)]:
                identity = (p, limit)
                if identity not in source_cache:
                    try:
                        source_cache[identity] = _source(p, limit, seed)
                    except (ValueError, OSError) as exc:
                        source_cache[identity] = str(exc)
                src = source_cache[identity]
                if isinstance(src, str):
                    reason = src
                    break
                sources.append(src)
        if reason:
            action = Action(key, label, "blocked", reason, dependencies=tuple(deps))
        else:
            signature = _digest([__version__, key, [None if t is _OUTPUT else str(t) for t in args],
                                 [(str(s.path), s.fingerprint) for s in sources], [plans[d].signature for d in deps]])
            base = run.path / "analysis" / key
            attempt = 1
            while True:
                component = signature[:20] if attempt == 1 else f"{signature[:20]}-{attempt}"
                parent = base / component
                output = parent / filename
                artifacts = tuple(output / n for n in names) if names else (output,)
                argv = tuple(str(output if t is _OUTPUT else t) for t in args)
                action = Action(key, label, "ready", detail or "Ready to run", argv, output,
                                tuple(deps), signature, artifacts, parent / "receipt.json", tuple(sources))
                if current(action):
                    action = replace(action, status="complete", reason="Matching outputs verified")
                    break
                if not parent.exists() and not parent.is_symlink():
                    break
                attempt += 1
        prior = []
        for asset in run.assets:
            if asset.kind != "report" or asset.role != key:
                continue
            base = run.path / "analysis"
            if asset.path.is_relative_to(base):
                relative = asset.path.relative_to(base)
                if len(relative.parts) >= 2 and re.fullmatch(r"[a-f0-9]{20}(?:-\d+)?", relative.parts[1]):
                    continue
            prior.append(asset.path)
        if prior:
            action = replace(action, prior_report=min(prior))
        plans[key] = action
        return action

    reason_real = "Choose held-out real images." if real is None else ""
    reason_fake = ""
    if supplied and real and _overlap(supplied, real):
        reason_fake = "Choose separate real and generated image folders."
    if train and real and _overlap(train, real):
        reason_real = "Training and held-out real image folders overlap."
    limits = ["--limit", count, "--seed", seed]
    sample_reason = "Using the selected generated images." if supplied else "No saved generator." if not generator else ""
    sample = add("sample", "Generate samples", ["sample", generator, _OUTPUT, "--count", count, "--seed", seed, *defs],
                 files=(generator, definitions), names=("sampling.json",),
                 why=sample_reason, detail=f"Generate {count} images with seed {seed}")
    fake = supplied or sample.output
    fake_deps = () if supplied else ("sample",)

    def cache(key, title, folder, deps, reason):
        return add(key, title, ["features", folder, _OUTPUT, *limits], deps=deps, pools=() if deps else (folder,),
                   filename="features.npz", why=reason, detail=f"Cache up to {count} Inception features")
    real_cache = cache("real-features", "Held-out features", real, (), reason_real)
    fake_cache = cache("fake-features", "Generated features", fake, fake_deps, reason_fake)
    train_cache = cache("train-features", "Training features", train, (), "Choose training images." if not train else "")
    def pool_count(action):
        return action.sources[0].count if action.sources else count
    available = min(pool_count(real_cache), pool_count(fake_cache))
    k = max(1, min(5, available - 1))
    add("evaluate", "Distribution metrics", ["evaluate", real_cache.output, fake_cache.output, "--k", k, "--seed", seed, "--out", _OUTPUT],
        deps=("real-features", "fake-features"), filename="report.json",
        why="FID, KID and PRDC need at least two images per pool." if available < 2 else "")
    common_model_files = (critic, definitions)
    add("auc", "Critic ROC AUC", ["auc", real, fake, "--model", critic, "--reducer", reducer, *limits, *defs, "--out", _OUTPUT],
        deps=fake_deps, files=common_model_files, pools=(real, supplied), filename="report.json",
        why=reason_real or reason_fake or ("No saved critic." if not critic else "") or
        ("AUC requires a single-output critic." if head == "multi" else ""))
    add("neighbors", "Nearest neighbors", ["neighbors", train_cache.output, real_cache.output, fake_cache.output, _OUTPUT,
        "--train-root", train, "--heldout-root", real, "--generated-root", fake, "--seed", seed],
        deps=("train-features", "real-features", "fake-features"), names=("gallery.html", "summary.json", "neighbors.csv"),
        why=reason_fake or ("Training and generated image folders overlap." if train and supplied and _overlap(train, supplied) else ""))

    exported = [c for c in checkpoints if c.generator and c.generator.name == "generator.keras" and re.fullmatch(r"epoch-[0-9]+", c.path.name)]
    export_dirs = {c.path.parent for c in exported}
    comparison_count = min(pool_count(real_cache), count)
    compare_why = ("Needs generators from one set of toolkit epoch exports." if len(exported) < 2 or len(export_dirs) != 1
                   else "Needs at least two real images." if comparison_count < 2 else "")
    export_dir = next(iter(export_dirs), None)
    index = ()
    if not compare_why:
        try:
            snapshot = _source(export_dir, export_index=True)
            expected = [c.generator.relative_to(export_dir).as_posix() for c in exported]
            if snapshot.fingerprint != _digest(expected):
                compare_why = "Exported checkpoints changed since discovery. Refresh the working folder."
            index = (snapshot,)
        except (OSError, ValueError) as exc:
            compare_why = str(exc)
    add("compare", "Compare generator checkpoints", ["compare", real_cache.output, export_dir, _OUTPUT, "--count",
        comparison_count, "--k", max(1, min(5, comparison_count - 1)), "--seed", seed, *defs],
        deps=("real-features",), files=tuple(c.generator for c in exported) + (definitions,), extra_sources=index,
        names=("comparison.json", "summary.csv", *(f"{c.path.name}.json" for c in exported)), why=compare_why,
        detail=f"Generate and evaluate {comparison_count} samples at each of {len(exported)} checkpoints")
    add("gradients", "Generator loss gradients", ["gradients", generator, critic, "--objective", objective, "--reducer", reducer,
        "--seed", seed, *defs, "--out", _OUTPUT], files=(generator, critic, definitions), filename="report.json",
        why=("Needs a saved generator and critic from the same checkpoint." if not (generator and critic and matched) else "") or
        ("Choose the original objective in the manual gradient workflow." if objective not in ("logistic", "wgan-gp") else "") or
        ("Gradients require a single-output critic." if head == "multi" else ""), detail=f"{objective} generator objective")
    spatial_why = ("No saved critic." if not critic else "Choose a spatial output or confirm the critic produces a field." if not spatial
                   else "Select the spatial head of this multi-output critic." if head == "multi" and not field_output else "")
    add("corruption", "Corruption localization", ["corruption", real, _OUTPUT, "--critic", critic, *limits, *field, *defs],
        files=common_model_files, pools=(real,), names=("corruption.html", "corruption.json", "corruption.csv"), why=reason_real or spatial_why)
    timeline_models = [(c.path.name, c.critic) for c in checkpoints if c.critic]
    timeline_args = [t for label, model in timeline_models for t in ("--critic", label, model)]
    timeline_why = ("Needs at least two saved critic checkpoints." if len(timeline_models) < 2 else "")
    add("timeline", "Field timeline", ["timeline", real, fake, _OUTPUT, *timeline_args, "--reducer", reducer, *limits, *field, *defs],
        files=tuple(m for _, m in timeline_models) + (definitions,), pools=(real, supplied), deps=fake_deps,
        names=("timeline.html", "timeline.json", "timeline.csv", "timeline-images.csv"),
        why=reason_real or reason_fake or timeline_why or spatial_why)
    return list(plans.values())
