"""Generate an ordered folder of PNG samples from a saved Keras generator."""

import hashlib
import json
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


RANGES = {"minus-one-one": (-1.0, 1.0), "zero-one": (0.0, 1.0), "zero-255": (0.0, 255.0)}


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _as_pixels(output, batch_size, low, high):
    if isinstance(output, (dict, list, tuple)):
        raise ValueError("The generator must return one channels-last image tensor.")
    images = np.asarray(output)
    if images.ndim != 4 or images.shape[0] != batch_size or images.shape[-1] not in (1, 3, 4):
        raise ValueError("Generator output must have shape (batch, height, width, channels), with 1, 3 or 4 channels.")
    if min(images.shape[1:3]) < 1:
        raise ValueError("Generator output has an empty spatial dimension.")
    if images.dtype.kind not in "iuf" and images.dtype.name != "bfloat16":
        raise ValueError("Generator output must contain real pixel values.")
    images = images.astype(np.float32, copy=False)
    if not np.isfinite(images).all():
        raise ValueError("Generator output contains non-finite pixels.")
    tolerance = (high - low) * 1e-6
    if images.min() < low - tolerance or images.max() > high + tolerance:
        raise ValueError(f"Pixels outside [{low}, {high}]. Check the generator value_range.")
    normalized = (np.clip(images, low, high) - low) / (high - low)
    return np.rint(normalized * 255.0).astype(np.uint8)


def sample_generator(model_path, output_dir, *, count, batch_size=32, seed=0,
                     value_range="minus-one-one"):
    """Save exactly count grayscale, RGB or RGBA PNGs and sampling.json in a new directory.

    The model takes one floating-point latent tensor with known non-batch dimensions.
    A seed and latent shape identify the same ordered NumPy PCG64 normal draws for
    every checkpoint and batch size. A stochastic or batch-dependent model may still
    produce different images for the same latents. Pass its serialized .keras file.

    The declared image range is checked before 8-bit quantization. A failed batch
    leaves no partial output directory. The returned dict matches sampling.json.
    """
    _positive_integer(count, "count")
    _positive_integer(batch_size, "batch_size")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if value_range not in RANGES:
        raise ValueError(f"value_range must be one of {tuple(RANGES)}.")
    model_path, output_dir = Path(model_path), Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    if model_path.suffix.lower() != ".keras" or not model_path.is_file():
        raise ValueError(f"Expected a saved .keras generator file: {model_path}")

    import tensorflow as tf

    model = tf.keras.models.load_model(model_path, compile=False)
    inputs = getattr(model, "inputs", None)
    if not inputs or len(inputs) != 1:
        raise ValueError("The generator must expose one symbolic latent input.")
    shape = tuple(inputs[0].shape)
    if len(shape) < 2 or any(d is None or d < 1 for d in shape[1:]):
        raise ValueError("The generator must declare positive, fixed latent dimensions.")
    if not tf.as_dtype(inputs[0].dtype).is_floating:
        raise ValueError("The generator latent input must accept floating-point noise.")
    latent_shape = tuple(int(d) for d in shape[1:])
    fixed_batch = shape[0]
    if fixed_batch is not None and int(fixed_batch) != batch_size:
        raise ValueError(f"This generator requires batch_size={fixed_batch}.")

    model_hash = hashlib.sha256()
    with model_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            model_hash.update(chunk)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    latent_hash = hashlib.sha256()
    low, high = RANGES[value_range]
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gan-samples-", dir=output_dir.parent) as tmp:
        stage = Path(tmp) / "images"
        stage.mkdir()
        image_shape = None
        for start in range(0, count, batch_size):
            n = min(batch_size, count - start)
            noise = rng.standard_normal((n, *latent_shape), dtype=np.float32)
            latent_hash.update(noise.astype("<f4", copy=False).tobytes())
            if fixed_batch is not None and n < fixed_batch:
                noise = np.concatenate((noise, np.zeros((fixed_batch - n, *latent_shape), np.float32)))
            pixels = _as_pixels(model(noise, training=False), len(noise), low, high)
            if image_shape is not None and pixels.shape[1:] != image_shape:
                raise ValueError("Generator image dimensions changed between batches.")
            image_shape = pixels.shape[1:]
            for index, sample in enumerate(pixels[:n], start=start):
                if sample.shape[-1] == 1:
                    sample = sample[:, :, 0]
                Image.fromarray(sample).save(stage / f"{index:08d}.png")

        metadata = {
            "model_file": model_path.name, "model_path": str(model_path.resolve()), "model_sha256": model_hash.hexdigest(),
            "count": int(count), "batch_size": int(batch_size), "seed": int(seed),
            "latent_distribution": "standard normal", "latent_rng": "NumPy PCG64",
            "numpy_version": np.__version__, "tensorflow_version": tf.__version__,
            "latent_shape": list(latent_shape), "latent_sha256": latent_hash.hexdigest(),
            "image_shape": list(image_shape), "value_range": value_range,
        }
        (stage / "sampling.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(output_dir)
    return metadata
