"""Directory image inputs and a versioned Keras InceptionV3 feature protocol."""

import operator
from pathlib import Path

import numpy as np


IMAGE_EXTENSIONS = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".webp"})
FEATURE_PROTOCOL = (
    "keras-inceptionv3-imagenet-avg-v1;Pillow:first-frame+EXIF+RGB;"
    "tf.resize:bilinear:299x299:antialias=False;keras.inception_v3.preprocess_input"
)


def image_paths(directory, *, limit=None, seed=0):
    """List images recursively, optionally selecting a repeatable random subset."""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"Image directory does not exist: {root}")
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file())
    if not paths:
        raise ValueError(f"No supported image files in {root}")
    if limit is not None:
        if isinstance(limit, (bool, np.bool_)) or operator.index(limit) < 1:
            raise ValueError("limit must be a positive integer")
        if limit < len(paths):
            indices = np.random.default_rng(seed).choice(len(paths), size=limit, replace=False)
            paths = [paths[i] for i in sorted(indices)]
    return paths


def _pixels(path, mode, size=None):
    from PIL import Image, ImageOps

    try:
        with Image.open(path) as image:
            pixels = ImageOps.exif_transpose(image).convert(mode)
            if size is not None:
                height, width = size
                pixels = pixels.resize((width, height), Image.Resampling.BILINEAR)
            return np.asarray(pixels, dtype=np.uint8)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not decode image {path}: {exc}") from exc


def load_image_batch(paths, size, *, mode="RGB"):
    """Load a float32 [0,255] NHWC batch, resizing in Pillow to (height,width)."""
    if mode not in {"L", "RGB", "RGBA"}:
        raise ValueError("mode must be L, RGB or RGBA")
    if len(size) != 2 or min(size) < 1:
        raise ValueError("size must contain positive height and width")
    images = [_pixels(path, mode, size) for path in paths]
    if not images:
        raise ValueError("Cannot load an empty batch")
    batch = np.asarray(images, dtype=np.float32)
    return batch[..., None] if mode == "L" else batch


def build_inception_model():
    """Build the pooled ImageNet extractor. Keras downloads uncached weights."""
    import tensorflow as tf

    return tf.keras.applications.InceptionV3(
        include_top=False, weights="imagenet", pooling="avg", input_shape=(299, 299, 3)
    )


def extract_features(image_dir, *, batch_size=32, limit=None, seed=0, model=None):
    """Compute pooled (N,2048) float32 features; pass one model to reuse its weights."""
    paths = image_paths(image_dir, limit=limit, seed=seed)
    return extract_image_paths(paths, batch_size=batch_size, model=model)


def extract_image_paths(paths, *, batch_size=32, model=None):
    """Extract features in the given manifest order, including the final partial batch."""
    import tensorflow as tf

    if isinstance(batch_size, (bool, np.bool_)) or operator.index(batch_size) < 1:
        raise ValueError("batch_size must be a positive integer")
    if not len(paths):
        raise ValueError("At least one image is required")
    if model is None:
        model = build_inception_model()
    result = np.empty((len(paths), 2048), dtype=np.float32)
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start:start + batch_size]
        resized = [
            tf.image.resize(_pixels(path, "RGB"), (299, 299), method="bilinear", antialias=False)
            for path in batch_paths
        ]
        inputs = tf.keras.applications.inception_v3.preprocess_input(tf.stack(resized))
        features = np.asarray(model(inputs, training=False))
        if features.shape != (len(batch_paths), 2048) or not np.isfinite(features).all():
            raise ValueError("Extractor returned invalid InceptionV3 features")
        result[start:start + len(batch_paths)] = features
    return result
