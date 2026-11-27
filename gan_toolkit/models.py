"""Small, serializable Keras reference models. TensorFlow is imported on demand."""

from __future__ import annotations


def build_models(latent_dim, image_shape, template="dcgan"):
    """Return (generator, critic). Images are NHWC in [-1, 1]; scores are raw."""
    from tensorflow import keras

    h, w, channels = image_shape
    if min(latent_dim, h, w, channels) < 1:
        raise ValueError("Image dimensions and latent_dim must be positive.")
    if template not in {"mlp", "dcgan"}:
        raise ValueError("template must be 'dcgan' or 'mlp'.")

    L = keras.layers
    noise = keras.Input(shape=(latent_dim,), name="noise")
    image = keras.Input(shape=image_shape, name="image")
    if template == "mlp":
        x = L.Dense(128, activation="relu")(noise)
        x = L.Dense(h * w * channels, activation="tanh")(x)
        generated = L.Reshape(image_shape)(x)
        y = L.Flatten()(image)
        y = L.Dense(128)(y)
        y = L.LeakyReLU(negative_slope=0.2)(y)
    else:
        if h != w or not (8 <= h <= 256) or h & (h - 1):
            raise ValueError("The dcgan template expects square power-of-two images from 8 to 256. "
                             "Use the mlp template or a custom model for other sizes.")
        # Grow from 4x4 while keeping the largest blocks at low resolution.
        stages = h.bit_length() - 3
        width = min(32 * 2 ** (stages - 1), 256)
        x = L.Dense(4 * 4 * width, activation="relu")(noise)
        x = L.Reshape((4, 4, width))(x)
        for _ in range(stages):
            x = L.UpSampling2D(interpolation="nearest")(x)
            x = L.Conv2D(width, 3, padding="same", activation="relu")(x)
            width = max(32, width // 2)
        generated = L.Conv2D(channels, 3, padding="same", activation="tanh")(x)

        y = image
        for i in range(stages):
            y = L.Conv2D(min(32 * 2 ** i, 256), 4, strides=2, padding="same")(y)
            y = L.LeakyReLU(negative_slope=0.2)(y)
        y = L.Flatten()(y)

    scores = L.Dense(1, name="score")(y)
    return (keras.Model(noise, generated, name="generator"),
            keras.Model(image, scores, name="critic"))
