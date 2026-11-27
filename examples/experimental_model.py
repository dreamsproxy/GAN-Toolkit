"""Edit the blocks and constants here, then train with --model-file pointing here."""

from tensorflow import keras

IMG_SHAPE = (32, 32, 3)
LD = 64
L = keras.layers


def g_block(x, filters):
    x = L.UpSampling2D()(x)
    return L.Conv2D(filters, 3, padding="same", activation="relu")(x)


def c_block(x, filters):
    x = L.Conv2D(filters, 4, strides=2, padding="same")(x)
    return L.LeakyReLU(negative_slope=0.2)(x)


def generator():
    z = keras.Input((LD,), name="latent")
    # Two upsampling blocks multiply both spatial dimensions by four.
    height, width, channels = IMG_SHAPE
    if height % 4 or width % 4:
        raise ValueError("This example uses two upsampling stages; choose H and W divisible by 4.")
    x = L.Dense((height // 4) * (width // 4) * 64, activation="relu")(z)
    x = L.Reshape((height // 4, width // 4, 64))(x)
    x = g_block(x, 64)
    x = g_block(x, 32)
    image = L.Conv2D(channels, 3, padding="same", activation="tanh")(x)
    return keras.Model(z, image, name="generator")


def critic():
    image = keras.Input(IMG_SHAPE, name="image")
    x = c_block(image, 32)
    x = c_block(x, 64)
    score = L.Dense(1)(L.Flatten()(x))
    return keras.Model(image, score, name="critic")
