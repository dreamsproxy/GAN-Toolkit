"""Pass this file to the trainer's model-file option; edit either factory independently."""


def build_generator(latent_dim, image_shape):
    from tensorflow import keras

    height, width, channels = image_shape
    latent = keras.Input(shape=(latent_dim,))
    x = keras.layers.Dense(64, activation="relu")(latent)
    x = keras.layers.Dense(height * width * channels, activation="tanh")(x)
    return keras.Model(latent, keras.layers.Reshape(image_shape)(x))


def build_critic(image_shape):
    from tensorflow import keras

    pixels = keras.Input(shape=image_shape)
    x = keras.layers.Conv2D(32, 3, strides=2, padding="same")(pixels)
    x = keras.layers.LeakyReLU(negative_slope=0.2)(x)
    x = keras.layers.Flatten()(x)
    return keras.Model(pixels, keras.layers.Dense(1)(x))
