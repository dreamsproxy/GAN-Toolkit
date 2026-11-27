"""A small patch-output critic for the spatial explorer walkthrough."""

from tensorflow import keras

from experimental_model import IMG_SHAPE, c_block, generator


def critic():
    image = keras.Input(IMG_SHAPE, name="image")
    features = c_block(c_block(image, 32), 64)
    field = keras.layers.Conv2D(1, 1, name="patch_scores")(features)
    return keras.Model(image, field, name="spatial_critic")
