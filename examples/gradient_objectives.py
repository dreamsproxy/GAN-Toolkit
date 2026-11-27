"""An example auxiliary generator loss for `gan-toolkit gradients`.

Supply --real with a directory of reference images and --weight channel_mean=0.1.
The built-in adversarial term remains present. Use the weights from your own
training run when diagnosing a checkpoint.
"""

import tensorflow as tf


def loss_terms(*, real, fake, real_output, fake_output):
    if real is None:
        raise ValueError("The channel_mean example requires --real with a directory of images.")
    real_mean = tf.reduce_mean(tf.cast(real, tf.float32), axis=(0, 1, 2))
    fake_mean = tf.reduce_mean(tf.cast(fake, tf.float32), axis=(0, 1, 2))
    return {"channel_mean": tf.reduce_mean(tf.square(fake_mean - real_mean))}
