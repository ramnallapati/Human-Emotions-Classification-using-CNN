import tensorflow as tf


def load_and_prep_image(filename, img_shape=255):

    img = tf.io.read_file(filename)

    img = tf.image.decode_image(img, channels=3)

    img = tf.image.resize(img, [img_shape, img_shape])

    img = img / 255.

    img = tf.expand_dims(img, axis=0)

    return img