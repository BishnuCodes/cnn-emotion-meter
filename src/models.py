"""
models.py - the three CNN versions compared in this project.
All three are built from scratch (random initial weights, NO pretrained model).

Input:  48x48x1 grayscale face, pixel values 0..255
Output: 3 probabilities (softmax) for [happy, neutral, sad]

  A  baseline     3 conv blocks (1 conv each), no BatchNorm, no Dropout, no augmentation
  B  regularized  same layers as A + BatchNorm + Dropout + data augmentation
  C  final        deeper: 4 blocks x 2 convs (32->64->128->256 filters)
                  + BatchNorm + Dropout + augmentation (+ class weights in train.py)
"""
from tensorflow import keras
from tensorflow.keras import layers

IMG = 48
NUM_CLASSES = 3


def augmentation():
    """Random changes applied ONLY during training, so the network sees a slightly
    different face every epoch (helps against overfitting). Switched off automatically
    at test time / in the exported model."""
    return keras.Sequential([
        layers.RandomFlip("horizontal"),            # a mirrored smile is still a smile
        layers.RandomRotation(0.08),                # about +-15 degrees head tilt
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.08, 0.08),       # face not perfectly centred
        layers.RandomContrast(0.2),                 # different lighting
    ], name="augmentation")


def build_baseline():
    inp = keras.Input((IMG, IMG, 1), name="face")
    x = layers.Rescaling(1.0 / 255)(inp)                        # 0..255 -> 0..1
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(x)                            # 48->24->12->6
    x = layers.Flatten()(x)                                     # 6*6*128 = 4608 values
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inp, out, name="A_baseline")


def build_regularized():
    inp = keras.Input((IMG, IMG, 1), name="face")
    x = augmentation()(inp)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inp, out, name="B_regularized")


def build_final():
    inp = keras.Input((IMG, IMG, 1), name="face")
    x = augmentation()(inp)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128, 256):                          # 48->24->12->6->3
        for _ in range(2):                                      # two 3x3 convs = 5x5 view
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)
    x = layers.Flatten()(x)                                     # 3*3*256 = 2304 values
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inp, out, name="C_final")


BUILDERS = {"A_baseline": build_baseline,
            "B_regularized": build_regularized,
            "C_final": build_final}


def build(name):
    return BUILDERS[name]()


if __name__ == "__main__":
    for name in BUILDERS:
        m = build(name)
        m.summary()
        print(f"{name}: {m.count_params():,} parameters\n")
