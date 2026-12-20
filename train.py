"""Train the concrete crack CNN (same architecture as the notebook).

Usage: python train.py <dataset_dir> [epochs]
<dataset_dir> must contain train/, validation/ and test/, each with Negative/ and Positive/.
Label 1 = Positive (crack), so a sigmoid output >= 0.5 means "crack".
"""
import sys
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = (150, 150)
BATCH = 64

data_dir = Path(sys.argv[1])
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 5


def load(split, shuffle):
    ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / split,
        labels="inferred",
        label_mode="binary",
        class_names=["Negative", "Positive"],
        image_size=IMG_SIZE,
        batch_size=BATCH,
        shuffle=shuffle,
        seed=42,
    )
    return ds.map(lambda x, y: (x / 255.0, y)).prefetch(tf.data.AUTOTUNE)


train_ds = load("train", True)
val_ds = load("validation", False)
test_ds = load("test", False)

model = models.Sequential([
    layers.Input(shape=(*IMG_SIZE, 3)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])
model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=2)

loss, acc = model.evaluate(test_ds, verbose=0)
print(f"TEST accuracy: {acc:.4f}  loss: {loss:.4f}")

Path("model").mkdir(exist_ok=True)
model.save("model/concrete_crack_model.keras")
print("Saved model/concrete_crack_model.keras")
