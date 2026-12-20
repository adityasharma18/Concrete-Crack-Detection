"""Convert the trained Keras model to TensorFlow Lite for serving.

The web server runs the .tflite model with LiteRT, which needs far less memory
than full TensorFlow (small enough for a 512 MB host).

Usage:
    python export_tflite.py                     # convert only
    python export_tflite.py --check <data_dir>  # convert, then measure test accuracy
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

KERAS_PATH = Path("model/concrete_crack_model.keras")
TFLITE_PATH = Path("model/concrete_crack_model.tflite")
IMG_SIZE = (150, 150)


def convert(float16: bool) -> None:
    model = tf.keras.models.load_model(KERAS_PATH)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if float16:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    TFLITE_PATH.write_bytes(converter.convert())
    print(f"Saved {TFLITE_PATH} ({TFLITE_PATH.stat().st_size / 1e6:.1f} MB)")


def check(data_dir: Path) -> None:
    from ai_edge_litert.interpreter import Interpreter

    interp = Interpreter(model_path=str(TFLITE_PATH))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]["index"]
    out = interp.get_output_details()[0]["index"]

    ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "test", labels="inferred", label_mode="binary",
        class_names=["Negative", "Positive"], image_size=IMG_SIZE,
        batch_size=1, shuffle=False,
    )
    correct = total = 0
    for x, y in ds:
        interp.set_tensor(inp, (x.numpy() / 255.0).astype(np.float32))
        interp.invoke()
        pred = interp.get_tensor(out)[0][0] >= 0.5
        correct += int(pred == bool(y.numpy()[0][0]))
        total += 1
    print(f"TFLite TEST accuracy: {correct / total:.4f} ({correct}/{total})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--float32", action="store_true", help="keep full-precision weights (larger file)")
    ap.add_argument("--check", type=Path, metavar="DATA_DIR", help="dataset folder with a test/ split")
    args = ap.parse_args()
    convert(float16=not args.float32)
    if args.check:
        check(args.check)
