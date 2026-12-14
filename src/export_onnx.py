"""
export_onnx.py - convert the trained Keras model to ONNX.
The webcam app then runs it with OpenCV only (no TensorFlow needed on the laptop).

    python src/export_onnx.py --model results/C_final/model.keras --out models/emotion_model.onnx
"""
import argparse
import os

import numpy as np
import tensorflow as tf
from tensorflow import keras
import tf2onnx
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="results/C_final/model.keras")
ap.add_argument("--out", default="models/emotion_model.onnx")
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)

model = keras.models.load_model(args.model)


@tf.function(input_signature=[tf.TensorSpec([None, 48, 48, 1], tf.float32, name="input")])
def infer(x):
    return model(x, training=False)        # training=False -> augmentation and dropout are OFF


tf2onnx.convert.from_function(infer, input_signature=infer.input_signature,
                              opset=13, output_path=args.out)

# check: the ONNX model (run with OpenCV, like the app does) must give the same answer as Keras
x = (np.random.rand(4, 48, 48, 1) * 255).astype("float32")
k = model(x, training=False).numpy()
net = cv2.dnn.readNetFromONNX(args.out)
net.setInput(x)
o = net.forward().reshape(4, 3)
print("max difference Keras vs ONNX (OpenCV):", float(np.abs(k - o).max()))
print("saved", args.out)
