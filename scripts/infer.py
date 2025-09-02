#!/usr/bin/env python3
"""Load the saved model and run inference on a provided image path.

Usage:
  python scripts/infer.py path/to/image.jpg

This script will print the predicted class and probability.
"""
import sys
from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / 'models' / 'best_model.h5'

if not MODEL_PATH.exists():
    print('Model not found:', MODEL_PATH)
    sys.exit(1)

if len(sys.argv) < 2:
    print('Usage: python scripts/infer.py path/to/image.jpg')
    sys.exit(1)

img_path = Path(sys.argv[1])
if not img_path.exists():
    print('Image not found:', img_path)
    sys.exit(1)

model = load_model(str(MODEL_PATH))

# model expects 64x64 RGB input, rescale to [0,1]
img = load_img(str(img_path), target_size=(64,64))
arr = img_to_array(img) / 255.0
arr = np.expand_dims(arr, axis=0)

pred = model.predict(arr)[0][0]
label = 'dog' if pred > 0.5 else 'cat'
print(f'Prediction: {label} (prob={pred:.4f})')
