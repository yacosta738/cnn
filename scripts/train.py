#!/usr/bin/env python3
"""Training script that uses the model defined in cnn.py but organizes
training with callbacks, checkpointing and a small CLI.

Usage:
  EPOCHS=3 python scripts/train.py
"""
import os
import math
from pathlib import Path
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'datasets'
MODEL_DIR = ROOT / 'models'
MODEL_DIR.mkdir(exist_ok=True)

# Import the model-building and data pipeline from cnn.py by reusing its content.
# To avoid circular imports, import functions directly from cnn.py after small refactor.
import importlib.util
spec = importlib.util.spec_from_file_location('cnn', str(ROOT / 'cnn.py'))
cnn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cnn)

# cnn defines: classifier, training_set, test_set, steps_per_epoch, validation_steps
classifier = cnn.classifier
training_set = cnn.training_set
test_set = cnn.test_set
steps_per_epoch = cnn.steps_per_epoch
validation_steps = cnn.validation_steps

epochs = int(os.environ.get('EPOCHS', 3))

checkpoint_path = MODEL_DIR / 'best_model.h5'
callbacks = [
    ModelCheckpoint(str(checkpoint_path), monitor='val_accuracy', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True, verbose=1)
]

print(f"Training for {epochs} epochs; checkpoint -> {checkpoint_path}")

history = classifier.fit(
    training_set,
    steps_per_epoch=steps_per_epoch,
    epochs=epochs,
    validation_data=test_set,
    validation_steps=validation_steps,
    callbacks=callbacks
)

print('Training finished. Best model saved to:', checkpoint_path)
