#!/usr/bin/env python3
"""Scan dataset folders for corrupt or unreadable images and move them to datasets/_corrupt.

Usage:
  python scripts/clean_images.py

This script checks images under:
  datasets/training_set/**/*
  datasets/test_set/**/*

For each image it tries to open and load it with Pillow. If an exception occurs
or the image reports truncated data, the file is moved to
  datasets/_corrupt/<set>/<class>/filename

It prints a summary at the end.
"""
from pathlib import Path
from PIL import Image, ImageFile
import warnings
import shutil
import sys

ImageFile.LOAD_TRUNCATED_IMAGES = False

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / 'datasets'
CORRUPT_DIR = DATASETS / '_corrupt'

TARGET_SUBDIRS = ['training_set', 'test_set']

moved = []
errors = []
checked = 0

for sub in TARGET_SUBDIRS:
    base = DATASETS / sub
    if not base.exists():
        print(f"Warning: {base} does not exist, skipping.")
        continue
    for img_path in base.rglob('*'):
        if img_path.is_file():
            checked += 1
            try:
                # Try opening and loading the image to catch truncated/corrupt files.
                # Treat PIL 'Truncated File Read' warnings as errors so they bubble up
                with warnings.catch_warnings():
                    warnings.filterwarnings('error', message='.*Truncated File Read.*')
                    with Image.open(img_path) as im:
                        im.verify()  # verify only checks file integrity

                # Re-open to ensure it can be fully loaded (some formats require this)
                with warnings.catch_warnings():
                    warnings.filterwarnings('error', message='.*Truncated File Read.*')
                    with Image.open(img_path) as im:
                        im.load()
            except Exception as e:
                # Move the problematic file to the corrupt folder, preserving substructure
                rel = img_path.relative_to(DATASETS)
                dest = CORRUPT_DIR / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.move(str(img_path), str(dest))
                    moved.append((img_path, dest, str(e)))
                    print(f"Moved corrupt image: {img_path} -> {dest} (err: {e})")
                except Exception as me:
                    errors.append((img_path, str(me)))
                    print(f"Failed to move {img_path}: {me}")

print('\nScan complete.')
print(f'Files checked: {checked}')
print(f'Corrupt moved: {len(moved)}')
print(f'Move errors: {len(errors)}')

if len(moved) > 0:
    print('\nExample moved files:')
    for src, dst, err in moved[:10]:
        print(f' - {src} -> {dst}  ({err})')

if len(errors) > 0:
    print('\nErrors while moving:')
    for p, err in errors:
        print(f' - {p}: {err}')

if len(moved) == 0 and len(errors) == 0:
    print('No corrupt images found.')

sys.exit(0)
