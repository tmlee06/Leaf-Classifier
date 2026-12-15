"""Load and preprocess leaf images.

This is your MATLAB Image Processing onramp, in Python: read an image,
resize it to a fixed size, and normalize pixel values to [0, 1].
"""

from pathlib import Path

import numpy as np
from PIL import Image

# Every image gets squished to this size so each one produces the same
# number of features. 128x128 is small enough to be fast, big enough to
# keep the disease spots visible.
IMAGE_SIZE = (128, 128)


def load_image(path, size=IMAGE_SIZE):
    """Load one image as a normalized float array of shape (H, W, 3).

    Pixel values come back in [0, 1] instead of [0, 255] — models behave
    better when inputs are on a small, consistent scale.
    """
    img = Image.open(path).convert("RGB").resize(size)
    return np.asarray(img, dtype=np.float32) / 255.0


def load_dataset(data_dir, size=IMAGE_SIZE, per_class=None):
    """Walk a folder of class subdirectories and load every image.

    Expects the PlantVillage layout:  data_dir/<label>/<image>.jpg

    Returns
    -------
    images : list[np.ndarray]   each (H, W, 3), normalized
    labels : list[str]          the subfolder name for each image

    Set ``per_class`` to a small number (e.g. 50) while developing so you
    aren't loading all 54k images every time you test the pipeline.
    """
    data_dir = Path(data_dir)
    images, labels = [], []

    for class_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        files = sorted(
            f for f in class_dir.iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if per_class is not None:
            files = files[:per_class]

        for f in files:
            images.append(load_image(f, size))
            labels.append(class_dir.name)

    return images, labels
