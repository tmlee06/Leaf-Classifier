"""Turn an image into a flat row of numbers a classic ML model can use.

This is the heart of "Pass 1" — and where your Computer Vision and Signal
Processing intuition pays off. A model like RandomForest can't eat raw
pixels sensibly; we summarize each image into a handful of meaningful
numbers (a *feature vector*) first.

Three feature groups, cheap and interpretable:
  1. Color histogram  — how much of each color is present (disease changes color)
  2. Channel stats     — mean/std of R, G, B
  3. Edge density      — how "busy" the image is (lesions add edges/texture)
"""

import numpy as np
from skimage.color import rgb2gray
from skimage.filters import sobel


def color_histogram(image, bins=16):
    """Per-channel intensity histogram, concatenated into one vector.

    `bins` buckets per channel x 3 channels = 3*bins numbers. Normalized
    so it describes *proportions*, not raw pixel counts (images differ in size).
    """
    feats = []
    for c in range(3):  # R, G, B
        hist, _ = np.histogram(image[:, :, c], bins=bins, range=(0, 1))
        feats.append(hist / (hist.sum() + 1e-8))
    return np.concatenate(feats)


def channel_stats(image):
    """Mean and standard deviation of each color channel (6 numbers)."""
    means = image.reshape(-1, 3).mean(axis=0)
    stds = image.reshape(-1, 3).std(axis=0)
    return np.concatenate([means, stds])


def edge_density(image):
    """How much edge/texture is in the image (1 number).

    A Sobel filter is exactly the kind of convolution/filtering you saw in
    Signal Processing — here it runs in 2D to find intensity gradients.
    """
    gray = rgb2gray(image)
    edges = sobel(gray)
    return np.array([edges.mean()])


def extract_features(image):
    """Combine all feature groups into a single flat vector for one image."""
    return np.concatenate([
        color_histogram(image),
        channel_stats(image),
        edge_density(image),
    ])


def build_feature_matrix(images):
    """Stack per-image feature vectors into an (n_images, n_features) matrix.

    This matrix is exactly what you'd hand to scikit-learn in your
    Kaggle Intro to ML course: rows = samples, columns = features.
    """
    return np.vstack([extract_features(img) for img in images])
