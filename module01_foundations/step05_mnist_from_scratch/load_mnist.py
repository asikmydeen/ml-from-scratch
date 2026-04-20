"""
Module 01, Step 05: Loading and Visualizing MNIST
===================================================

MNIST is a dataset of 70,000 handwritten digit images (0-9).
Each image is 28x28 pixels, grayscale (0=black, 255=white).

This script:
1. Downloads the MNIST dataset
2. Shows the data shapes and statistics
3. Visualizes digits as ASCII art in the terminal
4. Demonstrates one-hot encoding
"""

import numpy as np
import os
import gzip
import urllib.request


# ===================================================================
# 1. DOWNLOAD AND LOAD MNIST
# ===================================================================

def download_mnist(data_dir="mnist_data"):
    """
    Download MNIST dataset files if they don't already exist.
    The dataset is hosted at several mirrors. We use Yann LeCun's original site.
    """
    os.makedirs(data_dir, exist_ok=True)

    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = {
        "train_images": "train-images-idx3-ubyte.gz",
        "train_labels": "train-labels-idx1-ubyte.gz",
        "test_images": "t10k-images-idx3-ubyte.gz",
        "test_labels": "t10k-labels-idx1-ubyte.gz",
    }

    for name, filename in files.items():
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(base_url + filename, filepath)
            print(f"  Saved to {filepath}")
        else:
            print(f"Already have {filename}")

    return data_dir


def load_mnist(data_dir="mnist_data"):
    """
    Load MNIST data from the downloaded gzip files.

    The file format is a custom binary format:
    - Images: magic number, count, rows, cols, then pixel bytes
    - Labels: magic number, count, then label bytes

    Returns:
        X_train: (60000, 784) float64 — pixel values normalized to [0, 1]
        y_train: (60000,) int — digit labels 0-9
        X_test:  (10000, 784) float64
        y_test:  (10000,) int
    """
    def load_images(filepath):
        with gzip.open(filepath, 'rb') as f:
            # Skip the magic number (4 bytes) and dimensions (12 bytes)
            magic = int.from_bytes(f.read(4), 'big')
            n_images = int.from_bytes(f.read(4), 'big')
            n_rows = int.from_bytes(f.read(4), 'big')
            n_cols = int.from_bytes(f.read(4), 'big')
            # Read all pixel data
            data = np.frombuffer(f.read(), dtype=np.uint8)
            # Reshape to (n_images, 784) and normalize to [0, 1]
            return data.reshape(n_images, n_rows * n_cols).astype(np.float64) / 255.0

    def load_labels(filepath):
        with gzip.open(filepath, 'rb') as f:
            magic = int.from_bytes(f.read(4), 'big')
            n_labels = int.from_bytes(f.read(4), 'big')
            return np.frombuffer(f.read(), dtype=np.uint8)

    X_train = load_images(os.path.join(data_dir, "train-images-idx3-ubyte.gz"))
    y_train = load_labels(os.path.join(data_dir, "train-labels-idx1-ubyte.gz"))
    X_test = load_images(os.path.join(data_dir, "t10k-images-idx3-ubyte.gz"))
    y_test = load_labels(os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz"))

    return X_train, y_train, X_test, y_test


# ===================================================================
# 2. VISUALIZE DIGITS AS ASCII ART
# ===================================================================

def digit_to_ascii(image_flat, width=28, height=28):
    """
    Convert a flattened 784-element image to ASCII art.
    Uses different characters for different brightness levels.
    """
    # Characters from darkest (space) to brightest
    chars = " .:-=+*#%@"

    image = image_flat.reshape(height, width)
    lines = []
    for row in image:
        line = ""
        for pixel in row:
            # Map pixel value [0, 1] to character index
            idx = min(int(pixel * (len(chars) - 1)), len(chars) - 1)
            line += chars[idx]
        lines.append(line)
    return "\n".join(lines)


def one_hot_encode(labels, num_classes=10):
    """
    Convert integer labels to one-hot vectors.

    Example: label 3 → [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]

    This is needed because the network outputs 10 numbers (one per class),
    and we need a 10-element target to compare against.
    """
    one_hot = np.zeros((len(labels), num_classes))
    one_hot[np.arange(len(labels)), labels] = 1.0
    return one_hot


# ===================================================================
# MAIN: Download, Load, Explore
# ===================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("MNIST: THE HELLO WORLD OF MACHINE LEARNING")
    print("=" * 60)

    # Download and load
    data_dir = download_mnist()
    X_train, y_train, X_test, y_test = load_mnist(data_dir)

    # Show data shapes
    print(f"\n--- Dataset Statistics ---")
    print(f"Training images: {X_train.shape}  (60,000 images, each 784 pixels)")
    print(f"Training labels: {y_train.shape}  (60,000 labels, each 0-9)")
    print(f"Test images:     {X_test.shape}")
    print(f"Test labels:     {y_test.shape}")
    print(f"\nPixel range: [{X_train.min():.1f}, {X_train.max():.1f}] (normalized from 0-255)")
    print(f"Data type: {X_train.dtype}")

    # Count examples per digit
    print(f"\n--- Examples per digit ---")
    for digit in range(10):
        count = np.sum(y_train == digit)
        print(f"  Digit {digit}: {count:5d} examples  {'#' * (count // 200)}")

    # Show some digits as ASCII art
    print(f"\n--- Sample Digits (ASCII Art) ---")
    # Pick one example of each digit
    for digit in range(10):
        # Find first occurrence of this digit
        idx = np.where(y_train == digit)[0][0]
        print(f"\nDigit: {digit} (index: {idx})")
        print(digit_to_ascii(X_train[idx]))

    # Demonstrate one-hot encoding
    print(f"\n--- One-Hot Encoding ---")
    sample_labels = y_train[:5]
    sample_one_hot = one_hot_encode(sample_labels)
    print(f"Labels:   {sample_labels}")
    print(f"One-hot:")
    for label, oh in zip(sample_labels, sample_one_hot):
        print(f"  {label} → {oh.astype(int)}")

    print(f"""
KEY FACTS ABOUT MNIST:
=====================
- 28 x 28 = 784 pixels per image
- 10 classes (digits 0-9)
- ~6,000 examples per digit
- Pixel values: 0 (black) to 255 (white), we normalize to [0, 1]
- Training set: 60,000 images
- Test set: 10,000 images (NEVER train on these)

State of the art:
  - Linear model:     ~92% accuracy
  - 2-layer MLP:      ~97% accuracy  ← what we'll build in train_mnist.py
  - CNN:              ~99.5% accuracy
  - Human:            ~99.8% accuracy (some digits are genuinely ambiguous)
""")
