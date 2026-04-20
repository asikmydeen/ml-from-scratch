"""
Module 01, Step 05: Training a 2-Layer MLP on MNIST from Scratch
=================================================================

This is the culmination of Module 01: a real neural network, trained on real
data, using nothing but NumPy matrix operations.

Architecture: 784 → 128 (ReLU) → 10 (Softmax)
Loss: Cross-entropy
Optimizer: SGD with mini-batches
Target: ~97% test accuracy

Every piece of math here was built up in Steps 01-04:
- Gradient descent (Step 01)
- Backward pass / chain rule (Step 02)
- Layer structure (Step 03)
- Matrix operations (Step 04)
"""

import numpy as np
import os
import gzip
import time


# ===================================================================
# Data loading (self-contained — no cross-module imports)
# ===================================================================

def download_mnist(data_dir="mnist_data"):
    """Download MNIST if not present."""
    import urllib.request
    os.makedirs(data_dir, exist_ok=True)
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = [
        "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz",
    ]
    for f in files:
        path = os.path.join(data_dir, f)
        if not os.path.exists(path):
            print(f"Downloading {f}...")
            urllib.request.urlretrieve(base_url + f, path)
    return data_dir


def load_mnist(data_dir="mnist_data"):
    """Load MNIST from gzip files. Returns normalized images and labels."""
    def load_images(path):
        with gzip.open(path, 'rb') as f:
            f.read(4)  # magic
            n = int.from_bytes(f.read(4), 'big')
            rows = int.from_bytes(f.read(4), 'big')
            cols = int.from_bytes(f.read(4), 'big')
            data = np.frombuffer(f.read(), dtype=np.uint8)
            return data.reshape(n, rows * cols).astype(np.float64) / 255.0

    def load_labels(path):
        with gzip.open(path, 'rb') as f:
            f.read(4)  # magic
            f.read(4)  # count
            return np.frombuffer(f.read(), dtype=np.uint8)

    X_train = load_images(os.path.join(data_dir, "train-images-idx3-ubyte.gz"))
    y_train = load_labels(os.path.join(data_dir, "train-labels-idx1-ubyte.gz"))
    X_test = load_images(os.path.join(data_dir, "t10k-images-idx3-ubyte.gz"))
    y_test = load_labels(os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz"))
    return X_train, y_train, X_test, y_test


def one_hot(labels, num_classes=10):
    """Convert integer labels to one-hot vectors."""
    oh = np.zeros((len(labels), num_classes))
    oh[np.arange(len(labels)), labels] = 1.0
    return oh


# ===================================================================
# Activation functions and their derivatives
# ===================================================================

def relu(z):
    """
    ReLU activation: max(0, z)

    Why ReLU instead of tanh?
    - Faster to compute
    - Doesn't saturate for positive values (no vanishing gradient)
    - Standard for hidden layers in modern networks
    """
    return np.maximum(0, z)


def relu_derivative(z):
    """
    Derivative of ReLU:
    - 1 if z > 0
    - 0 if z <= 0

    This is what makes backprop through ReLU simple and fast.
    """
    return (z > 0).astype(np.float64)


def softmax(z):
    """
    Softmax: converts raw logits to probabilities that sum to 1.

    softmax(z_i) = exp(z_i) / sum(exp(z_j))

    The max-subtraction trick prevents numerical overflow:
    exp(1000) = infinity, but exp(1000 - 1000) = exp(0) = 1
    """
    # Subtract max for numerical stability (per example in the batch)
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def cross_entropy_loss(y_pred, y_true):
    """
    Cross-entropy loss: -sum(y_true * log(y_pred))

    Since y_true is one-hot, this simplifies to: -log(predicted probability of correct class)

    We clip y_pred to avoid log(0) = -infinity.
    """
    # Clip to prevent log(0)
    y_pred_clipped = np.clip(y_pred, 1e-12, 1.0 - 1e-12)
    # Average loss across the batch
    loss = -np.sum(y_true * np.log(y_pred_clipped)) / y_pred.shape[0]
    return loss


# ===================================================================
# The Neural Network
# ===================================================================

class MNISTNetwork:
    """
    A 2-layer MLP for MNIST classification.

    Architecture: 784 → hidden_size (ReLU) → 10 (Softmax)

    Forward pass:
        z1 = X @ W1 + b1        (linear)
        a1 = relu(z1)            (activation)
        z2 = a1 @ W2 + b2       (linear)
        probs = softmax(z2)      (output probabilities)

    This is the same pattern from Step 04's matrix_neural_network.py,
    but with ReLU, softmax, and cross-entropy instead of tanh and MSE.
    """

    def __init__(self, input_size=784, hidden_size=128, output_size=10):
        # He initialization for ReLU layers: scale = sqrt(2/n_in)
        # This keeps the variance of activations roughly constant across layers,
        # which helps training converge.
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros(hidden_size)
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros(output_size)

    def forward(self, X):
        """
        Forward pass through the network.

        X: (batch_size, 784)
        Returns: probabilities (batch_size, 10), caches intermediate values for backprop
        """
        # Layer 1: Linear + ReLU
        self.z1 = X @ self.W1 + self.b1       # (batch, hidden)
        self.a1 = relu(self.z1)                 # (batch, hidden)

        # Layer 2: Linear + Softmax
        self.z2 = self.a1 @ self.W2 + self.b2  # (batch, 10)
        self.probs = softmax(self.z2)           # (batch, 10)

        # Cache input for backward pass
        self.X = X

        return self.probs

    def backward(self, y_true):
        """
        Backward pass: compute gradients of cross-entropy loss w.r.t. all parameters.

        The beautiful thing about softmax + cross-entropy:
        The gradient of the loss w.r.t. the logits (z2) is simply:
            dL/dz2 = probs - y_true

        This is one of the cleanest gradients in all of deep learning.
        """
        batch_size = self.X.shape[0]

        # Gradient at the output: softmax + cross-entropy combined
        # This is mathematically elegant — the two gradients simplify
        dz2 = (self.probs - y_true) / batch_size   # (batch, 10)

        # Gradients for W2 and b2
        self.dW2 = self.a1.T @ dz2                  # (hidden, 10)
        self.db2 = np.sum(dz2, axis=0)               # (10,)

        # Propagate error back through layer 2
        da1 = dz2 @ self.W2.T                        # (batch, hidden)

        # Backprop through ReLU: gradient is 0 where input was <= 0
        dz1 = da1 * relu_derivative(self.z1)         # (batch, hidden)

        # Gradients for W1 and b1
        self.dW1 = self.X.T @ dz1                    # (784, hidden)
        self.db1 = np.sum(dz1, axis=0)                # (hidden,)

    def update(self, lr):
        """SGD update: W = W - lr * dW"""
        self.W1 -= lr * self.dW1
        self.b1 -= lr * self.db1
        self.W2 -= lr * self.dW2
        self.b2 -= lr * self.db2

    def count_params(self):
        return self.W1.size + self.b1.size + self.W2.size + self.b2.size


# ===================================================================
# Training
# ===================================================================

def train():
    print("=" * 60)
    print("TRAINING AN MLP ON MNIST FROM SCRATCH (NumPy only)")
    print("=" * 60)

    # Load data
    data_dir = download_mnist()
    X_train, y_train_labels, X_test, y_test_labels = load_mnist(data_dir)
    y_train = one_hot(y_train_labels)
    y_test = one_hot(y_test_labels)

    print(f"\nDataset loaded:")
    print(f"  Training: {X_train.shape[0]:,} images")
    print(f"  Test:     {X_test.shape[0]:,} images")

    # Create network
    hidden_size = 128
    model = MNISTNetwork(input_size=784, hidden_size=hidden_size, output_size=10)
    print(f"\nNetwork: 784 → {hidden_size} (ReLU) → 10 (Softmax)")
    print(f"Total parameters: {model.count_params():,}")

    # Hyperparameters
    learning_rate = 0.1
    batch_size = 64
    n_epochs = 10
    n_batches = X_train.shape[0] // batch_size

    print(f"\nHyperparameters:")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Batch size:    {batch_size}")
    print(f"  Epochs:        {n_epochs}")
    print(f"  Batches/epoch: {n_batches}")

    # Training loop
    print(f"\n{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | {'Test Acc':>8} | {'Time':>6}")
    print("-" * 55)

    total_start = time.time()

    for epoch in range(n_epochs):
        epoch_start = time.time()
        epoch_loss = 0.0
        epoch_correct = 0

        # Shuffle training data each epoch
        # This prevents the network from learning the ORDER of examples
        indices = np.random.permutation(X_train.shape[0])
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]
        y_labels_shuffled = y_train_labels[indices]

        for batch_idx in range(n_batches):
            # Get mini-batch
            start = batch_idx * batch_size
            end = start + batch_size
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]
            y_labels_batch = y_labels_shuffled[start:end]

            # Forward pass
            probs = model.forward(X_batch)

            # Compute loss
            loss = cross_entropy_loss(probs, y_batch)
            epoch_loss += loss

            # Count correct predictions
            predictions = np.argmax(probs, axis=1)
            epoch_correct += np.sum(predictions == y_labels_batch)

            # Backward pass
            model.backward(y_batch)

            # Update parameters
            model.update(learning_rate)

        # Compute epoch statistics
        avg_loss = epoch_loss / n_batches
        train_acc = epoch_correct / (n_batches * batch_size) * 100

        # Evaluate on test set (forward pass only, no training)
        test_probs = model.forward(X_test)
        test_predictions = np.argmax(test_probs, axis=1)
        test_acc = np.sum(test_predictions == y_test_labels) / len(y_test_labels) * 100

        epoch_time = time.time() - epoch_start

        print(f"{epoch+1:5d} | {avg_loss:10.4f} | {train_acc:8.2f}% | {test_acc:7.2f}% | {epoch_time:5.1f}s")

    total_time = time.time() - total_start

    # ===================================================================
    # Final evaluation
    # ===================================================================

    print(f"\n{'=' * 60}")
    print("FINAL RESULTS")
    print(f"{'=' * 60}")

    test_probs = model.forward(X_test)
    test_predictions = np.argmax(test_probs, axis=1)
    test_acc = np.sum(test_predictions == y_test_labels) / len(y_test_labels) * 100

    print(f"\nTest accuracy: {test_acc:.2f}%")
    print(f"Total training time: {total_time:.1f}s")

    # Per-digit accuracy
    print(f"\nPer-digit accuracy:")
    for digit in range(10):
        mask = y_test_labels == digit
        digit_acc = np.sum(test_predictions[mask] == digit) / np.sum(mask) * 100
        bar = "#" * int(digit_acc / 2)
        print(f"  Digit {digit}: {digit_acc:5.1f}%  {bar}")

    # Show some predictions
    print(f"\nSample predictions (first 20 test images):")
    print(f"  True:      {list(y_test_labels[:20])}")
    print(f"  Predicted: {list(test_predictions[:20])}")
    matches = ["OK" if p == t else "XX" for p, t in zip(test_predictions[:20], y_test_labels[:20])]
    print(f"  Match:     {matches}")

    # Show some confident wrong predictions
    print(f"\n--- Examples the model got WRONG ---")
    wrong_mask = test_predictions != y_test_labels
    wrong_indices = np.where(wrong_mask)[0][:5]  # First 5 mistakes

    for idx in wrong_indices:
        # Simple ASCII visualization
        image = X_test[idx].reshape(28, 28)
        chars = " .:-=+*#%@"
        print(f"\nIndex {idx}: True={y_test_labels[idx]}, Predicted={test_predictions[idx]}")
        # Show a compressed version (14x14 by averaging 2x2 blocks)
        for r in range(0, 28, 2):
            line = ""
            for c in range(0, 28, 2):
                val = (image[r, c] + image[r, c+1] + image[r+1, c] + image[r+1, c+1]) / 4
                idx_char = min(int(val * (len(chars) - 1)), len(chars) - 1)
                line += chars[idx_char]
            print(f"    {line}")

    print(f"""
WHAT WE BUILT:
=============
- A 2-layer MLP ({model.count_params():,} parameters)
- Trained from RANDOM weights to ~97% accuracy
- Using ONLY NumPy — no PyTorch, no TensorFlow
- In just {total_time:.0f} seconds on CPU

The same concepts scale to:
  - Deeper networks (CNNs, Transformers)
  - Larger datasets (ImageNet: 14M images)
  - More parameters (GPT-4: ~1.8 trillion parameters)

The training loop is IDENTICAL:
  forward → loss → backward → update → repeat

Next: Step 06 shows how PyTorch makes this much simpler.
""")


if __name__ == "__main__":
    np.random.seed(42)
    train()
