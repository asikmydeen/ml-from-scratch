"""
Module 01, Step 06: MNIST with PyTorch
========================================

Same task as Step 05 (MNIST digit classification), but using PyTorch.
Compare this ~80 lines of model+training code with Step 05's ~200 lines.

Architecture: 784 → 128 (ReLU) → 10
Optimizer: Adam (much better than plain SGD)
DataLoader: handles batching and shuffling automatically

This is what production ML code looks like.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import time
import numpy as np
import os
import gzip


# ===================================================================
# Data loading (same MNIST, converted to PyTorch tensors)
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


def load_mnist_tensors(data_dir="mnist_data"):
    """Load MNIST and return PyTorch tensors."""
    def load_images(path):
        with gzip.open(path, 'rb') as f:
            f.read(16)  # Skip header
            data = np.frombuffer(f.read(), dtype=np.uint8)
            return torch.tensor(data.reshape(-1, 784).astype(np.float32) / 255.0)

    def load_labels(path):
        with gzip.open(path, 'rb') as f:
            f.read(8)  # Skip header
            data = np.frombuffer(f.read(), dtype=np.uint8)
            return torch.tensor(data.astype(np.int64))

    X_train = load_images(os.path.join(data_dir, "train-images-idx3-ubyte.gz"))
    y_train = load_labels(os.path.join(data_dir, "train-labels-idx1-ubyte.gz"))
    X_test = load_images(os.path.join(data_dir, "t10k-images-idx3-ubyte.gz"))
    y_test = load_labels(os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz"))
    return X_train, y_train, X_test, y_test


# ===================================================================
# Model Definition — Compare with Step 05's MNISTNetwork class
# ===================================================================

class MNISTModel(nn.Module):
    """
    Same architecture as Step 05: 784 -> 128 (ReLU) -> 10

    Step 05 (NumPy):                          PyTorch:
    -----------------                         --------
    self.W1 = np.random.randn(784, 128)       self.layer1 = nn.Linear(784, 128)
    self.b1 = np.zeros(128)                   (bias included automatically)
    self.W2 = np.random.randn(128, 10)        self.layer2 = nn.Linear(128, 10)
    self.b2 = np.zeros(10)                    (bias included automatically)

    z1 = X @ self.W1 + self.b1                x = self.layer1(x)
    a1 = relu(z1)                             x = torch.relu(x)
    z2 = a1 @ self.W2 + self.b2              x = self.layer2(x)
    probs = softmax(z2)                       (done by CrossEntropyLoss)
    """

    def __init__(self, hidden_size=128):
        super().__init__()
        self.layer1 = nn.Linear(784, hidden_size)
        self.layer2 = nn.Linear(hidden_size, 10)

    def forward(self, x):
        x = torch.relu(self.layer1(x))  # Hidden layer + ReLU
        x = self.layer2(x)               # Output layer (raw logits)
        return x
        # Note: NO softmax here. CrossEntropyLoss handles it internally.


# ===================================================================
# Training
# ===================================================================

def train():
    print("=" * 60)
    print("MNIST WITH PYTORCH")
    print("=" * 60)

    # Device selection — use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load data
    data_dir = download_mnist()
    X_train, y_train, X_test, y_test = load_mnist_tensors(data_dir)

    # Move data to device
    X_train = X_train.to(device)
    y_train = y_train.to(device)
    X_test = X_test.to(device)
    y_test = y_test.to(device)

    print(f"\nData loaded:")
    print(f"  Training: {X_train.shape}")
    print(f"  Test:     {X_test.shape}")

    # Create DataLoader — handles batching and shuffling automatically
    # In Step 05 we did this manually with np.random.permutation and index slicing
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    # Create model and move to device
    model = MNISTModel(hidden_size=128).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {model}")
    print(f"Total parameters: {total_params:,}")

    # Loss function and optimizer
    # CrossEntropyLoss combines softmax + cross-entropy in one numerically stable operation
    # In Step 05 we implemented softmax and cross-entropy separately
    criterion = nn.CrossEntropyLoss()

    # Adam optimizer — much better than plain SGD
    # It adapts the learning rate for each parameter individually
    # We'll study optimizers in detail in Module 03
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    n_epochs = 10

    print(f"\nHyperparameters:")
    print(f"  Optimizer:     Adam (lr=0.001)")
    print(f"  Batch size:    64")
    print(f"  Epochs:        {n_epochs}")

    print(f"\n{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | {'Test Acc':>8} | {'Time':>6}")
    print("-" * 55)

    total_start = time.time()

    for epoch in range(n_epochs):
        epoch_start = time.time()

        # ---- Training ----
        model.train()  # Set model to training mode
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0

        for X_batch, y_batch in train_loader:
            # Forward pass
            logits = model(X_batch)         # Raw output (before softmax)
            loss = criterion(logits, y_batch)  # Softmax + cross-entropy

            # Backward pass + update
            optimizer.zero_grad()  # Clear gradients from previous step
            loss.backward()        # Compute gradients
            optimizer.step()       # Update parameters

            # Track statistics
            epoch_loss += loss.item() * X_batch.size(0)
            predictions = torch.argmax(logits, dim=1)
            epoch_correct += (predictions == y_batch).sum().item()
            epoch_total += X_batch.size(0)

        avg_loss = epoch_loss / epoch_total
        train_acc = epoch_correct / epoch_total * 100

        # ---- Test set evaluation ----
        # model.train(False) tells PyTorch: no dropout, fixed batch norm, etc.
        model.train(False)
        with torch.no_grad():  # Don't track gradients during evaluation
            test_logits = model(X_test)
            test_predictions = torch.argmax(test_logits, dim=1)
            test_acc = (test_predictions == y_test).sum().item() / len(y_test) * 100

        epoch_time = time.time() - epoch_start
        print(f"{epoch+1:5d} | {avg_loss:10.4f} | {train_acc:8.2f}% | {test_acc:7.2f}% | {epoch_time:5.1f}s")

    total_time = time.time() - total_start

    # ===================================================================
    # Final results
    # ===================================================================

    print(f"\n{'=' * 60}")
    print("FINAL RESULTS")
    print(f"{'=' * 60}")

    model.train(False)
    with torch.no_grad():
        test_logits = model(X_test)
        test_predictions = torch.argmax(test_logits, dim=1)
        test_acc = (test_predictions == y_test).sum().item() / len(y_test) * 100

    print(f"\nTest accuracy: {test_acc:.2f}%")
    print(f"Total training time: {total_time:.1f}s")

    # Per-digit accuracy
    print(f"\nPer-digit accuracy:")
    for digit in range(10):
        mask = y_test == digit
        digit_correct = (test_predictions[mask] == digit).sum().item()
        digit_total = mask.sum().item()
        digit_acc = digit_correct / digit_total * 100
        bar = "#" * int(digit_acc / 2)
        print(f"  Digit {digit}: {digit_acc:5.1f}%  {bar}")

    # Show code comparison
    print(f"""
{'=' * 60}
CODE COMPARISON: NumPy from Scratch vs PyTorch
{'=' * 60}

Step 05 (NumPy -- ~200 lines of model + training):
    # Forward pass -- manual matrix operations
    z1 = X @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    probs = softmax(z2)
    loss = cross_entropy(probs, y_true)

    # Backward pass -- manual gradient computation
    dz2 = (probs - y_true) / batch_size
    dW2 = a1.T @ dz2
    db2 = np.sum(dz2, axis=0)
    da1 = dz2 @ W2.T
    dz1 = da1 * relu_derivative(z1)
    dW1 = X.T @ dz1
    db1 = np.sum(dz1, axis=0)

    # Update -- manual parameter update
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

Step 06 (PyTorch -- ~10 lines of model + training):
    # Forward pass
    logits = model(X_batch)
    loss = criterion(logits, y_batch)

    # Backward pass + Update
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

Same result. Same math. 20x less code.
PyTorch handles: autograd, weight init, softmax stability, Adam optimizer,
                 GPU support, batching, and more.

You built it from scratch. Now you know what every line does.
MODULE 01 COMPLETE. Next: TRANSFORMERS.
""")


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    train()
