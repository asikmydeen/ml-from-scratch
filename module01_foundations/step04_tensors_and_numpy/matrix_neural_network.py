"""
Module 01, Step 04: Neural Network with NumPy Matrix Operations
================================================================

In Step 03, we built an MLP using our scalar Value class — one number at a time.
Now we rebuild the SAME network using NumPy matrix operations.

Same architecture: 3 inputs → 4 hidden → 4 hidden → 1 output
Same training data: 4 examples with targets [+1, -1, -1, +1]
Same result: but with matrix multiplies instead of scalar loops.

This is exactly how real frameworks (PyTorch, TensorFlow) work internally.

Key insight: A layer's forward pass is just:
    output = activation(X @ W + b)
where X is the input matrix, W is the weight matrix, b is the bias vector.
"""

import numpy as np

np.random.seed(42)


# ===================================================================
# Network architecture using matrices
# ===================================================================

class MatrixMLP:
    """
    A Multi-Layer Perceptron using NumPy matrix operations.

    Compare with Step 03's MLP:
    - Step 03: Loop over neurons, each does w1*x1 + w2*x2 + ... + b
    - Here:    One matrix multiply does ALL neurons at once

    Layer math:
        output = tanh(X @ W + b)
    where:
        X: (batch_size, n_inputs) — all inputs stacked as rows
        W: (n_inputs, n_outputs)  — weight matrix
        b: (n_outputs,)           — bias vector (broadcasts across batch)
    """

    def __init__(self, layer_sizes):
        """
        layer_sizes: list like [3, 4, 4, 1]
        meaning: 3 inputs → 4 hidden → 4 hidden → 1 output
        """
        self.weights = []
        self.biases = []
        self.n_layers = len(layer_sizes) - 1

        for i in range(self.n_layers):
            n_in = layer_sizes[i]
            n_out = layer_sizes[i + 1]

            # Xavier initialization: scale weights by sqrt(2 / (n_in + n_out))
            # This helps training converge — prevents signals from exploding or vanishing
            scale = np.sqrt(2.0 / (n_in + n_out))
            W = np.random.randn(n_in, n_out) * scale
            b = np.zeros(n_out)

            self.weights.append(W)
            self.biases.append(b)

    def forward(self, X):
        """
        Forward pass: push data through all layers.

        X: shape (batch_size, n_inputs)
        Returns: output of shape (batch_size, output_size), plus cached values for backprop
        """
        # We cache intermediate values for the backward pass
        # (we need them to compute gradients)
        self.cache = {'inputs': [X]}  # Input to each layer
        self.cache['pre_activation'] = []  # Values before activation

        current = X
        for i in range(self.n_layers):
            # Linear transformation: Z = X @ W + b
            Z = current @ self.weights[i] + self.biases[i]
            self.cache['pre_activation'].append(Z)

            # Activation: tanh for hidden layers, linear for output layer
            if i < self.n_layers - 1:
                # Hidden layer: apply tanh activation
                current = np.tanh(Z)
            else:
                # Output layer: no activation (linear)
                current = Z

            self.cache['inputs'].append(current)

        return current

    def backward(self, y_pred, y_true):
        """
        Backward pass: compute gradients of the loss w.r.t. all weights and biases.

        Loss = mean squared error = (1/N) * sum((y_pred - y_true)^2)

        This is the matrix version of what our autograd engine did automatically.
        Here we compute the gradients manually using the chain rule.
        """
        batch_size = y_pred.shape[0]

        # Gradient of MSE loss w.r.t. predictions
        # d(loss)/d(y_pred) = 2 * (y_pred - y_true) / batch_size
        dL_dout = 2 * (y_pred - y_true) / batch_size

        self.grad_weights = []
        self.grad_biases = []

        # Walk backwards through layers
        delta = dL_dout  # "error signal" flowing backwards

        for i in range(self.n_layers - 1, -1, -1):
            # If this is a hidden layer, we need to backprop through tanh
            if i < self.n_layers - 1:
                # Derivative of tanh: d(tanh(z))/dz = 1 - tanh(z)^2
                tanh_out = self.cache['inputs'][i + 1]  # tanh was already applied
                delta = delta * (1 - tanh_out ** 2)

            # Gradient of weights: dL/dW = X.T @ delta
            # This is the matrix version of: for each weight, gradient = input * delta
            layer_input = self.cache['inputs'][i]
            dW = layer_input.T @ delta

            # Gradient of biases: dL/db = sum(delta, axis=0)
            # Sum across batch dimension (each example contributes to the gradient)
            db = np.sum(delta, axis=0)

            # Store gradients (in reverse order, we'll flip later)
            self.grad_weights.insert(0, dW)
            self.grad_biases.insert(0, db)

            # Propagate error to previous layer: delta = delta @ W.T
            delta = delta @ self.weights[i].T

    def update(self, learning_rate):
        """Apply gradient descent: W = W - lr * dW"""
        for i in range(self.n_layers):
            self.weights[i] -= learning_rate * self.grad_weights[i]
            self.biases[i] -= learning_rate * self.grad_biases[i]

    def count_parameters(self):
        """Count total learnable parameters."""
        total = 0
        for W, b in zip(self.weights, self.biases):
            total += W.size + b.size
        return total


# ===================================================================
# Training
# ===================================================================

print("=" * 60)
print("MATRIX NEURAL NETWORK (NumPy)")
print("=" * 60)

# Same training data as Step 03
X_train = np.array([
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
])
y_train = np.array([
    [1.0],
    [-1.0],
    [-1.0],
    [1.0],
])
# Note: y_train is (4, 1) — column vector, so matrix math works cleanly

# Create model: 3 → 4 → 4 → 1 (same architecture as Step 03)
model = MatrixMLP([3, 4, 4, 1])

print(f"\nArchitecture: 3 → 4 → 4 → 1")
print(f"Total parameters: {model.count_parameters()}")
print(f"\nWeight shapes:")
for i, (W, b) in enumerate(zip(model.weights, model.biases)):
    layer_type = "Hidden" if i < model.n_layers - 1 else "Output"
    print(f"  Layer {i+1} ({layer_type}): W {W.shape}, b {b.shape} — {W.size + b.size} params")

print(f"\nTraining data:")
print(f"  X shape: {X_train.shape} (4 examples, 3 features)")
print(f"  y shape: {y_train.shape} (4 targets)")

# Training loop
learning_rate = 0.1
n_steps = 200

print(f"\nTraining for {n_steps} steps with learning_rate={learning_rate}")
print(f"\n{'Step':>4}  {'Loss':>10}  {'Predictions':>40}")
print("-" * 60)

for step in range(n_steps):
    # ----- Forward pass -----
    y_pred = model.forward(X_train)

    # ----- Compute loss (MSE) -----
    loss = np.mean((y_pred - y_train) ** 2)

    # ----- Backward pass -----
    model.backward(y_pred, y_train)

    # ----- Update parameters -----
    model.update(learning_rate)

    # Print progress
    if step % 20 == 0 or step == n_steps - 1:
        pred_str = ", ".join(f"{p[0]:+.3f}" for p in y_pred)
        print(f"{step:4d}  {loss:10.6f}  [{pred_str}]")


# ===================================================================
# Results
# ===================================================================

print(f"\n{'=' * 60}")
print("RESULTS")
print("=" * 60)

y_final = model.forward(X_train)
print(f"\n{'Input':>20} → {'Target':>6} | {'Prediction':>10} | {'Correct?':>8}")
print("-" * 60)
for x, y, pred in zip(X_train, y_train, y_final):
    correct = "YES" if (pred[0] > 0) == (y[0] > 0) else "NO"
    print(f"{str(list(x)):>20} → {y[0]:>6.1f} | {pred[0]:>10.4f} | {correct:>8}")


# ===================================================================
# Comparison: Scalar vs Matrix approach
# ===================================================================

print(f"""
{'=' * 60}
SCALAR (Step 03) vs MATRIX (This Step) COMPARISON
{'=' * 60}

┌─────────────────┬───────────────────────┬───────────────────────┐
│ Aspect          │ Scalar (Step 03)      │ Matrix (This Step)    │
├─────────────────┼───────────────────────┼───────────────────────┤
│ Forward pass    │ Loop over neurons,    │ One matrix multiply   │
│                 │ each does dot product │ does ALL neurons      │
├─────────────────┼───────────────────────┼───────────────────────┤
│ Backward pass   │ Autograd engine       │ Manual matrix calculus│
│                 │ traces computation    │ (chain rule)          │
│                 │ graph automatically   │                       │
├─────────────────┼───────────────────────┼───────────────────────┤
│ Batch support   │ Loop over examples    │ Matrix handles entire │
│                 │ one at a time         │ batch at once         │
├─────────────────┼───────────────────────┼───────────────────────┤
│ Speed           │ Slow (Python loops)   │ Fast (NumPy C code)   │
├─────────────────┼───────────────────────┼───────────────────────┤
│ Code clarity    │ Very educational      │ Production-style      │
├─────────────────┼───────────────────────┼───────────────────────┤
│ Framework       │ Like micrograd        │ Like PyTorch          │
│ analogy         │                       │ internals             │
└─────────────────┴───────────────────────┴───────────────────────┘

The matrix approach:
- output = X @ W + b            (one line = entire layer forward)
- dW = X.T @ delta              (one line = all weight gradients)
- delta_prev = delta @ W.T      (one line = propagate error back)

This is EXACTLY what PyTorch does under the hood.
Next: Step 05 applies this to REAL data (MNIST handwritten digits).
""")
