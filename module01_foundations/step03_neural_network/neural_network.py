"""
Module 1a, Lesson 3: A Neural Network Built on Our Autograd Engine
===================================================================

Now we use the Value class from lesson 2 to build:
1. A Neuron (weighted sum + activation)
2. A Layer (collection of neurons)
3. An MLP (Multi-Layer Perceptron — stacked layers)

Then we TRAIN it to learn a function. From scratch. No PyTorch.
"""

import random
random.seed(42)

# Import our autograd engine (local copy from step02)
from autograd import Value


# ===================================================================
# Building blocks: Neuron → Layer → MLP
# ===================================================================

class Neuron:
    """
    A single neuron: output = activation(w1*x1 + w2*x2 + ... + wn*xn + bias)

    This is the fundamental unit. A neuron:
    1. Takes multiple inputs
    2. Multiplies each by a learned weight
    3. Adds them up (plus a bias)
    4. Passes through an activation function (nonlinearity)
    """

    def __init__(self, n_inputs, nonlinear=True):
        # Initialize weights randomly between -1 and 1
        # These are the LEARNABLE parameters
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_inputs)]
        self.b = Value(0.0)
        self.nonlinear = nonlinear

    def __call__(self, x):
        # w1*x1 + w2*x2 + ... + wn*xn + b
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh() if self.nonlinear else act

    def parameters(self):
        return self.w + [self.b]

    def __repr__(self):
        return f"{'Tanh' if self.nonlinear else 'Linear'}Neuron({len(self.w)})"


class Layer:
    """
    A layer of neurons. Each neuron sees ALL inputs (fully connected).

    If you have 3 inputs and 4 neurons in a layer:
    - Each neuron has 3 weights + 1 bias = 4 parameters
    - The layer has 4 neurons × 4 params = 16 parameters
    - It produces 4 outputs (one per neuron)
    """

    def __init__(self, n_inputs, n_outputs, **kwargs):
        self.neurons = [Neuron(n_inputs, **kwargs) for _ in range(n_outputs)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

    def __repr__(self):
        return f"Layer([{', '.join(str(n) for n in self.neurons)}])"


class MLP:
    """
    Multi-Layer Perceptron: stack of layers.

    MLP(3, [4, 4, 1]) means:
    - Input: 3 values
    - Hidden layer 1: 4 neurons (with tanh activation)
    - Hidden layer 2: 4 neurons (with tanh activation)
    - Output layer: 1 neuron (linear — no activation)

    WHY multiple layers?
    - A single layer can only learn LINEAR relationships (lines/planes)
    - Stacking layers with nonlinear activations lets the network
      learn CURVED, COMPLEX relationships
    - This is the "deep" in "deep learning"
    """

    def __init__(self, n_inputs, layer_sizes):
        sizes = [n_inputs] + layer_sizes
        self.layers = []
        for i in range(len(layer_sizes)):
            # Last layer is linear (no activation) — it's the raw output
            is_last = (i == len(layer_sizes) - 1)
            self.layers.append(Layer(sizes[i], sizes[i + 1], nonlinear=not is_last))

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"MLP([{', '.join(str(layer) for layer in self.layers)}])"


# ===================================================================
# Training: Teach the network to learn a pattern
# ===================================================================

print("=" * 60)
print("TRAINING A NEURAL NETWORK FROM SCRATCH")
print("=" * 60)

# Create a small MLP: 3 inputs → 4 hidden → 4 hidden → 1 output
model = MLP(3, [4, 4, 1])
n_params = len(model.parameters())
print(f"\nModel: {model}")
print(f"Total learnable parameters: {n_params}")

# Training data: we want the network to learn this pattern
# Think of it as: given 3 features, predict a label (+1 or -1)
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0]  # desired targets

print(f"\nTraining data: {len(xs)} examples")
print(f"{'Input':>20} → {'Target':>6}")
for x, y in zip(xs, ys):
    print(f"{str(x):>20} → {y:>6.1f}")

# Training loop
print(f"\n{'Step':>4}  {'Loss':>10}  {'Predictions':>40}")
print("-" * 60)

learning_rate = 0.05

for step in range(50):
    # ----- Forward pass: compute predictions and loss -----
    predictions = [model(x) for x in xs]

    # Loss = mean squared error: average of (prediction - target)^2
    loss = sum((pred - target) ** 2 for pred, target in zip(predictions, ys))

    # ----- Backward pass: compute gradients -----
    # First, zero out gradients from previous step
    for p in model.parameters():
        p.grad = 0.0

    # Compute gradients
    loss.backward()

    # ----- Update: adjust parameters opposite to gradient -----
    for p in model.parameters():
        p.data -= learning_rate * p.grad

    # Print progress
    if step % 5 == 0 or step == 49:
        pred_str = ", ".join(f"{p.data:+.3f}" for p in predictions)
        print(f"{step:4d}  {loss.data:10.6f}  [{pred_str}]")

# Final results
print(f"\n{'=' * 60}")
print("RESULTS")
print(f"{'=' * 60}")
print(f"\n{'Input':>20} → {'Target':>6} | {'Prediction':>10} | {'Correct?':>8}")
print("-" * 60)
final_preds = [model(x) for x in xs]
for x, y, pred in zip(xs, ys, final_preds):
    correct = "✓" if (pred.data > 0) == (y > 0) else "✗"
    print(f"{str(x):>20} → {y:>6.1f} | {pred.data:>10.4f} | {correct:>8}")

print(f"""
WHAT JUST HAPPENED:
==================
1. We created a neural network with {n_params} learnable parameters
2. All parameters started RANDOM — the network knew nothing
3. For each training step:
   a. Forward pass: fed inputs through the network, got predictions
   b. Computed loss: how wrong are the predictions?
   c. Backward pass: computed gradients (how should each parameter change?)
   d. Update: nudged each parameter to reduce the loss
4. After 50 steps, the network learned the correct pattern!

THIS IS THE COMPLETE TRAINING LOOP for ALL neural networks:
   forward → loss → backward → update → repeat

Everything else in deep learning (transformers, CNNs, GANs, diffusion models)
is just this same loop with fancier architectures and loss functions.
""")
