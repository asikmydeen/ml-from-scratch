# Step 03: Building a Neural Network from Scratch

## Prerequisites
- Completed Step 01 (gradient descent)
- Completed Step 02 (autograd engine — the `Value` class)

## The Big Idea

We now have an autograd engine that can differentiate any computation automatically. Time to use it to build the thing everyone talks about — a **neural network**.

A neural network is just:
1. A bunch of math operations (multiply, add, activate) organized in layers
2. With learnable parameters (weights and biases)
3. Trained using gradient descent (from Step 01) + autodiff (from Step 02)

That's it. There's no magic.

## Key Concepts

### 1. The Neuron

A single neuron is the atomic unit:

```
inputs: [x1, x2, x3]
weights: [w1, w2, w3]  ← LEARNABLE
bias: b                 ← LEARNABLE

raw = w1*x1 + w2*x2 + w3*x3 + b     (weighted sum)
output = tanh(raw)                     (activation)
```

**Why the activation function (tanh)?**
Without it, stacking layers would just produce another linear function (matrix multiply). The nonlinearity lets the network learn **curved, complex** patterns. It's what makes "deep" learning deep.

```
tanh squashes any value into (-1, +1):
  tanh(0) = 0
  tanh(large positive) → +1
  tanh(large negative) → -1
```

### 2. The Layer

A **layer** is a collection of neurons that all see the same inputs:

```
Layer(3 inputs, 4 neurons):

x1, x2, x3 ──→ Neuron1 ──→ out1
x1, x2, x3 ──→ Neuron2 ──→ out2
x1, x2, x3 ──→ Neuron3 ──→ out3
x1, x2, x3 ──→ Neuron4 ──→ out4
```

Each neuron has its **own** weights — so 4 neurons × (3 weights + 1 bias) = **16 parameters**.

This is called **fully connected** (or "dense") because every input connects to every neuron.

### 3. The MLP (Multi-Layer Perceptron)

Stack layers to get a network:

```
MLP(3, [4, 4, 1]):

Input (3) ──→ Hidden Layer 1 (4 neurons, tanh) ──→ Hidden Layer 2 (4 neurons, tanh) ──→ Output Layer (1 neuron, linear)
```

**Why the output layer is linear (no activation)?**
The output represents the raw prediction. If we applied tanh, the output would be squeezed to (-1, +1) and couldn't represent values outside that range. For classification, we interpret the sign: positive = class A, negative = class B.

### 4. Parameter Count

Our model: MLP(3, [4, 4, 1])

| Layer | Shape | Parameters |
|---|---|---|
| Hidden 1 | 3→4 | 4 neurons × (3 weights + 1 bias) = **16** |
| Hidden 2 | 4→4 | 4 neurons × (4 weights + 1 bias) = **20** |
| Output | 4→1 | 1 neuron × (4 weights + 1 bias) = **5** |
| **Total** | | **41 parameters** |

For context: GPT-3 has **175 billion** parameters. Same idea, much bigger.

### 5. The Training Loop

This is the core algorithm — memorize this pattern:

```python
for step in range(num_steps):
    # 1. FORWARD: compute predictions
    predictions = [model(x) for x in training_data]

    # 2. LOSS: measure how wrong
    loss = sum((pred - target) ** 2 for pred, target in zip(predictions, targets))

    # 3. ZERO GRADIENTS: clear previous step's gradients
    for p in model.parameters():
        p.grad = 0.0

    # 4. BACKWARD: compute gradients (autodiff!)
    loss.backward()

    # 5. UPDATE: nudge parameters downhill
    for p in model.parameters():
        p.data -= learning_rate * p.grad
```

**Every neural network training in existence** is this loop. Transformers, CNNs, diffusion models, reinforcement learning — all of them.

### 6. Loss Function: Mean Squared Error

```
loss = sum of (prediction - target)² for all examples
```

- If prediction = target → loss contribution = 0 (perfect)
- If prediction is far from target → loss contribution is large (bad)
- Squaring ensures: (a) always positive, (b) large errors penalized more

### 7. Why Zero Gradients?

Gradients **accumulate** (+=). If you don't zero them, step 2's gradients add to step 1's, and the values become meaningless. This is a common bug in PyTorch code too.

## Code Walkthrough

**Files:**
- `autograd.py` — Copy of our autograd engine (from step02)
- `neural_network.py` — Neuron, Layer, MLP classes + training loop

### The Training Output Explained

```
Step   Loss        Predictions
   0   5.771844   [+0.938, +0.768, +0.618, +0.840]  ← Random! All positive.
   5   1.164443   [+0.690, -0.526, -0.335, +0.366]  ← Learning! Signs correct.
  49   0.000822   [+1.016, -0.995, -1.000, +0.976]  ← Nearly perfect.
```

Targets were: `[+1, -1, -1, +1]`. The network learned the pattern from scratch.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module1_foundations/step03_neural_network
python neural_network.py
```

Expected output: loss drops from ~5.8 to ~0.001, all 4 predictions match their targets.

## Exercises

### Exercise 1: Change the architecture

Modify the MLP to try different shapes:
```python
# Wider: more neurons per layer
model = MLP(3, [8, 8, 1])

# Deeper: more layers
model = MLP(3, [4, 4, 4, 4, 1])

# Tiny: minimal network
model = MLP(3, [2, 1])
```

Questions to answer:
- Does wider converge faster?
- Does deeper always work better? (Try very deep — what happens?)
- What's the smallest network that still learns all 4 examples?

### Exercise 2: More training data

Add more examples:
```python
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
    [1.5, -0.5, 0.0],   # new
    [-1.0, 2.0, 0.5],   # new
]
ys = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0]
```

Does the network still learn? Do you need more training steps?

### Exercise 3: Learning rate exploration

Try: `0.001`, `0.01`, `0.05`, `0.1`, `0.5`

Plot the loss at each step (or just print). Notice:
- Too small → slow but steady
- Just right → fast convergence
- Too large → loss explodes or oscillates

### Exercise 4: Add ReLU activation

Change the Neuron to use `relu()` instead of `tanh()`:
```python
return act.relu() if self.nonlinear else act
```

Does it still learn? How does the behavior differ?

## Key Takeaway

A neural network is a **composition of simple differentiable operations** (multiply, add, tanh) organized as neurons → layers → network. Training uses the **exact same gradient descent** from Step 01, but our **autograd engine** from Step 02 handles the gradient computation automatically through this entire structure.

## The Map So Far

```
Step 01: Gradient Descent      → "How to learn" (the algorithm)
Step 02: Autograd Engine        → "How to compute gradients" (the machinery)
Step 03: Neural Network         → "What to learn with" (the architecture)
         ↓
Next:    Tensors + Real Data    → "Scale it up" (from toys to MNIST)
```
