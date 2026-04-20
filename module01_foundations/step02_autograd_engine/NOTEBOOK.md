# Step 02: Building an Autograd Engine from Scratch

## Prerequisites
- Completed Step 01 (understand gradients and gradient descent)
- Basic calculus: what a derivative is, chain rule concept

## The Problem

In Step 01, we **manually wrote** the gradient function `dL/dw = 2(w-3)`. That was easy for one equation. But a neural network has **millions of parameters** and **hundreds of chained operations**. You can't hand-derive gradients for that.

**Automatic differentiation** (autodiff) solves this. It tracks every operation your code performs and automatically computes gradients through the entire chain. This is what PyTorch's `.backward()` does internally.

## Key Concepts

### 1. Computation Graph

Every calculation builds a graph. For `y = (a * b) + c`:

```
a ──┐
    ├── [*] ── tmp ──┐
b ──┘                ├── [+] ── y
              c ─────┘
```

Each node remembers: its value, what created it, and how to compute the local gradient.

### 2. The Chain Rule

If `y = f(g(x))`, then `dy/dx = f'(g(x)) * g'(x)`

In plain English: **multiply the local derivatives at each step.**

Worked example:
```
x = 2
a = x * 3       →  da/dx = 3
b = a + 1        →  db/da = 1
y = b²           →  dy/db = 2b = 2(7) = 14

dy/dx = dy/db × db/da × da/dx
      = 14    × 1     × 3
      = 42
```

### 3. Reverse-Mode Autodiff (Backpropagation)

We compute gradients **backward** — from output to inputs:

```
y.grad = 1.0          (dy/dy = 1, by definition)
b.grad = y.grad × 2b  (chain rule through b²)
a.grad = b.grad × 1   (chain rule through a+1)
x.grad = a.grad × 3   (chain rule through x*3)
```

This is efficient because ONE backward pass gives you gradients for ALL inputs simultaneously. (Forward-mode would need one pass per input.)

### 4. Local Gradient Rules

Each operation has a simple local derivative:

| Operation | Forward | Local Gradient |
|---|---|---|
| `c = a + b` | Addition | `dc/da = 1`, `dc/db = 1` |
| `c = a * b` | Multiply | `dc/da = b`, `dc/db = a` |
| `c = a ^ n` | Power | `dc/da = n * a^(n-1)` |
| `c = tanh(a)` | Tanh | `dc/da = 1 - tanh²(a)` |
| `c = max(0,a)` | ReLU | `dc/da = 1 if a>0, else 0` |

### 5. Gradient Accumulation (+=, not =)

When a value is used **multiple times** in a computation, gradients **add up**:

```python
a = Value(3.0)
b = a + a          # a is used TWICE
# db/da = 1 + 1 = 2 (not just 1)
```

That's why the code uses `self.grad +=` not `self.grad =`.

## Code Walkthrough

**Files:**
- `autograd.py` — The reusable `Value` class (our mini-PyTorch)
- `autograd_demo.py` — Tests and verification against PyTorch

### The Value Class (autograd.py)

The `Value` class has 4 key parts:

```python
class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = data           # The number
        self.grad = 0.0            # Gradient (filled during backward)
        self._backward = lambda: None  # How to propagate gradient
        self._prev = set(_children)    # Parent nodes in the graph
```

**Each operation** (add, mul, pow, tanh) follows the same pattern:
1. Compute the forward result → `out = Value(result)`
2. Define `_backward()` that applies the chain rule
3. Return `out`

**The `backward()` method:**
1. Topological sort — figure out the right order to process nodes
2. Set output gradient to 1.0 (`dy/dy = 1`)
3. Walk in reverse order, calling each node's `_backward()`

### The Demo (autograd_demo.py)

Four tests of increasing complexity:
1. **Simple arithmetic**: `c = a*b + b`, verify `dc/da` and `dc/db`
2. **Chain rule**: `y = x² + 3x - 5`, verify `dy/dx = 2x + 3`
3. **PyTorch comparison**: same computation in both, results match
4. **Neuron**: `tanh(w1*x1 + w2*x2 + b)`, gradients match PyTorch

## How to Run

```bash
cd ~/learning/ml-from-scratch/module1_foundations/step02_autograd_engine

# Run the demo with all 4 tests
python autograd_demo.py

# Or play with autograd interactively
python -c "
from autograd import Value
x = Value(3.0)
y = x ** 2 + x * 5
y.backward()
print(f'x = {x.data}, y = {y.data}, dy/dx = {x.grad}')
# dy/dx = 2x + 5 = 2(3) + 5 = 11
"
```

## Exercises

### Exercise 1: Add a new operation — Sigmoid

The sigmoid function: `sigma(x) = 1 / (1 + e^(-x))`
Its derivative: `d_sigma/dx = sigma(x) * (1 - sigma(x))`

Add a `sigmoid()` method to the Value class in `autograd.py`:
```python
def sigmoid(self):
    import math
    s = 1.0 / (1.0 + math.exp(-self.data))
    out = Value(s, (self,), 'sigmoid')
    def _backward():
        self.grad += out.grad * (s * (1 - s))
    out._backward = _backward
    return out
```

Verify it against PyTorch: `torch.sigmoid(torch.tensor(2.0, requires_grad=True))`

### Exercise 2: Trace the chain rule by hand

For `y = (x * 2 + 1) ** 3` with `x = 1`:
1. Write out each intermediate value
2. Compute dy/dx using the chain rule step by step
3. Verify with our autograd engine

### Exercise 3: Visualize the graph

Add a method to Value that prints the computation graph:
```python
def trace(self, indent=0):
    print("  " * indent + f"{self._op} → {self.data:.4f} (grad={self.grad:.4f})")
    for child in self._prev:
        child.trace(indent + 1)
```

## Key Takeaway

**Automatic differentiation = build a graph during forward pass, walk it backward applying the chain rule.** This is the engine that makes neural network training possible. PyTorch does exactly this, but with tensor (matrix) operations on GPU instead of scalar operations on CPU.

## Connection to PyTorch

| Our Engine | PyTorch Equivalent |
|---|---|
| `Value(data)` | `torch.tensor(data, requires_grad=True)` |
| `value.grad` | `tensor.grad` |
| `value.backward()` | `tensor.backward()` |
| `value._prev` | Internal computation graph |
| `value._backward()` | Registered gradient functions |
