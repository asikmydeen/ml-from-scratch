"""
Module 1a, Lesson 2: Building an Autograd Engine from Scratch
=============================================================

The Chain Rule (quick refresher):
    If y = f(g(x)), then dy/dx = f'(g(x)) * g'(x)

    In plain English: to find how x affects y through a chain of operations,
    multiply the local derivatives at each step.

Example:
    x = 2
    a = x * 3      → da/dx = 3
    b = a + 1       → db/da = 1
    y = b^2         → dy/db = 2*b = 2*7 = 14

    dy/dx = dy/db * db/da * da/dx = 14 * 1 * 3 = 42

THAT'S what our autograd engine will compute automatically.
"""


class Value:
    """
    A scalar value that tracks its computational history and can compute gradients.

    This is a simplified version of what PyTorch's Tensor does internally.
    """

    def __init__(self, data, _children=(), _op=''):
        self.data = data           # The actual number
        self.grad = 0.0            # Gradient (dL/d_self), accumulated during backward
        self._backward = lambda: None  # Function to propagate gradient to children
        self._prev = set(_children)    # The Values that were used to create this one
        self._op = _op                 # What operation created this (for visualization)

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # ----- Operations -----
    # Each operation:
    # 1. Computes the forward result
    # 2. Defines a _backward() that computes gradients using the chain rule

    def __add__(self, other):
        """Addition: out = self + other"""
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            # d(a+b)/da = 1, d(a+b)/db = 1
            # So gradient flows through unchanged
            self.grad += out.grad * 1.0
            other.grad += out.grad * 1.0
        out._backward = _backward

        return out

    def __mul__(self, other):
        """Multiplication: out = self * other"""
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            # d(a*b)/da = b, d(a*b)/db = a
            # Gradient of one input = out's gradient * the other input
            self.grad += out.grad * other.data
            other.grad += out.grad * self.data
        out._backward = _backward

        return out

    def __pow__(self, other):
        """Power: out = self ** other (other must be a plain number)"""
        assert isinstance(other, (int, float)), "only supporting int/float powers"
        out = Value(self.data ** other, (self,), f'**{other}')

        def _backward():
            # d(a^n)/da = n * a^(n-1)
            self.grad += out.grad * (other * self.data ** (other - 1))
        out._backward = _backward

        return out

    def relu(self):
        """ReLU activation: out = max(0, self)"""
        out = Value(max(0, self.data), (self,), 'ReLU')

        def _backward():
            # d(relu)/da = 1 if a > 0, else 0
            self.grad += out.grad * (1.0 if self.data > 0 else 0.0)
        out._backward = _backward

        return out

    def tanh(self):
        """Tanh activation: out = tanh(self)"""
        import math
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')

        def _backward():
            # d(tanh)/da = 1 - tanh^2(a)
            self.grad += out.grad * (1 - t ** 2)
        out._backward = _backward

        return out

    # ----- Backward Pass -----
    def backward(self):
        """
        Compute gradients for all Values in the computation graph.

        Uses topological sort to process nodes in the right order:
        output first, then work backwards to inputs.
        """
        # Build topological order
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # Start: gradient of output with respect to itself is 1
        self.grad = 1.0

        # Process in reverse topological order (output → inputs)
        for v in reversed(topo):
            v._backward()

    # ----- Helper methods so operations work both ways -----
    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __truediv__(self, other):
        return self * (other ** -1) if isinstance(other, Value) else self * (Value(other) ** -1)


# ===================================================================
# Let's test it!
# ===================================================================

print("=" * 60)
print("TEST 1: Simple arithmetic with automatic gradients")
print("=" * 60)

# Create input values
a = Value(2.0)
b = Value(3.0)

# Forward pass: compute c = a * b + b
c = a * b + b
print(f"a = {a.data}, b = {b.data}")
print(f"c = a * b + b = {c.data}")  # 2*3 + 3 = 9

# Backward pass: compute gradients
c.backward()
print(f"dc/da = {a.grad}")  # d(a*b + b)/da = b = 3.0
print(f"dc/db = {b.grad}")  # d(a*b + b)/db = a + 1 = 3.0


print("\n" + "=" * 60)
print("TEST 2: The chain rule in action")
print("=" * 60)

# Let's trace through a computation step by step
x = Value(2.0)

# y = (x * x) + (x * 3) - 5
# = x^2 + 3x - 5
# dy/dx = 2x + 3 = 2(2) + 3 = 7
y = x * x + x * 3 - 5
print(f"x = {x.data}")
print(f"y = x^2 + 3x - 5 = {y.data}")  # 4 + 6 - 5 = 5

y.backward()
print(f"dy/dx = {x.grad}")  # Should be 7.0
print(f"(Analytical: 2*2 + 3 = 7.0) ✓" if abs(x.grad - 7.0) < 1e-6 else "✗ WRONG!")


print("\n" + "=" * 60)
print("TEST 3: Verify against PyTorch")
print("=" * 60)

import torch

# Same computation in PyTorch
x_torch = torch.tensor(2.0, requires_grad=True)
y_torch = x_torch * x_torch + x_torch * 3 - 5
y_torch.backward()

print(f"Our engine:  dy/dx = {x.grad}")
print(f"PyTorch:     dy/dx = {x_torch.grad.item()}")
print(f"Match: {'✓ YES' if abs(x.grad - x_torch.grad.item()) < 1e-6 else '✗ NO'}")


print("\n" + "=" * 60)
print("TEST 4: Neuron-like computation")
print("=" * 60)

# A single neuron: output = tanh(w1*x1 + w2*x2 + b)
x1 = Value(1.0)
x2 = Value(2.0)
w1 = Value(0.5)
w2 = Value(-0.3)
b = Value(0.1)

# Forward pass
neuron_out = (w1 * x1 + w2 * x2 + b).tanh()
print(f"Inputs:  x1={x1.data}, x2={x2.data}")
print(f"Weights: w1={w1.data}, w2={w2.data}, bias={b.data}")
print(f"Output:  tanh(w1*x1 + w2*x2 + b) = {neuron_out.data:.6f}")

# Backward pass
neuron_out.backward()
print(f"\nGradients (how each parameter affects the output):")
print(f"  d_out/dw1 = {w1.grad:.6f}  (if we increase w1, output changes by this much)")
print(f"  d_out/dw2 = {w2.grad:.6f}")
print(f"  d_out/db  = {b.grad:.6f}")
print(f"  d_out/dx1 = {x1.grad:.6f}  (not a weight, but gradient exists)")
print(f"  d_out/dx2 = {x2.grad:.6f}")

# Verify against PyTorch
x1_t, x2_t = torch.tensor(1.0, requires_grad=True), torch.tensor(2.0, requires_grad=True)
w1_t, w2_t = torch.tensor(0.5, requires_grad=True), torch.tensor(-0.3, requires_grad=True)
b_t = torch.tensor(0.1, requires_grad=True)
out_t = (w1_t * x1_t + w2_t * x2_t + b_t).tanh()
out_t.backward()

print(f"\nPyTorch verification:")
print(f"  dw1: ours={w1.grad:.6f}, torch={w1_t.grad.item():.6f} {'✓' if abs(w1.grad - w1_t.grad.item()) < 1e-5 else '✗'}")
print(f"  dw2: ours={w2.grad:.6f}, torch={w2_t.grad.item():.6f} {'✓' if abs(w2.grad - w2_t.grad.item()) < 1e-5 else '✗'}")
print(f"  db:  ours={b.grad:.6f}, torch={b_t.grad.item():.6f} {'✓' if abs(b.grad - b_t.grad.item()) < 1e-5 else '✗'}")

print("""
KEY TAKEAWAYS:
=============
1. Each Value remembers what created it (the computation graph)
2. Each operation defines how to push gradients backward (local derivatives)
3. backward() walks the graph in reverse, applying the chain rule at each step
4. Our tiny engine produces THE SAME gradients as PyTorch!

This is the foundation of ALL deep learning. PyTorch's autograd is this same idea,
but optimized for tensors (matrices) instead of scalars, running on GPU.

WHAT WE BUILT:
- Forward: compute outputs, build graph
- Backward: walk graph in reverse, chain rule at each node
- This is called "reverse-mode automatic differentiation"
""")
