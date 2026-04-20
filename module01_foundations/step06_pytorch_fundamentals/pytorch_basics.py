"""
Module 01, Step 06: PyTorch Basics
====================================

This script maps everything we built from scratch to PyTorch equivalents.
After building autograd (Step 02), neural networks (Step 03), and matrix
operations (Step 04) by hand, you'll see that PyTorch is just a polished
version of the same ideas.

Topics:
1. Tensor creation and operations
2. Autograd (automatic differentiation)
3. GPU check and transfer
4. Comparison with our scratch implementations
"""

import torch
import torch.nn as nn
import numpy as np
import time

print("=" * 60)
print("PYTORCH BASICS")
print(f"PyTorch version: {torch.__version__}")
print("=" * 60)


# ===================================================================
# 1. TENSOR CREATION — Same as NumPy, but with autograd
# ===================================================================

print("\n--- 1. Tensor Creation ---")

# From Python lists (like np.array)
a = torch.tensor([1.0, 2.0, 3.0])
print(f"From list:       {a}  dtype={a.dtype}")

# Random tensors (like np.random.randn)
b = torch.randn(2, 3)  # 2x3 matrix, normal distribution
print(f"Random (2x3):\n{b}")

# Zeros, ones, ranges (like np.zeros, np.ones, np.arange)
c = torch.zeros(3, 4)
d = torch.ones(3)
e = torch.arange(0, 10, 2)
print(f"Zeros (3x4):\n{c}")
print(f"Ones (3,):   {d}")
print(f"Range:       {e}")

# From NumPy (back and forth)
np_array = np.array([1.0, 2.0, 3.0])
torch_tensor = torch.from_numpy(np_array)
back_to_np = torch_tensor.numpy()
print(f"\nNumPy → Torch → NumPy: {np_array} → {torch_tensor} → {back_to_np}")

# Key attributes (same names as NumPy)
x = torch.randn(3, 4, 5)
print(f"\nTensor of shape {x.shape}:")
print(f"  .shape = {x.shape}")
print(f"  .dtype = {x.dtype}")
print(f"  .ndim  = {x.ndim}")
print(f"  .numel() = {x.numel()} (total elements)")


# ===================================================================
# 2. TENSOR OPERATIONS — Same as NumPy
# ===================================================================

print("\n" + "=" * 60)
print("2. TENSOR OPERATIONS")
print("=" * 60)

a = torch.tensor([1.0, 2.0, 3.0, 4.0])
b = torch.tensor([10.0, 20.0, 30.0, 40.0])

print(f"\na = {a}")
print(f"b = {b}")
print(f"a + b = {a + b}")
print(f"a * b = {a * b}")          # Element-wise multiply
print(f"a ** 2 = {a ** 2}")
print(f"torch.exp(a) = {torch.exp(a)}")
print(f"torch.log(a) = {torch.log(a)}")

# Matrix multiply — the @ operator works the same way
W = torch.randn(4, 3)  # 4 neurons, 3 inputs each
x = torch.randn(3)     # 3 inputs
output = W @ x          # 4 outputs — one per neuron
print(f"\nMatrix multiply: W ({W.shape}) @ x ({x.shape}) = output ({output.shape})")

# Batch matrix multiply
X = torch.randn(32, 3)   # Batch of 32 inputs, 3 features each
output_batch = X @ W.T    # 32 outputs, 4 neurons each
print(f"Batch: X ({X.shape}) @ W.T ({W.T.shape}) = ({output_batch.shape})")

# Reshape and transpose — same as NumPy
data = torch.arange(12)
reshaped = data.reshape(3, 4)
print(f"\nReshape: {data.shape} → {reshaped.shape}")
print(f"Transpose: {reshaped.shape} → {reshaped.T.shape}")

# Broadcasting — same rules as NumPy
matrix = torch.randn(3, 4)
bias = torch.randn(4)
result = matrix + bias  # bias broadcasts across rows
print(f"\nBroadcast: ({matrix.shape}) + ({bias.shape}) = ({result.shape})")


# ===================================================================
# 3. AUTOGRAD — Our Value class, but for tensors
# ===================================================================

print("\n" + "=" * 60)
print("3. AUTOGRAD (compare with Step 02's Value class)")
print("=" * 60)

# Remember our Value class?
#   x = Value(2.0)
#   y = x ** 2 + 3 * x
#   y.backward()
#   print(x.grad)  # 7.0

# PyTorch does the EXACT same thing:
x = torch.tensor(2.0, requires_grad=True)  # requires_grad=True enables tracking
y = x ** 2 + 3 * x + 1                      # Build computation graph
y.backward()                                  # Compute gradients
print(f"\nx = {x.data}")
print(f"y = x^2 + 3x + 1 = {y.data}")
print(f"dy/dx = 2x + 3 = {x.grad} (at x=2: 2*2+3 = 7)")

# Works on vectors and matrices too — this is the key upgrade from our scalar Value
print(f"\n--- Autograd on vectors ---")
w = torch.randn(3, requires_grad=True)
x = torch.tensor([1.0, 2.0, 3.0])
z = (w * x).sum()  # Dot product
z.backward()
print(f"w = {w.data}")
print(f"x = {x}")
print(f"z = w . x = {z.data:.4f}")
print(f"dz/dw = x = {w.grad}")

# The chain rule works through complex operations automatically
print(f"\n--- Chain rule through multiple operations ---")
x = torch.randn(3, 4, requires_grad=True)
W = torch.randn(4, 2, requires_grad=True)
b = torch.randn(2, requires_grad=True)

# Forward pass (same as our MLP's forward)
z = x @ W + b           # Linear
a = torch.relu(z)       # ReLU activation
loss = a.sum()           # Simple loss

loss.backward()          # ALL gradients computed in one call

print(f"x.grad shape: {x.grad.shape}  (gradient flows back through everything)")
print(f"W.grad shape: {W.grad.shape}")
print(f"b.grad shape: {b.grad.shape}")

# Comparison:
print(f"""
┌────────────────────┬──────────────────────┬────────────────────────┐
│ Step 02 (Scratch)  │ Step 04 (NumPy)      │ PyTorch                │
├────────────────────┼──────────────────────┼────────────────────────┤
│ x = Value(2.0)     │ x = np.array(2.0)    │ x = tensor(2.0,       │
│                    │                      │   requires_grad=True)  │
├────────────────────┼──────────────────────┼────────────────────────┤
│ y = x * x          │ y = x * x            │ y = x * x             │
│ y.backward()       │ dy = 2 * x (manual!) │ y.backward()           │
│ print(x.grad)      │ print(dy)            │ print(x.grad)          │
├────────────────────┼──────────────────────┼────────────────────────┤
│ Scalar only        │ Tensors, no autograd │ Tensors + autograd     │
│ Slow (Python)      │ Fast (C)             │ Fast (C++ / CUDA)      │
└────────────────────┴──────────────────────┴────────────────────────┘
""")


# ===================================================================
# 4. nn.Module — Our MLP class, standardized
# ===================================================================

print("=" * 60)
print("4. nn.Module (compare with Step 03's MLP class)")
print("=" * 60)

class ScratchStyleMLP(nn.Module):
    """
    Our MLP from Step 03/05, rewritten in PyTorch.

    nn.Linear does exactly what we did manually:
        output = input @ weight.T + bias
    """
    def __init__(self):
        super().__init__()
        # nn.Linear(in_features, out_features) creates:
        #   - weight matrix of shape (out_features, in_features)
        #   - bias vector of shape (out_features,)
        # With proper initialization
        self.layer1 = nn.Linear(3, 4)   # Our W1 (3→4) + b1
        self.layer2 = nn.Linear(4, 4)   # Our W2 (4→4) + b2
        self.layer3 = nn.Linear(4, 1)   # Our W3 (4→1) + b3

    def forward(self, x):
        x = torch.tanh(self.layer1(x))  # Hidden 1
        x = torch.tanh(self.layer2(x))  # Hidden 2
        x = self.layer3(x)               # Output (linear)
        return x

model = ScratchStyleMLP()
print(f"\nModel:\n{model}")
print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")

# List all parameters (same as our model.parameters())
print(f"\nParameter details:")
for name, param in model.named_parameters():
    print(f"  {name:20s}  shape={list(param.shape):<12s}  params={param.numel()}")

# Forward pass
x = torch.tensor([[2.0, 3.0, -1.0]])  # One example, 3 features
output = model(x)
print(f"\nForward pass: input {list(x.shape)} → output {list(output.shape)}")
print(f"Output: {output.data}")


# ===================================================================
# 5. OPTIMIZERS — Our update loop, automated
# ===================================================================

print("\n" + "=" * 60)
print("5. OPTIMIZERS")
print("=" * 60)

# Training the same 4 examples from Step 03
X = torch.tensor([
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
])
y = torch.tensor([[1.0], [-1.0], [-1.0], [1.0]])

model = ScratchStyleMLP()
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
loss_fn = nn.MSELoss()

print(f"\nTraining 4 examples with SGD (same as Step 03):")
print(f"{'Step':>4}  {'Loss':>10}")
print("-" * 20)

for step in range(100):
    # Forward
    pred = model(X)
    loss = loss_fn(pred, y)

    # Backward + Update (PyTorch style)
    optimizer.zero_grad()   # Same as: for p in params: p.grad = 0
    loss.backward()          # Same as: loss.backward() in our autograd
    optimizer.step()         # Same as: for p in params: p.data -= lr * p.grad

    if step % 10 == 0 or step == 99:
        print(f"{step:4d}  {loss.item():10.6f}")

final_pred = model(X)
print(f"\nFinal predictions: {[f'{p.item():+.3f}' for p in final_pred]}")
print(f"Targets:           {[f'{t.item():+.3f}' for t in y]}")


# ===================================================================
# 6. GPU CHECK — The speed advantage
# ===================================================================

print("\n" + "=" * 60)
print("6. GPU CHECK")
print("=" * 60)

if torch.cuda.is_available():
    print(f"\nGPU available: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # Speed comparison
    N = 4096
    a_cpu = torch.randn(N, N)
    b_cpu = torch.randn(N, N)
    a_gpu = a_cpu.to("cuda")
    b_gpu = b_cpu.to("cuda")

    # Warmup
    _ = a_gpu @ b_gpu
    torch.cuda.synchronize()

    # CPU timing
    start = time.time()
    for _ in range(5):
        _ = a_cpu @ b_cpu
    cpu_time = (time.time() - start) / 5

    # GPU timing
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(5):
        _ = a_gpu @ b_gpu
    torch.cuda.synchronize()
    gpu_time = (time.time() - start) / 5

    print(f"\n{N}x{N} matrix multiply:")
    print(f"  CPU: {cpu_time*1000:.1f}ms")
    print(f"  GPU: {gpu_time*1000:.1f}ms")
    print(f"  Speedup: {cpu_time/gpu_time:.1f}x")
else:
    print("\nNo GPU available. Using CPU.")
    print("This is fine for learning! GPU becomes essential for large models.")
    print("\nTo check if GPU is available: torch.cuda.is_available()")
    print("To move a tensor to GPU:     tensor.to('cuda')")
    print("To move a model to GPU:      model.to('cuda')")


# ===================================================================
# Summary: Scratch → PyTorch mapping
# ===================================================================

print(f"""
{'=' * 60}
COMPLETE MAPPING: Our Scratch Code → PyTorch
{'=' * 60}

┌─────────────────────────┬──────────────────────────────────────┐
│ Our Scratch Code        │ PyTorch Equivalent                   │
├─────────────────────────┼──────────────────────────────────────┤
│ Value(3.0)              │ torch.tensor(3.0, requires_grad=True)│
│ np.array([1,2,3])       │ torch.tensor([1,2,3])                │
│ np.random.randn(m,n)    │ torch.randn(m, n)                    │
│ A @ B                   │ A @ B                                │
│ np.tanh(x)              │ torch.tanh(x)                        │
│ np.maximum(0, x)        │ torch.relu(x)                        │
├─────────────────────────┼──────────────────────────────────────┤
│ value.backward()        │ loss.backward()                      │
│ value.grad              │ tensor.grad                          │
│ p.grad = 0              │ optimizer.zero_grad()                │
│ p.data -= lr * p.grad   │ optimizer.step()                     │
├─────────────────────────┼──────────────────────────────────────┤
│ class Neuron             │ nn.Linear(in, out)                   │
│ class Layer              │ nn.Linear(in, out) + activation      │
│ class MLP                │ nn.Module subclass                   │
│ model.parameters()       │ model.parameters()                   │
├─────────────────────────┼──────────────────────────────────────┤
│ MSE loss (manual)        │ nn.MSELoss()                         │
│ Cross-entropy (manual)   │ nn.CrossEntropyLoss()                │
│ Softmax (manual)         │ Built into CrossEntropyLoss          │
├─────────────────────────┼──────────────────────────────────────┤
│ Manual batching loop     │ DataLoader(batch_size=64, shuffle=T) │
│ CPU only                 │ model.to('cuda') for GPU             │
└─────────────────────────┴──────────────────────────────────────┘

You built it from scratch. Now you understand what PyTorch does.
Next module: TRANSFORMERS — the architecture behind GPT, BERT, and modern AI.
""")
