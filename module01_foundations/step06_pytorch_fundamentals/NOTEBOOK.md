# Step 06: PyTorch Fundamentals

## Prerequisites
- Completed Steps 01-05 (gradients, autograd, MLP, tensors, MNIST)
- Python familiarity
- `pip install torch torchvision` (PyTorch installed)

## The Big Idea

You have now built everything from scratch: an autograd engine, a neural network, matrix operations, and trained on real data. Congratulations -- you understand the fundamentals. Now it is time to use the tools professionals use.

**PyTorch** is an open-source ML framework that does everything we did, but faster, GPU-accelerated, and with a massive ecosystem. The beautiful thing is: you already understand what it does under the hood. PyTorch's `torch.tensor` is our NumPy array with autograd built in. `nn.Module` is our MLP class. `optim.SGD` is our parameter update loop. Nothing is magic anymore.

This step maps every scratch concept to its PyTorch equivalent. By the end, you will rewrite the MNIST classifier in PyTorch and see how much simpler the code becomes -- while understanding exactly what each line does behind the scenes.

## Key Concepts

### 1. torch.Tensor -- Our Value/ndarray, Upgraded

```python
import torch

# Just like np.array, but with autograd built in
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
```

| Our Code | PyTorch | What it does |
|---|---|---|
| `Value(3.0)` | `torch.tensor(3.0, requires_grad=True)` | Scalar with gradient tracking |
| `np.array([1,2,3])` | `torch.tensor([1,2,3])` | Tensor creation |
| `np.random.randn(3,4)` | `torch.randn(3, 4)` | Random normal tensor |
| `a @ b` | `a @ b` or `torch.matmul(a, b)` | Matrix multiply |
| `.shape` | `.shape` | Tensor dimensions |

The key difference: PyTorch tensors can track gradients automatically AND run on GPUs.

### 2. Autograd -- Our backward(), But Better

Remember our `Value` class that built a computation graph and called `backward()`? PyTorch does the same thing, but for entire tensors:

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2 + 3 * x + 1    # y = x^2 + 3x + 1
y.backward()                 # Compute dy/dx
print(x.grad)                # 7.0 (= 2*x + 3 = 2*2 + 3)
```

Same concept as Step 02, but:
- Works on tensors of any size (not just scalars)
- Handles hundreds of operations (conv2d, batch norm, etc.)
- Optimized C++/CUDA code underneath

### 3. nn.Module -- Our MLP Class, Standardized

PyTorch provides `nn.Module` as the base class for all models:

```python
import torch.nn as nn

class MyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(784, 128)   # Same as: W1 @ x + b1
        self.layer2 = nn.Linear(128, 10)    # Same as: W2 @ x + b2

    def forward(self, x):
        x = torch.relu(self.layer1(x))       # ReLU activation
        x = self.layer2(x)                    # Raw logits (no activation)
        return x
```

| Our Code | PyTorch | What it does |
|---|---|---|
| `self.W1 = np.random.randn(784, 128)` | `nn.Linear(784, 128)` | Creates weight matrix + bias |
| `X @ self.W1 + self.b1` | `self.layer1(x)` | Forward through one layer |
| `relu(z)` | `torch.relu(z)` | ReLU activation |
| `model.count_params()` | `sum(p.numel() for p in model.parameters())` | Count parameters |

`nn.Module` gives you: automatic parameter tracking, easy GPU transfer, save/load, and a standard interface.

### 4. Loss Functions

```python
# Our cross-entropy from scratch:
loss = -np.sum(y_true * np.log(y_pred)) / batch_size

# PyTorch (handles softmax + cross-entropy in one stable operation):
criterion = nn.CrossEntropyLoss()
loss = criterion(logits, labels)  # logits are RAW outputs, NOT softmax'd
```

Important: `nn.CrossEntropyLoss` expects **raw logits** (before softmax). It applies softmax internally for numerical stability. This is different from our scratch code where we applied softmax separately.

### 5. Optimizers -- Our Update Loop, Automated

```python
# Our manual update:
for p in [W1, b1, W2, b2]:
    p -= learning_rate * p_grad

# PyTorch:
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
optimizer.zero_grad()    # Clear old gradients
loss.backward()          # Compute new gradients
optimizer.step()         # Update all parameters
```

PyTorch also offers Adam, AdamW, RMSprop, etc. -- all with the same interface. You just swap the optimizer.

### 6. DataLoader -- Automatic Batching and Shuffling

```python
from torch.utils.data import DataLoader, TensorDataset

dataset = TensorDataset(X_tensor, y_tensor)
loader = DataLoader(dataset, batch_size=64, shuffle=True)

for X_batch, y_batch in loader:
    # Automatic batching, shuffling, and iteration
    ...
```

This replaces our manual index slicing and shuffling code.

### 7. GPU Acceleration

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MyMLP().to(device)        # Move model to GPU
X_batch = X_batch.to(device)       # Move data to GPU

# Everything else stays the same — PyTorch handles GPU computation transparently
output = model(X_batch)
```

GPUs are 10-100x faster for matrix operations because they have thousands of cores designed for parallel math. Moving data to GPU with `.to(device)` is all it takes.

## Code Walkthrough

**Files:**
- `pytorch_basics.py` -- Tensor operations, autograd demo, GPU check
- `mnist_pytorch.py` -- MNIST classifier using PyTorch, compare with our scratch version

### pytorch_basics.py

Demonstrates creating tensors, autograd on tensors, gradient computation, and checks for GPU availability. Maps each operation to its scratch equivalent from earlier steps.

### mnist_pytorch.py

Reimplements the MNIST classifier from Step 05 using PyTorch. Same architecture (784 -> 128 -> 10), same training loop concept, but using `nn.Module`, `CrossEntropyLoss`, `optim.Adam`, and `DataLoader`. The code is roughly 3x shorter. Accuracy should be similar or slightly better thanks to Adam optimizer.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module01_foundations/step06_pytorch_fundamentals/
python pytorch_basics.py
python mnist_pytorch.py
```

Note: Requires `pip install torch torchvision`.

## Exercises

### Exercise 1: Compare Training Speed
Time the PyTorch MNIST training vs the NumPy version from Step 05. How much faster is PyTorch on CPU? On GPU (if available)?

### Exercise 2: Try Different Optimizers
Replace `optim.Adam` with `optim.SGD(lr=0.01)` and `optim.SGD(lr=0.01, momentum=0.9)`. Compare convergence speeds.

### Exercise 3: Deeper Network
Add more layers:
```python
self.layer1 = nn.Linear(784, 256)
self.layer2 = nn.Linear(256, 128)
self.layer3 = nn.Linear(128, 10)
```
Does deeper help? What happens with 5 layers?

### Exercise 4: Dropout
Add `nn.Dropout(0.2)` between layers. Does it improve test accuracy? It prevents overfitting by randomly zeroing some activations during training.

### Exercise 5: Learning Rate Finder
Start with a tiny LR (1e-6) and increase it each batch. Plot loss vs LR. The best LR is just before the loss starts increasing.

## Key Takeaway

PyTorch is not magic -- it is a well-engineered implementation of the exact same concepts we built from scratch. `torch.tensor` is our array with autograd. `nn.Module` is our model class. `optim.SGD` is our update loop. The training loop (`forward -> loss -> backward -> step`) is identical. Understanding the scratch version means you understand PyTorch -- and you can now use it to build anything.
