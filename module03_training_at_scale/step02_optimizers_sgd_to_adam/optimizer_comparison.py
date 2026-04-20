"""
Module 03, Step 02: PyTorch Optimizer Comparison
==================================================

Uses PyTorch optimizers on a more challenging problem.
Compares convergence speeds and visualizes optimization paths.
"""

import torch
import torch.nn as nn
import numpy as np
import time


# ===================================================================
# 1. PROBLEM SETUP: Noisy Regression
# ===================================================================

print("=" * 60)
print("PYTORCH OPTIMIZER COMPARISON")
print("=" * 60)

torch.manual_seed(42)
np.random.seed(42)

# Generate a challenging dataset
n_samples = 2000
X = torch.randn(n_samples, 10)  # 10 features
# True function has both linear and nonlinear components
true_w = torch.randn(10, 1)
y = X @ true_w + 0.5 * torch.sin(X[:, :3]).sum(dim=1, keepdim=True) + torch.randn(n_samples, 1) * 0.5

print(f"\nDataset: {n_samples} samples, 10 features")
print(f"Task: noisy regression with nonlinear components")


# ===================================================================
# 2. NETWORK
# ===================================================================

def make_model():
    """Create a fresh model (same architecture each time)."""
    torch.manual_seed(42)  # Same initialization for fair comparison
    return nn.Sequential(
        nn.Linear(10, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )


# ===================================================================
# 3. TRAIN AND COMPARE
# ===================================================================

configs = [
    ("SGD (lr=0.01)", lambda m: torch.optim.SGD(m.parameters(), lr=0.01)),
    ("SGD+Mom (lr=0.01)", lambda m: torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)),
    ("Adam (lr=0.001)", lambda m: torch.optim.Adam(m.parameters(), lr=0.001)),
    ("AdamW (lr=0.001, wd=0.01)", lambda m: torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.01)),
]

n_epochs = 50
batch_size = 128
results = {}
criterion = nn.MSELoss()

print(f"\nTraining for {n_epochs} epochs, batch_size={batch_size}")
print(f"\n{'Optimizer':>30} | {'Final Loss':>10} | {'Best Loss':>10} | {'Time':>6}")
print("-" * 70)

for name, opt_factory in configs:
    model = make_model()
    optimizer = opt_factory(model)
    losses = []

    start = time.time()

    for epoch in range(n_epochs):
        epoch_loss = 0.0
        n_batches = 0

        # Shuffle data each epoch
        perm = torch.randperm(n_samples)
        X_shuffled = X[perm]
        y_shuffled = y[perm]

        for i in range(0, n_samples, batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size]

            pred = model(X_batch)
            loss = criterion(pred, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        losses.append(avg_loss)

    elapsed = time.time() - start
    results[name] = losses
    print(f"{name:>30} | {losses[-1]:10.6f} | {min(losses):10.6f} | {elapsed:5.2f}s")


# ===================================================================
# 4. LOSS CURVE COMPARISON (ASCII)
# ===================================================================

print(f"\n{'=' * 60}")
print("LOSS CURVES")
print("=" * 60)

# Find global min/max for consistent scaling
all_losses = [l for losses in results.values() for l in losses]
global_max = max(all_losses)
global_min = min(all_losses)

# Use log scale for better visualization
import math

def safe_log(x):
    return math.log10(max(x, 1e-10))

log_max = safe_log(global_max)
log_min = safe_log(global_min)

height = 12
width = n_epochs

print(f"\nLog-scale loss over {n_epochs} epochs:")
print(f"(each column = 1 epoch)\n")

symbols = ['#', '*', 'o', '+']

# Print legend
for i, (name, _) in enumerate(results.items()):
    print(f"  {symbols[i]} = {name}")
print()

for row in range(height):
    log_threshold = log_max - (row / (height - 1)) * (log_max - log_min) if log_max != log_min else log_max
    line = f"  {10**log_threshold:8.4f} |"

    for epoch in range(width):
        chars_at_pos = []
        for i, (name, losses) in enumerate(results.items()):
            log_loss = safe_log(losses[epoch])
            if log_loss >= log_threshold - (log_max - log_min) / height:
                if log_loss <= log_threshold + (log_max - log_min) / height:
                    chars_at_pos.append(symbols[i])

        if chars_at_pos:
            line += chars_at_pos[0]
        else:
            line += " "

    print(line)

print(f"  {'':>8} +{'-' * width}")
print(f"  {'':>8}  epoch 0{' ' * (width - 14)}epoch {n_epochs}")


# ===================================================================
# 5. 2D OPTIMIZATION LANDSCAPE
# ===================================================================

print(f"\n{'=' * 60}")
print("2D OPTIMIZATION LANDSCAPE VISUALIZATION")
print("=" * 60)

print("""
Imagine a 2D loss surface (like a topographic map).
Each optimizer traces a different path to the minimum.

We optimize the Rosenbrock function: f(x,y) = (1-x)^2 + 100(y-x^2)^2
This is a classic test — it has a narrow curved valley that's hard to follow.
""")

# Rosenbrock function
def rosenbrock(xy):
    x, y = xy[0], xy[1]
    return (1 - x)**2 + 100 * (y - x**2)**2

# Optimize with different methods
opt_configs_2d = [
    ("SGD (lr=0.0001)", lambda p: torch.optim.SGD(p, lr=0.0001)),
    ("SGD+Mom (lr=0.0001)", lambda p: torch.optim.SGD(p, lr=0.0001, momentum=0.9)),
    ("Adam (lr=0.01)", lambda p: torch.optim.Adam(p, lr=0.01)),
]

n_steps_2d = 500
paths = {}

for name, opt_factory in opt_configs_2d:
    xy = torch.tensor([-1.0, -1.0], requires_grad=True)
    optimizer = opt_factory([xy])
    path = [xy.detach().numpy().copy()]

    for _ in range(n_steps_2d):
        loss = rosenbrock(xy)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        path.append(xy.detach().numpy().copy())

    paths[name] = np.array(path)
    final_loss = rosenbrock(xy).item()
    print(f"  {name:>30}: final pos ({xy[0].item():.4f}, {xy[1].item():.4f}), loss={final_loss:.6f}")

print(f"\nOptimum is at (1.0, 1.0) with loss = 0")

# ASCII visualization of paths
print(f"\nOptimization paths on 2D landscape:")
print(f"  Start: (-1, -1) marked as 'S'")
print(f"  Goal:  ( 1,  1) marked as 'G'")

grid_size = 30
x_range = (-1.5, 1.5)
y_range = (-1.5, 2.0)

grid = [[' ' for _ in range(grid_size)] for _ in range(grid_size)]

# Mark paths
symbols_2d = {'SGD': '.', 'Mom': '+', 'Adam': '*'}
for name, path in paths.items():
    symbol = '*'
    for key, sym in symbols_2d.items():
        if key in name:
            symbol = sym
    for point in path[::5]:  # Every 5th point
        gx = int((point[0] - x_range[0]) / (x_range[1] - x_range[0]) * (grid_size - 1))
        gy = int((point[1] - y_range[0]) / (y_range[1] - y_range[0]) * (grid_size - 1))
        gy = grid_size - 1 - gy  # Flip y
        if 0 <= gx < grid_size and 0 <= gy < grid_size:
            grid[gy][gx] = symbol

# Mark start and goal
sx = int((-1 - x_range[0]) / (x_range[1] - x_range[0]) * (grid_size - 1))
sy = grid_size - 1 - int((-1 - y_range[0]) / (y_range[1] - y_range[0]) * (grid_size - 1))
gx = int((1 - x_range[0]) / (x_range[1] - x_range[0]) * (grid_size - 1))
gy = grid_size - 1 - int((1 - y_range[0]) / (y_range[1] - y_range[0]) * (grid_size - 1))
if 0 <= sx < grid_size and 0 <= sy < grid_size:
    grid[sy][sx] = 'S'
if 0 <= gx < grid_size and 0 <= gy < grid_size:
    grid[gy][gx] = 'G'

for name, sym in symbols_2d.items():
    print(f"  '{sym}' = {name}")
print()
for row in grid:
    print("  " + "".join(row))


# ===================================================================
# Summary
# ===================================================================

print(f"""
{'=' * 60}
KEY OBSERVATIONS
{'=' * 60}

1. Adam converges faster than SGD on most problems
2. SGD+Momentum is significantly better than plain SGD
3. Adam is less sensitive to learning rate choice
4. AdamW adds weight decay for better generalization
5. On the 2D landscape, Adam navigates the curved valley much better

For transformer training:
  - Use AdamW (lr=1e-4 to 3e-4)
  - beta1=0.9, beta2=0.95 (slightly lower than default)
  - weight_decay=0.1
  - With warmup + cosine decay learning rate schedule

Next: Learning rate schedules — adjusting LR during training.
""")
