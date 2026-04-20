"""
Module 03, Step 03: Learning Rate Schedules
=============================================

Implements and visualizes common learning rate schedules.
Demonstrates why warmup + cosine decay is the standard for transformers.
"""

import torch
import torch.nn as nn
import numpy as np
import math
import time


# ===================================================================
# 1. LEARNING RATE SCHEDULE IMPLEMENTATIONS
# ===================================================================

def constant_lr(step, peak_lr, **kwargs):
    """Constant learning rate. The baseline."""
    return peak_lr


def linear_warmup_constant(step, peak_lr, warmup_steps, **kwargs):
    """Linear warmup then constant."""
    if step < warmup_steps:
        return peak_lr * (step / warmup_steps)
    return peak_lr


def cosine_decay(step, peak_lr, total_steps, min_lr=0, **kwargs):
    """Pure cosine decay (no warmup)."""
    progress = min(step / total_steps, 1.0)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1 + math.cos(math.pi * progress))


def warmup_cosine(step, peak_lr, warmup_steps, total_steps, min_lr=0, **kwargs):
    """
    Linear warmup + cosine decay.
    THE STANDARD for transformer training.

    Phase 1 (warmup): LR linearly increases from 0 to peak_lr
    Phase 2 (decay):  LR follows cosine curve from peak_lr to min_lr
    """
    if step < warmup_steps:
        # Linear warmup
        return peak_lr * (step / warmup_steps)
    else:
        # Cosine decay
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        progress = min(progress, 1.0)
        return min_lr + 0.5 * (peak_lr - min_lr) * (1 + math.cos(math.pi * progress))


def warmup_linear_decay(step, peak_lr, warmup_steps, total_steps, min_lr=0, **kwargs):
    """Linear warmup + linear decay (used by BERT)."""
    if step < warmup_steps:
        return peak_lr * (step / warmup_steps)
    else:
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        progress = min(progress, 1.0)
        return peak_lr + (min_lr - peak_lr) * progress


def step_decay(step, peak_lr, step_size=1000, gamma=0.5, **kwargs):
    """Step decay: reduce LR by gamma every step_size steps."""
    return peak_lr * (gamma ** (step // step_size))


def one_cycle(step, peak_lr, total_steps, **kwargs):
    """
    OneCycleLR: ramp up to peak, then ramp down below initial.
    Popularized by Leslie Smith for fast training.
    """
    # Phase 1: warmup (30% of training)
    warmup_frac = 0.3
    if step < total_steps * warmup_frac:
        progress = step / (total_steps * warmup_frac)
        return peak_lr * 0.1 + (peak_lr - peak_lr * 0.1) * progress
    else:
        # Phase 2: anneal down
        progress = (step - total_steps * warmup_frac) / (total_steps * (1 - warmup_frac))
        return peak_lr * 0.1 + (peak_lr - peak_lr * 0.1) * 0.5 * (1 + math.cos(math.pi * progress))


# ===================================================================
# 2. VISUALIZE ALL SCHEDULES
# ===================================================================

print("=" * 60)
print("LEARNING RATE SCHEDULES")
print("=" * 60)

total_steps = 5000
warmup_steps = 500
peak_lr = 0.001
min_lr = 1e-5

schedules = {
    "Constant":             lambda s: constant_lr(s, peak_lr),
    "Warmup+Constant":      lambda s: linear_warmup_constant(s, peak_lr, warmup_steps),
    "Cosine Decay":         lambda s: cosine_decay(s, peak_lr, total_steps, min_lr),
    "Warmup+Cosine":        lambda s: warmup_cosine(s, peak_lr, warmup_steps, total_steps, min_lr),
    "Warmup+Linear":        lambda s: warmup_linear_decay(s, peak_lr, warmup_steps, total_steps, min_lr),
    "Step Decay":           lambda s: step_decay(s, peak_lr, step_size=1000, gamma=0.5),
    "OneCycleLR":           lambda s: one_cycle(s, peak_lr, total_steps),
}

# Print ASCII visualization for each schedule
print(f"\nConfiguration: peak_lr={peak_lr}, warmup={warmup_steps}, total={total_steps}")

for name, schedule_fn in schedules.items():
    lrs = [schedule_fn(s) for s in range(total_steps)]
    max_lr = max(lrs)

    # ASCII plot
    width = 50
    height = 8
    sampled = [lrs[int(i * total_steps / width)] for i in range(width)]

    print(f"\n{name}:")
    for row in range(height):
        threshold = max_lr * (height - row) / height
        line = f"  {threshold:.5f} |"
        for val in sampled:
            line += "#" if val >= threshold else " "
        print(line)
    print(f"  {'':>9}+{'-' * width}")
    print(f"  {'':>9} 0{' ' * (width - 8)}{total_steps}")


# ===================================================================
# 3. TRAIN WITH DIFFERENT SCHEDULES
# ===================================================================

print(f"\n{'=' * 60}")
print("TRAINING COMPARISON")
print("=" * 60)

# Create a regression dataset
torch.manual_seed(42)
n_samples = 1000
X = torch.randn(n_samples, 20)
true_w = torch.randn(20, 1)
y = X @ true_w + torch.randn(n_samples, 1) * 0.5

def make_model():
    torch.manual_seed(42)
    return nn.Sequential(
        nn.Linear(20, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )

train_steps = 3000
warmup = 300
batch_size = 64
base_lr = 0.003

# Only compare the most relevant schedules
train_schedules = {
    "Constant":        lambda s: constant_lr(s, base_lr),
    "Warmup+Cosine":   lambda s: warmup_cosine(s, base_lr, warmup, train_steps, base_lr * 0.01),
    "Warmup+Linear":   lambda s: warmup_linear_decay(s, base_lr, warmup, train_steps, base_lr * 0.01),
    "OneCycleLR":      lambda s: one_cycle(s, base_lr, train_steps),
}

criterion = nn.MSELoss()

print(f"\nTask: Regression (20D → 64 → 32 → 1)")
print(f"Optimizer: Adam (base_lr={base_lr})")
print(f"Steps: {train_steps}, warmup: {warmup}\n")

print(f"{'Schedule':>20} | {'Final Loss':>10} | {'Best Loss':>10} | {'Step@Best':>10}")
print("-" * 60)

all_losses = {}

for name, schedule_fn in train_schedules.items():
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=base_lr)
    losses = []
    best_loss = float('inf')
    best_step = 0

    for step in range(train_steps):
        # Update learning rate
        lr = schedule_fn(step)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # Mini-batch
        idx = torch.randint(0, n_samples, (batch_size,))
        X_batch, y_batch = X[idx], y[idx]

        # Train step
        pred = model(X_batch)
        loss = criterion(pred, y_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_step = step

    all_losses[name] = losses
    print(f"{name:>20} | {losses[-1]:10.6f} | {best_loss:10.6f} | {best_step:>10}")


# Show loss comparison at key checkpoints
print(f"\nLoss at key steps:")
print(f"{'Schedule':>20} | {'Step 100':>10} | {'Step 500':>10} | {'Step 1000':>10} | {'Step 2000':>10} | {'Final':>10}")
print("-" * 80)
for name, losses in all_losses.items():
    steps_to_show = [100, 500, 1000, 2000, len(losses)-1]
    vals = " | ".join(f"{losses[s]:10.6f}" for s in steps_to_show)
    print(f"{name:>20} | {vals}")


# ===================================================================
# 4. THE IMPORTANCE OF WARMUP
# ===================================================================

print(f"\n{'=' * 60}")
print("WHY WARMUP MATTERS")
print("=" * 60)

# Train with and without warmup at a high learning rate
high_lr = 0.01  # Aggressive LR

print(f"\nUsing aggressive lr={high_lr} with Adam:")

for warmup_val in [0, 100, 500]:
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=high_lr)
    diverged = False

    for step in range(1000):
        # Apply warmup
        if warmup_val > 0 and step < warmup_val:
            lr = high_lr * (step / warmup_val)
        else:
            lr = high_lr
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        idx = torch.randint(0, n_samples, (batch_size,))
        pred = model(X[idx])
        loss = criterion(pred, y[idx])

        if torch.isnan(loss) or loss.item() > 1000:
            diverged = True
            print(f"  warmup={warmup_val:4d} steps: DIVERGED at step {step} (loss={loss.item():.2f})")
            break

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if not diverged:
        print(f"  warmup={warmup_val:4d} steps: Final loss = {loss.item():.6f}")


# ===================================================================
# Summary
# ===================================================================

print(f"""
{'=' * 60}
LEARNING RATE SCHEDULE SUMMARY
{'=' * 60}

The industry standard for transformer training:

    Warmup + Cosine Decay:

    Phase 1 — Linear warmup (1-5% of training):
      LR goes from ~0 to peak_lr
      Why: stabilizes Adam's moment estimates

    Phase 2 — Cosine decay (rest of training):
      LR smoothly decreases to min_lr
      Why: fine-grained convergence near end

Typical values:
  peak_lr:      1e-4 to 6e-4  (depends on model size)
  warmup_steps: 2000          (or 1-5% of total)
  min_lr:       peak_lr / 10  (or 0)
  total_steps:  varies        (one pass through data = 1 epoch)

How to choose peak_lr:
  1. Run LR finder (sweep from 1e-7 to 0.1)
  2. Pick the LR where loss decreases fastest
  3. Or use rule of thumb: smaller models need higher LR

Common mistakes:
  - No warmup with high LR → divergence
  - LR too low → wastes compute
  - LR too high → unstable training
  - No decay → loss plateaus early

Next: Mixed precision training — using fp16/bf16 for speed.
""")
