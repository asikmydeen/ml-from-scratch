"""
Module 03, Step 05: Gradient Accumulation
============================================

Demonstrates that accumulating gradients over multiple micro-batches
is mathematically equivalent to processing one large batch.

Key insight: loss.backward() ADDS to existing gradients.
Call it N times without zero_grad() → gradients from N batches accumulate.
"""

import torch
import torch.nn as nn
import numpy as np
import time


# ===================================================================
# 1. PROVING MATHEMATICAL EQUIVALENCE
# ===================================================================

print("=" * 60)
print("GRADIENT ACCUMULATION: Mathematical Equivalence")
print("=" * 60)

torch.manual_seed(42)

# Simple model
model_large = nn.Linear(10, 1, bias=True)
model_accum = nn.Linear(10, 1, bias=True)

# Copy weights so both models start identical
model_accum.load_state_dict(model_large.state_dict())

# Create data
X = torch.randn(32, 10)
y = torch.randn(32, 1)
criterion = nn.MSELoss()

# ----- Method 1: One large batch of 32 -----
print(f"\n--- Method 1: One batch of 32 ---")
model_large.zero_grad()
pred = model_large(X)
loss = criterion(pred, y)
loss.backward()

grad_large_w = model_large.weight.grad.clone()
grad_large_b = model_large.bias.grad.clone()
print(f"  Loss: {loss.item():.6f}")
print(f"  Weight grad: {grad_large_w.flatten()[:5].tolist()}")
print(f"  Bias grad:   {grad_large_b.item():.6f}")

# ----- Method 2: Four micro-batches of 8 (accumulated) -----
print(f"\n--- Method 2: 4 micro-batches of 8 (accumulated) ---")
accumulation_steps = 4
micro_batch_size = 8  # 4 * 8 = 32 = same effective batch

model_accum.zero_grad()  # Zero once at the start

for i in range(accumulation_steps):
    start_idx = i * micro_batch_size
    end_idx = start_idx + micro_batch_size
    X_micro = X[start_idx:end_idx]
    y_micro = y[start_idx:end_idx]

    pred = model_accum(X_micro)
    loss_micro = criterion(pred, y_micro)

    # CRITICAL: Scale the loss! Since we accumulate 4 times, each
    # contribution should be 1/4 of the total gradient
    scaled_loss = loss_micro / accumulation_steps
    scaled_loss.backward()  # Gradients ACCUMULATE (not replaced)

    print(f"  Micro-batch {i}: loss={loss_micro.item():.6f}, scaled_loss={scaled_loss.item():.6f}")

grad_accum_w = model_accum.weight.grad.clone()
grad_accum_b = model_accum.bias.grad.clone()
print(f"\n  Accumulated weight grad: {grad_accum_w.flatten()[:5].tolist()}")
print(f"  Accumulated bias grad:   {grad_accum_b.item():.6f}")

# ----- Verify they match -----
print(f"\n--- Verification ---")
w_diff = (grad_large_w - grad_accum_w).abs().max().item()
b_diff = (grad_large_b - grad_accum_b).abs().max().item()
print(f"  Max weight gradient difference: {w_diff:.10f}")
print(f"  Max bias gradient difference:   {b_diff:.10f}")
print(f"  Gradients match: {w_diff < 1e-5 and b_diff < 1e-5}")

print("""
The gradients are (nearly) identical!
Small differences are due to floating-point arithmetic order.

This proves: accumulating over 4 micro-batches of 8
           = processing one batch of 32
""")


# ===================================================================
# 2. FULL TRAINING COMPARISON
# ===================================================================

print(f"\n{'=' * 60}")
print("TRAINING COMPARISON: Large Batch vs Accumulated")
print("=" * 60)

torch.manual_seed(42)

# Dataset
n_samples = 2000
X_train = torch.randn(n_samples, 20)
y_train = torch.randn(n_samples, 1)

def make_model():
    torch.manual_seed(42)
    return nn.Sequential(
        nn.Linear(20, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )

criterion = nn.MSELoss()
n_updates = 200  # Number of parameter updates
effective_batch = 128

configs = [
    ("Large batch (128)", 128, 1),
    ("Accumulated (4 x 32)", 32, 4),
    ("Accumulated (8 x 16)", 16, 8),
    ("Accumulated (16 x 8)", 8, 16),
]

print(f"\nAll methods: effective_batch={effective_batch}, {n_updates} updates\n")
print(f"{'Method':>25} | {'Final Loss':>10} | {'Time':>8} | {'Updates':>8}")
print("-" * 60)

all_losses = {}

for name, micro_batch, accum_steps in configs:
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    losses = []

    # Use same random seed for data sampling to make comparison fair
    torch.manual_seed(123)
    start_time = time.time()

    step_count = 0
    data_idx = 0

    for update in range(n_updates):
        optimizer.zero_grad()

        update_loss = 0.0
        for accum_step in range(accum_steps):
            # Get micro-batch (cycle through data)
            idx = torch.randint(0, n_samples, (micro_batch,))
            X_batch = X_train[idx]
            y_batch = y_train[idx]

            # Forward + backward
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            scaled_loss = loss / accum_steps
            scaled_loss.backward()

            update_loss += loss.item() / accum_steps

        # Update parameters
        optimizer.step()
        losses.append(update_loss)

    elapsed = time.time() - start_time
    all_losses[name] = losses

    print(f"{name:>25} | {losses[-1]:10.6f} | {elapsed:7.3f}s | {n_updates:>8}")

# Show that accumulated training converges to same result
print(f"\nLoss at key updates:")
print(f"{'Method':>25} | {'Update 10':>10} | {'Update 50':>10} | {'Update 100':>10} | {'Final':>10}")
print("-" * 75)
for name, losses in all_losses.items():
    vals = [losses[min(u, len(losses)-1)] for u in [10, 50, 100, len(losses)-1]]
    print(f"{name:>25} | {vals[0]:10.6f} | {vals[1]:10.6f} | {vals[2]:10.6f} | {vals[3]:10.6f}")


# ===================================================================
# 3. MEMORY SAVINGS
# ===================================================================

print(f"\n{'=' * 60}")
print("MEMORY SAVINGS")
print("=" * 60)

# Approximate memory calculation
d_model = 768  # Like GPT-2
seq_len = 512
batch_sizes = [8, 32, 128, 512]

print(f"\nModel: d_model={d_model}, seq_len={seq_len}")
print(f"\n{'Micro Batch':>12} | {'Activation Mem':>15} | {'Accum Steps':>12} | {'Effective Batch':>15}")
print("-" * 65)

for bs in batch_sizes:
    # Approximate activation memory per batch
    # Each layer stores: input activations of shape (batch, seq_len, d_model)
    # Assume 12 layers, fp32
    n_layers = 12
    act_mem_bytes = bs * seq_len * d_model * n_layers * 4  # fp32
    act_mem_gb = act_mem_bytes / 1e9

    accum_for_512 = 512 // bs
    print(f"{bs:>12} | {act_mem_gb:>13.2f}GB | {accum_for_512:>12} | {bs * accum_for_512:>15}")


# ===================================================================
# 4. THE COMPLETE PATTERN
# ===================================================================

print(f"\n{'=' * 60}")
print("THE COMPLETE GRADIENT ACCUMULATION PATTERN")
print("=" * 60)

print("""
Standard training loop with gradient accumulation:

    accumulation_steps = 4
    micro_batch_size = effective_batch // accumulation_steps

    for step, (X_batch, y_batch) in enumerate(dataloader):
        # Forward + backward (gradients accumulate)
        loss = criterion(model(X_batch), y_batch)
        loss = loss / accumulation_steps   # <-- Scale the loss!
        loss.backward()

        # Update only every accumulation_steps
        if (step + 1) % accumulation_steps == 0:
            # Optional: gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()
            optimizer.zero_grad()

    # Handle remaining steps at end of epoch
    if (step + 1) % accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()

Key points:
  1. loss / accumulation_steps → keeps gradient magnitude correct
  2. optimizer.zero_grad() only after optimizer.step()
  3. Gradient clipping happens AFTER accumulation, BEFORE step
  4. LR schedule counts optimizer steps, not micro-batch steps

Combined with mixed precision (AMP):

    scaler = GradScaler()

    for step, (X_batch, y_batch) in enumerate(dataloader):
        with autocast():
            loss = criterion(model(X_batch), y_batch)
            loss = loss / accumulation_steps

        scaler.scale(loss).backward()

        if (step + 1) % accumulation_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
""")


# ===================================================================
# Summary
# ===================================================================

print(f"""
{'=' * 60}
GRADIENT ACCUMULATION SUMMARY
{'=' * 60}

What: Process K small batches, accumulate gradients, then update
Why:  Simulate large batch sizes with limited GPU memory
How:  Skip optimizer.zero_grad() for K steps, divide loss by K

Mathematical equivalence:
  Large batch gradient  = (1/N) * sum(all gradients)
  Accumulated gradient  = (1/K) * sum( (1/M) * sum(micro_batch_gradients) )
                        = (1/N) * sum(all gradients)  [same!]

Practical usage:
  - Effective batch 2048, GPU fits 32 → accumulate 64 steps
  - Works with mixed precision, distributed training
  - Standard in ALL large-scale LLM training

Trade-off:
  - Pro: Any effective batch size with limited memory
  - Con: K times slower per update (K forward/backward passes)
  - But: often the ONLY way to reach needed batch size

Next: Distributed training — splitting work across multiple GPUs.
""")
