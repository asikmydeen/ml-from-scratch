"""
Module 03, Step 04: Mixed Precision Training
===============================================

Demonstrates fp32, fp16, and bf16 number formats and their impact on
training speed and memory. Shows PyTorch AMP (Automatic Mixed Precision).
"""

import torch
import torch.nn as nn
import numpy as np
import time


# ===================================================================
# 1. NUMBER FORMAT BASICS
# ===================================================================

print("=" * 60)
print("FLOATING POINT FORMATS")
print("=" * 60)

# Compare precision and range
print("\n--- Precision Comparison ---")
for dtype, name in [(torch.float32, "fp32"), (torch.float16, "fp16"), (torch.bfloat16, "bf16")]:
    x = torch.tensor(1.0, dtype=dtype)

    # Find the smallest number that, when added to 1, gives something > 1
    # This is the "machine epsilon" — the precision limit
    eps = torch.tensor(1.0, dtype=dtype)
    while (x + eps / 2) > x:
        eps = eps / 2

    # Find max representable value
    info = torch.finfo(dtype)

    print(f"\n  {name} ({info.bits} bits):")
    print(f"    Max value:  {info.max:.2e}")
    print(f"    Min normal: {info.tiny:.2e}")
    print(f"    Epsilon:    {eps.item():.2e} (smallest difference from 1.0)")
    print(f"    Bytes:      {info.bits // 8}")

# Practical precision demonstration
print(f"\n--- Practical Precision ---")
print(f"Adding 0.00001 to 1.0:")
for dtype, name in [(torch.float32, "fp32"), (torch.float16, "fp16"), (torch.bfloat16, "bf16")]:
    a = torch.tensor(1.0, dtype=dtype)
    b = torch.tensor(0.00001, dtype=dtype)
    result = a + b
    print(f"  {name}: 1.0 + 0.00001 = {result.item():.10f}")
print("  fp16 and bf16 lose the small addition — this is why optimizer states stay in fp32!")

# Overflow demonstration
print(f"\n--- Overflow Risk ---")
for dtype, name in [(torch.float32, "fp32"), (torch.float16, "fp16"), (torch.bfloat16, "bf16")]:
    x = torch.tensor(60000.0, dtype=dtype)
    doubled = x * 2
    print(f"  {name}: 60000 * 2 = {doubled.item()}")
print("  fp16 overflows (max ~65504)! bf16 handles it (same range as fp32)")


# ===================================================================
# 2. MEMORY COMPARISON
# ===================================================================

print(f"\n{'=' * 60}")
print("MEMORY USAGE COMPARISON")
print("=" * 60)

# Simulate model sizes
param_counts = [1_000_000, 100_000_000, 7_000_000_000]
names = ["1M params", "100M params", "7B params"]

print(f"\n{'Model':>15} | {'fp32':>10} | {'fp16/bf16':>10} | {'Savings':>8}")
print("-" * 55)

for name, n_params in zip(names, param_counts):
    fp32_gb = n_params * 4 / 1e9
    fp16_gb = n_params * 2 / 1e9
    print(f"{name:>15} | {fp32_gb:>8.1f}GB | {fp16_gb:>8.1f}GB | {fp32_gb - fp16_gb:>6.1f}GB")

print(f"\nTraining memory (model + gradients + Adam states):")
print(f"{'Model':>15} | {'fp32 training':>15} | {'Mixed precision':>15}")
print("-" * 55)
for name, n_params in zip(names, param_counts):
    # fp32: model(4) + grad(4) + adam_m(4) + adam_v(4) = 16 bytes/param
    fp32_gb = n_params * 16 / 1e9
    # Mixed: model_fp16(2) + grad_fp16(2) + master_fp32(4) + adam_m(4) + adam_v(4) = 16 bytes
    # But activations are fp16 = ~50% savings on activations
    mixed_gb = n_params * 16 / 1e9 * 0.7  # Approximate with activation savings
    print(f"{name:>15} | {fp32_gb:>13.1f}GB | {mixed_gb:>13.1f}GB")


# ===================================================================
# 3. SPEED COMPARISON
# ===================================================================

print(f"\n{'=' * 60}")
print("SPEED COMPARISON")
print("=" * 60)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if device.type == "cuda":
    print(f"\nGPU: {torch.cuda.get_device_name(0)}")

    # Matrix multiply benchmark
    sizes = [1024, 2048, 4096]

    for size in sizes:
        print(f"\n  Matrix multiply ({size}x{size}):")

        for dtype, name in [(torch.float32, "fp32"), (torch.float16, "fp16"), (torch.bfloat16, "bf16")]:
            try:
                a = torch.randn(size, size, device=device, dtype=dtype)
                b = torch.randn(size, size, device=device, dtype=dtype)

                # Warmup
                _ = a @ b
                torch.cuda.synchronize()

                # Benchmark
                start = time.time()
                for _ in range(10):
                    _ = a @ b
                torch.cuda.synchronize()
                elapsed = (time.time() - start) / 10

                print(f"    {name}: {elapsed*1000:.2f}ms")
            except Exception as e:
                print(f"    {name}: not supported ({e})")

else:
    print("\nNo GPU detected. Speed comparison requires CUDA.")
    print("On CPU, fp16/bf16 may actually be slower (no tensor cores).")
    print("\nConceptual benchmarks (typical GPU speedups):")
    print(f"  fp32: 1.0x (baseline)")
    print(f"  fp16: 2-8x faster (with tensor cores)")
    print(f"  bf16: 2-8x faster (with tensor cores)")


# ===================================================================
# 4. TRAINING WITH MIXED PRECISION
# ===================================================================

print(f"\n{'=' * 60}")
print("TRAINING WITH MIXED PRECISION")
print("=" * 60)

# Create a model and dataset
class DemoModel(nn.Module):
    def __init__(self, d_in=784, hidden=256, d_out=10):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, d_out),
        )

    def forward(self, x):
        return self.layers(x)


# Synthetic data
torch.manual_seed(42)
n_samples = 10000
X = torch.randn(n_samples, 784)
y = torch.randint(0, 10, (n_samples,))

batch_size = 256
n_steps = 200

def train_model(name, use_amp=False, amp_dtype=torch.float16):
    """Train a model and return metrics."""
    model = DemoModel().to(device)
    X_dev = X.to(device)
    y_dev = y.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)

    losses = []
    start = time.time()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for step in range(n_steps):
        idx = torch.randint(0, n_samples, (batch_size,))
        X_batch = X_dev[idx]
        y_batch = y_dev[idx]

        optimizer.zero_grad()

        if use_amp and device.type == "cuda":
            with torch.cuda.amp.autocast(dtype=amp_dtype):
                logits = model(X_batch)
                loss = criterion(logits, y_batch)

            if amp_dtype == torch.float16:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        else:
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

        losses.append(loss.item())

    elapsed = time.time() - start
    peak_mem = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0

    return {
        'name': name,
        'time': elapsed,
        'final_loss': losses[-1],
        'peak_memory_mb': peak_mem,
        'losses': losses,
    }

# Run comparisons
configs = [("fp32 (baseline)", False, torch.float32)]

if device.type == "cuda":
    configs.append(("fp16 + AMP", True, torch.float16))
    # Check bf16 support
    if torch.cuda.is_bf16_supported():
        configs.append(("bf16 + AMP", True, torch.bfloat16))

results = []
for name, use_amp, dtype in configs:
    result = train_model(name, use_amp, dtype)
    results.append(result)

# Print results
print(f"\n{'Method':>20} | {'Time':>8} | {'Final Loss':>10} | {'Peak Mem':>10}")
print("-" * 60)
for r in results:
    mem_str = f"{r['peak_memory_mb']:.1f}MB" if r['peak_memory_mb'] > 0 else "N/A"
    print(f"{r['name']:>20} | {r['time']:>7.2f}s | {r['final_loss']:>10.4f} | {mem_str:>10}")

if len(results) > 1:
    baseline = results[0]['time']
    for r in results[1:]:
        speedup = baseline / r['time'] if r['time'] > 0 else 0
        print(f"\n  {r['name']} speedup: {speedup:.1f}x")


# ===================================================================
# 5. PYTORCH AMP CODE PATTERN
# ===================================================================

print(f"\n{'=' * 60}")
print("PYTORCH AMP CODE PATTERN")
print("=" * 60)

print("""
The standard mixed precision training pattern:

    from torch.cuda.amp import autocast, GradScaler

    scaler = GradScaler()  # Handles loss scaling for fp16

    for X_batch, y_batch in dataloader:
        optimizer.zero_grad()

        # Forward pass in fp16 (autocast handles conversion)
        with autocast():
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

        # Backward pass with loss scaling
        scaler.scale(loss).backward()

        # Unscale gradients and update
        scaler.step(optimizer)
        scaler.update()

For bf16, it's even simpler (no scaler needed):

    with autocast(dtype=torch.bfloat16):
        logits = model(X_batch)
        loss = criterion(logits, y_batch)

    loss.backward()
    optimizer.step()

What autocast does automatically:
  - Matrix multiplies: fp16/bf16 (fast on tensor cores)
  - Softmax, LayerNorm, loss: fp32 (needs precision)
  - Everything transparent — just wrap in autocast!
""")


# ===================================================================
# Summary
# ===================================================================

print(f"""
{'=' * 60}
MIXED PRECISION SUMMARY
{'=' * 60}

┌─────────┬──────────┬──────────┬───────────────┬──────────────────┐
│ Format  │ Bytes    │ Range    │ Speed         │ Notes            │
├─────────┼──────────┼──────────┼───────────────┼──────────────────┤
│ fp32    │ 4        │ Huge     │ 1x (baseline) │ Default, safe    │
│ fp16    │ 2        │ Limited  │ 2-8x          │ Needs GradScaler │
│ bf16    │ 2        │ Huge     │ 2-8x          │ Preferred for    │
│         │          │ (=fp32)  │               │ LLM training     │
└─────────┴──────────┴──────────┴───────────────┴──────────────────┘

When to use what:
  - Inference: fp16 or bf16 (always — no loss scaling needed)
  - Training (NVIDIA A100/H100): bf16 preferred
  - Training (older NVIDIA): fp16 + GradScaler
  - Training (CPU): fp32 (no tensor cores to benefit from)

Memory savings:
  - Model weights: 2x smaller
  - Gradients: 2x smaller
  - Activations: 2x smaller
  - Optimizer states: still fp32 (for precision)

Next: Gradient accumulation — simulating large batches with limited memory.
""")
