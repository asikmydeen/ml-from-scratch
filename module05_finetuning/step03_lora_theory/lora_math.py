"""
Module 05, Step 03: LoRA Math from Scratch
==========================================

This script demonstrates the mathematical foundation of LoRA:
  1. What low-rank decomposition means
  2. How SVD reveals the rank structure of matrices
  3. Parameter savings with low-rank approximation
  4. Why this works for fine-tuning weight matrices
"""

import numpy as np
import time

# =====================================================================
# PART 1: What is Matrix Rank?
# =====================================================================

print("=" * 70)
print("PART 1: Understanding Matrix Rank")
print("=" * 70)

# Rank = number of linearly independent rows (or columns)
# A rank-r matrix can be expressed as the sum of r rank-1 matrices

# Example: a rank-1 matrix (all rows are multiples of each other)
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
rank_1 = np.outer(a, b)  # 3x3 matrix with rank 1

print(f"\nRank-1 matrix (outer product of two vectors):")
print(f"  a = {a}")
print(f"  b = {b}")
print(f"  a * b^T =")
for row in rank_1:
    print(f"    {row}")
print(f"  Matrix rank: {np.linalg.matrix_rank(rank_1)}")
print(f"  Parameters to store: {rank_1.size} (full matrix)")
print(f"  Parameters in a, b:  {a.size + b.size} (low-rank representation)")

# Example: a rank-2 matrix
c = np.array([1, 0, 1])
d = np.array([0, 1, 1])
rank_2 = rank_1 + np.outer(c, d)

print(f"\nRank-2 matrix (sum of two rank-1 matrices):")
for row in rank_2:
    print(f"    {row}")
print(f"  Matrix rank: {np.linalg.matrix_rank(rank_2)}")

# =====================================================================
# PART 2: SVD Reveals Rank Structure
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 2: SVD Reveals How Much Information Each Rank Carries")
print("=" * 70)

# Simulate a weight matrix (like a transformer attention weight matrix)
np.random.seed(42)
d = 768  # Hidden size (like DistilBERT)

# Create a realistic weight matrix: mostly low-rank + small noise
# This simulates what happens during fine-tuning
print(f"\nCreating a {d}x{d} weight matrix (like a transformer attention weight)...")

# The weight change during fine-tuning tends to be low-rank
# We simulate this: main structure is rank-16, plus small noise
true_rank = 16
A_true = np.random.randn(d, true_rank) * 0.1
B_true = np.random.randn(true_rank, d) * 0.1
noise = np.random.randn(d, d) * 0.001  # Small noise

delta_W = A_true @ B_true + noise  # Simulated weight change

print(f"  Matrix shape: {delta_W.shape}")
print(f"  True underlying rank: {true_rank} + noise")
print(f"  Full matrix parameters: {d * d:,} ({d * d * 4 / 1e6:.1f} MB in float32)")

# Compute SVD
print(f"\nComputing SVD (this reveals the rank structure)...")
start = time.time()
U, S, Vt = np.linalg.svd(delta_W, full_matrices=False)
svd_time = time.time() - start
print(f"  SVD computed in {svd_time:.2f}s")

# Show singular values
print(f"\n--- Singular Values (measure of importance per rank) ---")
print(f"  Top 30 singular values:")
print(f"  {'Rank':>6s} {'Sigma':>10s} {'Cumulative %':>14s}")
print(f"  {'-'*6} {'-'*10} {'-'*14}")

total_energy = np.sum(S ** 2)
cumulative = 0
for i in range(30):
    cumulative += S[i] ** 2
    pct = cumulative / total_energy * 100
    bar = "#" * int(S[i] / S[0] * 40)
    print(f"  {i+1:6d} {S[i]:10.4f} {pct:13.2f}% {bar}")

print(f"\n  Observation: The first {true_rank} singular values are much larger!")
print(f"  This means the matrix is 'effectively' rank-{true_rank}.")
print(f"  The remaining singular values are just noise.")

# =====================================================================
# PART 3: Low-Rank Approximation
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 3: Low-Rank Approximation (The Core of LoRA)")
print("=" * 70)

print(f"\nApproximating the {d}x{d} matrix with different ranks:")
print(f"  {'Rank':>6s} {'Params':>12s} {'% of Full':>10s} {'Rel. Error':>12s} {'Quality':>10s}")
print(f"  {'-'*6} {'-'*12} {'-'*10} {'-'*12} {'-'*10}")

ranks_to_test = [1, 2, 4, 8, 16, 32, 64, 128, 256]

for r in ranks_to_test:
    # Low-rank approximation: keep only top r singular values
    # Equivalent to: A = U[:, :r] * diag(S[:r]), B = Vt[:r, :]
    # But in LoRA, we learn A and B directly (not via SVD)
    approx = U[:, :r] @ np.diag(S[:r]) @ Vt[:r, :]

    # Parameters in low-rank form
    lora_params = d * r + r * d  # A is (d, r), B is (r, d)
    full_params = d * d

    # Reconstruction error
    error = np.linalg.norm(delta_W - approx) / np.linalg.norm(delta_W)

    pct = lora_params / full_params * 100
    quality = "PERFECT" if error < 0.01 else "Great" if error < 0.05 else "Good" if error < 0.1 else "Fair" if error < 0.3 else "Poor"

    print(f"  {r:6d} {lora_params:12,} {pct:9.1f}% {error:12.6f} {quality:>10s}")

# =====================================================================
# PART 4: LoRA Simulation
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 4: Simulating LoRA (A * B decomposition)")
print("=" * 70)

# In practice, LoRA doesn't use SVD -- it LEARNS A and B directly
# But the math is the same: we're fitting a low-rank approximation

r = 16  # LoRA rank
alpha = 16  # Scaling factor

# LoRA matrices
# A is initialized with small random values
# B is initialized to ZERO (so the model starts unchanged)
A = np.random.randn(d, r) * 0.01
B = np.zeros((r, d))

# Compute the LoRA update
scaling = alpha / r
delta_W_lora = scaling * (A @ B)

print(f"\nLoRA Configuration:")
print(f"  Original weight shape: ({d}, {d})")
print(f"  LoRA rank (r): {r}")
print(f"  LoRA alpha: {alpha}")
print(f"  Scaling factor (alpha/r): {scaling}")
print(f"  A shape: ({d}, {r})")
print(f"  B shape: ({r}, {d})")

print(f"\nParameter comparison:")
print(f"  Full matrix:  {d * d:>12,} parameters")
print(f"  LoRA (A + B): {d * r + r * d:>12,} parameters")
print(f"  Reduction:    {(1 - (d*r + r*d) / (d*d)) * 100:.1f}%")

print(f"\nMemory comparison (float32):")
print(f"  Full matrix:  {d * d * 4 / 1e6:>8.2f} MB")
print(f"  LoRA (A + B): {(d * r + r * d) * 4 / 1e6:>8.2f} MB")

print(f"\nInitialization:")
print(f"  A: random gaussian (mean={A.mean():.6f}, std={A.std():.4f})")
print(f"  B: all zeros (mean={B.mean():.6f})")
print(f"  delta_W = A*B: all zeros (model starts UNCHANGED)")
print(f"  This is crucial: training begins from the pre-trained model exactly.")

# =====================================================================
# PART 5: Forward Pass with LoRA
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 5: Forward Pass: With and Without LoRA")
print("=" * 70)

# Simulate a forward pass
W0 = np.random.randn(d, d) * 0.02  # Original pre-trained weights
x = np.random.randn(d)              # Input vector

# Without LoRA (original model)
h_original = W0 @ x

# With LoRA (after some training -- B is no longer zero)
B_trained = np.random.randn(r, d) * 0.01  # Simulated trained B
delta_W_trained = scaling * (A @ B_trained)

# Two equivalent ways to compute:
# Method 1: Merge into one matrix (used at inference for speed)
W_merged = W0 + delta_W_trained
h_merged = W_merged @ x

# Method 2: Compute separately (used during training)
h_lora = W0 @ x + scaling * (A @ (B_trained @ x))

print(f"\nForward pass comparison:")
print(f"  ||h_original||  = {np.linalg.norm(h_original):.4f}")
print(f"  ||h_merged||    = {np.linalg.norm(h_merged):.4f}")
print(f"  ||h_lora||      = {np.linalg.norm(h_lora):.4f}")
print(f"  ||merged - lora|| = {np.linalg.norm(h_merged - h_lora):.2e} (should be ~0)")

print(f"\nComputational cost:")
print(f"  Without LoRA:  {d}x{d} matmul = {d*d:,} multiplications")
print(f"  LoRA (train):  {d}x{d} + {d}x{r} + {r}x{d} = {d*d + d*r + r*d:,} multiplications")
print(f"  LoRA (merged): {d}x{d} matmul = {d*d:,} multiplications (same as original!)")
print(f"  After merging, LoRA adds ZERO inference cost!")

# =====================================================================
# PART 6: Visualizing the Approximation Quality
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 6: How Good is the Approximation?")
print("=" * 70)

# Compare outputs of full fine-tuning vs LoRA on random inputs
W_finetuned = W0 + delta_W  # Full fine-tuned weights
W_lora_approx = W0 + U[:, :16] @ np.diag(S[:16]) @ Vt[:16, :]  # Best rank-16 approx

# Test on 1000 random inputs
num_tests = 1000
X_test = np.random.randn(d, num_tests)

H_finetuned = W_finetuned @ X_test
H_lora = W_lora_approx @ X_test

# Per-sample error
errors = np.linalg.norm(H_finetuned - H_lora, axis=0) / np.linalg.norm(H_finetuned, axis=0)

print(f"\nTesting rank-16 approximation on {num_tests} random inputs:")
print(f"  Mean relative error:   {errors.mean():.6f}")
print(f"  Median relative error: {np.median(errors):.6f}")
print(f"  Max relative error:    {errors.max():.6f}")
print(f"  Min relative error:    {errors.min():.6f}")

# Error distribution
print(f"\n  Error distribution:")
for threshold in [0.001, 0.01, 0.05, 0.1, 0.2]:
    pct = (errors < threshold).mean() * 100
    bar = "#" * int(pct / 2)
    print(f"  error < {threshold:5.3f}: {pct:5.1f}% {bar}")

# =====================================================================
# PART 7: Real Model Parameter Savings
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 7: Real-World Parameter Savings")
print("=" * 70)

models = [
    ("DistilBERT (66M)", 768, 6, 4),
    ("BERT-base (110M)", 768, 12, 4),
    ("Llama 3.2 1B", 2048, 16, 4),
    ("Gemma 2 2B", 2304, 26, 4),
    ("Llama 3.2 3B", 3072, 28, 4),
    ("Llama 3.1 8B", 4096, 32, 4),
    ("Llama 3.1 70B", 8192, 80, 4),
]

print(f"\n  {'Model':<22s} {'Full FT Params':>16s} {'LoRA r=16':>14s} {'Savings':>10s} {'Adapter Size':>14s}")
print(f"  {'-'*22} {'-'*16} {'-'*14} {'-'*10} {'-'*14}")

for name, hidden, layers, num_matrices in models:
    # Full fine-tuning: all attention weight matrices
    full_params = num_matrices * hidden * hidden * layers
    # LoRA: only the A and B matrices
    lora_params = num_matrices * 2 * hidden * 16 * layers  # r=16
    savings = (1 - lora_params / full_params) * 100
    adapter_mb = lora_params * 2 / 1e6  # fp16

    print(f"  {name:<22s} {full_params:>16,} {lora_params:>14,} {savings:>9.1f}% {adapter_mb:>12.1f} MB")

print(f"""
Key takeaways:
  1. LoRA reduces trainable parameters by 95-99%+
  2. Adapter files are tiny (MBs instead of GBs)
  3. You can store hundreds of task-specific adapters cheaply
  4. At inference time, merge the adapter into the base model for zero overhead
  5. The rank-16 approximation captures most of the fine-tuning signal
""")

print("=" * 70)
print("DONE!")
print("=" * 70)
