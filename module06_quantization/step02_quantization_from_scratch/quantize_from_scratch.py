"""
Module 06, Step 02: Quantization from Scratch
==============================================

Implement int8 quantization step-by-step in NumPy:
  1. Symmetric quantization
  2. Asymmetric quantization
  3. Per-tensor vs per-channel
  4. Error measurement and comparison
"""

import numpy as np

# =====================================================================
# PART 1: Basic Symmetric Quantization
# =====================================================================

print("=" * 70)
print("PART 1: Symmetric Int8 Quantization")
print("=" * 70)

def quantize_symmetric(weights, num_bits=8):
    """
    Symmetric quantization: map float range [-max, +max] to int range.

    Args:
        weights: numpy array of float weights
        num_bits: number of bits (8 for int8)

    Returns:
        quantized: integer array
        scale: float scale factor
    """
    # Int8 range: -128 to 127 (but we use -127 to 127 for symmetry)
    qmax = 2 ** (num_bits - 1) - 1  # 127 for int8

    # Find the max absolute value
    max_val = np.max(np.abs(weights))

    # Compute scale: maps float range to int range
    scale = max_val / qmax if max_val > 0 else 1.0

    # Quantize: divide by scale, round, clamp
    quantized = np.clip(np.round(weights / scale), -qmax, qmax).astype(np.int8)

    return quantized, scale


def dequantize_symmetric(quantized, scale):
    """Dequantize: convert int back to float approximation."""
    return quantized.astype(np.float32) * scale


# Demo with a simple array
np.random.seed(42)
original = np.random.randn(8).astype(np.float32) * 0.5

print(f"\nOriginal weights (fp32):")
print(f"  {original}")

quantized, scale = quantize_symmetric(original)
dequantized = dequantize_symmetric(quantized, scale)
error = original - dequantized

print(f"\nScale factor: {scale:.6f}")
print(f"Quantized (int8): {quantized}")
print(f"Dequantized:      {np.round(dequantized, 6)}")
print(f"Error:            {np.round(error, 6)}")
print(f"Mean Abs Error:   {np.mean(np.abs(error)):.6f}")

# =====================================================================
# PART 2: Asymmetric Quantization
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 2: Asymmetric Int8 Quantization")
print("=" * 70)

def quantize_asymmetric(weights, num_bits=8):
    """
    Asymmetric quantization: map [min, max] to [0, 2^bits - 1].

    Better for non-symmetric distributions (e.g., ReLU outputs).
    """
    qmin = 0
    qmax = 2 ** num_bits - 1  # 255 for uint8

    w_min = np.min(weights)
    w_max = np.max(weights)

    # Scale maps float range to int range
    scale = (w_max - w_min) / (qmax - qmin) if w_max != w_min else 1.0

    # Zero point: which integer maps to float 0.0
    zero_point = int(np.round(qmin - w_min / scale))
    zero_point = np.clip(zero_point, qmin, qmax)

    # Quantize
    quantized = np.clip(np.round(weights / scale + zero_point), qmin, qmax).astype(np.uint8)

    return quantized, scale, zero_point


def dequantize_asymmetric(quantized, scale, zero_point):
    """Dequantize asymmetric."""
    return (quantized.astype(np.float32) - zero_point) * scale


# Compare symmetric vs asymmetric on non-symmetric data
# (ReLU outputs are always >= 0)
relu_output = np.abs(np.random.randn(8).astype(np.float32)) * 0.5  # All positive

print(f"\nReLU output (all positive): {np.round(relu_output, 4)}")

# Symmetric
q_sym, s_sym = quantize_symmetric(relu_output)
d_sym = dequantize_symmetric(q_sym, s_sym)
err_sym = np.mean(np.abs(relu_output - d_sym))

# Asymmetric
q_asym, s_asym, zp = quantize_asymmetric(relu_output)
d_asym = dequantize_asymmetric(q_asym, s_asym, zp)
err_asym = np.mean(np.abs(relu_output - d_asym))

print(f"\nSymmetric:")
print(f"  Quantized:   {q_sym} (range covers -max to +max, wasting half)")
print(f"  Error (MAE): {err_sym:.6f}")

print(f"\nAsymmetric:")
print(f"  Quantized:   {q_asym} (range covers min to max, full utilization)")
print(f"  Zero point:  {zp}")
print(f"  Error (MAE): {err_asym:.6f}")

print(f"\nAsymmetric is {'better' if err_asym < err_sym else 'worse'} "
      f"({err_sym/err_asym:.1f}x {'less' if err_asym < err_sym else 'more'} error)")

# =====================================================================
# PART 3: Per-Tensor vs Per-Channel Quantization
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 3: Per-Tensor vs Per-Channel Quantization")
print("=" * 70)

# Create a realistic weight matrix (like a transformer attention layer)
# Different channels have very different ranges
np.random.seed(42)
weight_matrix = np.zeros((4, 256), dtype=np.float32)
weight_matrix[0] = np.random.randn(256) * 0.1   # Small range
weight_matrix[1] = np.random.randn(256) * 1.0   # Medium range
weight_matrix[2] = np.random.randn(256) * 0.01  # Very small range
weight_matrix[3] = np.random.randn(256) * 5.0   # Large range

print(f"\nWeight matrix shape: {weight_matrix.shape}")
print(f"Channel ranges:")
for i in range(4):
    print(f"  Channel {i}: [{weight_matrix[i].min():>8.4f}, {weight_matrix[i].max():>8.4f}] "
          f"(std={weight_matrix[i].std():.4f})")

# --- Per-Tensor: one scale for entire matrix ---
print(f"\n--- Per-Tensor Quantization ---")
q_tensor, s_tensor = quantize_symmetric(weight_matrix)
d_tensor = dequantize_symmetric(q_tensor, s_tensor)
print(f"  Single scale for all: {s_tensor:.6f}")
print(f"  Per-channel errors:")
for i in range(4):
    ch_err = np.mean(np.abs(weight_matrix[i] - d_tensor[i]))
    ch_rel_err = ch_err / (np.mean(np.abs(weight_matrix[i])) + 1e-10) * 100
    print(f"    Channel {i}: MAE={ch_err:.6f}, Relative={ch_rel_err:.2f}%")

# --- Per-Channel: one scale per row ---
print(f"\n--- Per-Channel Quantization ---")
q_channel = np.zeros_like(weight_matrix, dtype=np.int8)
scales = np.zeros(4)
d_channel = np.zeros_like(weight_matrix)

for i in range(4):
    q_channel[i], scales[i] = quantize_symmetric(weight_matrix[i])
    d_channel[i] = dequantize_symmetric(q_channel[i], scales[i])

print(f"  Per-channel scales: {np.round(scales, 6)}")
print(f"  Per-channel errors:")
for i in range(4):
    ch_err = np.mean(np.abs(weight_matrix[i] - d_channel[i]))
    ch_rel_err = ch_err / (np.mean(np.abs(weight_matrix[i])) + 1e-10) * 100
    print(f"    Channel {i}: MAE={ch_err:.6f}, Relative={ch_rel_err:.2f}%")

# Overall comparison
tensor_err = np.mean(np.abs(weight_matrix - d_tensor))
channel_err = np.mean(np.abs(weight_matrix - d_channel))
print(f"\n  Overall MAE - Per-Tensor:  {tensor_err:.6f}")
print(f"  Overall MAE - Per-Channel: {channel_err:.6f}")
print(f"  Per-Channel is {tensor_err/channel_err:.1f}x better!")

# =====================================================================
# PART 4: Effect of Outliers
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 4: The Outlier Problem")
print("=" * 70)

# Neural network weights sometimes have outliers
# These dramatically reduce quantization quality for other values
normal_weights = np.random.randn(1000).astype(np.float32) * 0.1

# Add a few outliers
outlier_weights = normal_weights.copy()
outlier_weights[0] = 10.0    # Outlier: 100x the typical value
outlier_weights[1] = -8.0    # Another outlier

print(f"\nWithout outliers:")
print(f"  Range: [{normal_weights.min():.4f}, {normal_weights.max():.4f}]")
q, s = quantize_symmetric(normal_weights)
d = dequantize_symmetric(q, s)
err_normal = np.mean(np.abs(normal_weights - d))
print(f"  Scale: {s:.6f}")
print(f"  MAE: {err_normal:.6f}")

print(f"\nWith outliers:")
print(f"  Range: [{outlier_weights.min():.4f}, {outlier_weights.max():.4f}]")
q, s = quantize_symmetric(outlier_weights)
d = dequantize_symmetric(q, s)
err_outlier = np.mean(np.abs(outlier_weights - d))
print(f"  Scale: {s:.6f} (100x larger because of outlier!)")
print(f"  MAE: {err_outlier:.6f}")

print(f"\n  Outliers increased error by {err_outlier/err_normal:.1f}x!")
print(f"  The scale is dominated by the outlier, leaving tiny resolution")
print(f"  for the 99.8% of weights in the normal range.")
print(f"\n  Solutions: per-channel quantization, mixed precision (LLM.int8()),")
print(f"  or outlier-aware methods (AWQ, SmoothQuant)")

# =====================================================================
# PART 5: Quantization Error Metrics
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 5: Error Metrics for Quantization Quality")
print("=" * 70)

# Create a larger weight matrix
np.random.seed(42)
W = np.random.randn(768, 768).astype(np.float32) * 0.02  # Typical transformer weights

# Quantize
q_per_tensor, s_per_tensor = quantize_symmetric(W)
d_per_tensor = dequantize_symmetric(q_per_tensor, s_per_tensor)

# Per-channel
q_per_channel = np.zeros_like(W, dtype=np.int8)
scales_per_ch = np.zeros(768)
d_per_channel = np.zeros_like(W)
for i in range(768):
    q_per_channel[i], scales_per_ch[i] = quantize_symmetric(W[i])
    d_per_channel[i] = dequantize_symmetric(q_per_channel[i], scales_per_ch[i])

def compute_metrics(original, dequantized, label):
    """Compute and print quantization quality metrics."""
    error = original - dequantized

    mse = np.mean(error ** 2)
    mae = np.mean(np.abs(error))
    max_err = np.max(np.abs(error))

    # Signal-to-Noise Ratio
    signal_power = np.mean(original ** 2)
    noise_power = mse
    snr = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else float('inf')

    # Cosine similarity
    cos_sim = np.sum(original * dequantized) / (
        np.linalg.norm(original) * np.linalg.norm(dequantized) + 1e-10
    )

    print(f"\n  {label}:")
    print(f"    MSE:        {mse:.10f}")
    print(f"    MAE:        {mae:.8f}")
    print(f"    Max Error:  {max_err:.8f}")
    print(f"    SNR:        {snr:.2f} dB")
    print(f"    Cosine Sim: {cos_sim:.8f}")

    return {"mse": mse, "mae": mae, "snr": snr, "cos_sim": cos_sim}

print(f"\nWeight matrix: {W.shape} ({W.size:,} values)")

metrics_tensor = compute_metrics(W, d_per_tensor, "Per-Tensor Int8")
metrics_channel = compute_metrics(W, d_per_channel, "Per-Channel Int8")

# =====================================================================
# PART 6: Memory Savings
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 6: Memory Savings Summary")
print("=" * 70)

original_bytes = W.nbytes  # fp32
quantized_bytes = q_per_tensor.nbytes  # int8
scales_bytes_tensor = 4  # One fp32 scale
scales_bytes_channel = 768 * 4  # 768 fp32 scales

print(f"\n  Original (fp32):      {original_bytes:>12,} bytes ({original_bytes/1e6:.1f} MB)")
print(f"  Per-tensor int8:      {quantized_bytes + scales_bytes_tensor:>12,} bytes ({(quantized_bytes + scales_bytes_tensor)/1e6:.1f} MB)")
print(f"  Per-channel int8:     {quantized_bytes + scales_bytes_channel:>12,} bytes ({(quantized_bytes + scales_bytes_channel)/1e6:.1f} MB)")
print(f"\n  Compression ratio (per-tensor):  {original_bytes / (quantized_bytes + scales_bytes_tensor):.2f}x")
print(f"  Compression ratio (per-channel): {original_bytes / (quantized_bytes + scales_bytes_channel):.2f}x")

# =====================================================================
# PART 7: Simulating a Quantized Forward Pass
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 7: Quantized Forward Pass (Matrix Multiply)")
print("=" * 70)

# Simulate: y = W @ x
# With quantization: y_approx = dequantize(W_q) @ x

x = np.random.randn(768).astype(np.float32)

# Original (fp32)
y_original = W @ x

# Quantized (per-channel dequantize, then multiply)
y_quantized = d_per_channel @ x

# Error in the output
output_error = np.mean(np.abs(y_original - y_quantized))
output_cos = np.dot(y_original, y_quantized) / (
    np.linalg.norm(y_original) * np.linalg.norm(y_quantized)
)

print(f"\n  Output dimension: {y_original.shape}")
print(f"  Output MAE:      {output_error:.6f}")
print(f"  Output cos sim:  {output_cos:.8f}")
print(f"  Output ||y_orig||: {np.linalg.norm(y_original):.4f}")
print(f"  Output ||y_quant||: {np.linalg.norm(y_quantized):.4f}")

print(f"""
  The output error is remarkably small! Neural networks are
  robust to quantization because:
  1. Errors in individual weights tend to cancel out
  2. The network has many redundant pathways
  3. The distribution of weights is well-suited to quantization
""")

print("=" * 70)
print("DONE!")
print("=" * 70)
