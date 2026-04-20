"""
Module 06, Step 05: AWQ (Activation-Aware Weight Quantization)
==============================================================

Demonstrate the AWQ algorithm:
  1. Simulate AWQ from scratch (NumPy) -- activation-aware scaling
  2. Compare AWQ vs RTN vs GPTQ-style quantization
  3. Search for optimal scaling factor
  4. Use AutoAWQ library on a real model (if available)

Requires: CUDA GPU for AutoAWQ (NumPy simulation runs on CPU)
  pip install autoawq
"""

import numpy as np
import time

# =====================================================================
# PART 1: The Salient Channel Problem
# =====================================================================

print("=" * 70)
print("PART 1: Why Some Channels Matter More Than Others")
print("=" * 70)

np.random.seed(42)

# Simulate a linear layer with realistic activation patterns
d_out, d_in = 64, 128
W = np.random.randn(d_out, d_in).astype(np.float32) * 0.02

# Simulate activations where a few channels have much larger magnitudes
# This is what happens in real transformers -- a few channels dominate
n_samples = 256
X = np.random.randn(n_samples, d_in).astype(np.float32) * 0.1

# Make ~1% of channels "salient" (much larger activations)
salient_channels = [5, 23, 67, 99]
for ch in salient_channels:
    X[:, ch] *= 50  # 50x larger activations on these channels

# Compute activation magnitudes
activation_magnitudes = np.mean(np.abs(X), axis=0)

print(f"\n  Layer: {d_out} x {d_in} ({d_out * d_in:,} weights)")
print(f"  Calibration samples: {n_samples}")
print(f"\n  Activation magnitude statistics:")
print(f"    Mean:   {np.mean(activation_magnitudes):.4f}")
print(f"    Median: {np.median(activation_magnitudes):.4f}")
print(f"    Max:    {np.max(activation_magnitudes):.4f}")
print(f"    Min:    {np.min(activation_magnitudes):.4f}")

print(f"\n  Top 5 channels by activation magnitude:")
top_channels = np.argsort(activation_magnitudes)[-5:][::-1]
for ch in top_channels:
    is_salient = " <-- SALIENT" if ch in salient_channels else ""
    print(f"    Channel {ch:>3d}: magnitude = {activation_magnitudes[ch]:.4f}{is_salient}")

print(f"\n  Bottom 5 channels by activation magnitude:")
bottom_channels = np.argsort(activation_magnitudes)[:5]
for ch in bottom_channels:
    print(f"    Channel {ch:>3d}: magnitude = {activation_magnitudes[ch]:.4f}")

print(f"""
  The salient channels have ~50x larger activations.
  Weights in these columns have ~50x more impact on the output.
  Quantization error on these weights is amplified ~50x!
""")

# =====================================================================
# PART 2: Round-to-Nearest Baseline
# =====================================================================

print("=" * 70)
print("PART 2: Round-to-Nearest Baseline (No Scaling)")
print("=" * 70)

def quantize_rtn(W, num_bits=4):
    """Round-to-nearest quantization, per-channel."""
    qmax = 2 ** (num_bits - 1) - 1
    scales = np.max(np.abs(W), axis=1, keepdims=True) / qmax
    scales = np.maximum(scales, 1e-10)
    W_q = np.clip(np.round(W / scales), -qmax, qmax)
    W_deq = W_q * scales
    return W_deq, scales


Y_original = W @ X.T  # Shape: (d_out, n_samples)
W_rtn, _ = quantize_rtn(W, num_bits=4)
Y_rtn = W_rtn @ X.T

mse_rtn = np.mean((Y_original - Y_rtn) ** 2)

# Per-channel output error
per_channel_error_rtn = np.mean((W - W_rtn) ** 2, axis=0)  # Error per input channel
weighted_error_rtn = per_channel_error_rtn * activation_magnitudes ** 2  # Weighted by activation

print(f"\n  RTN Output MSE: {mse_rtn:.8f}")

print(f"\n  Error breakdown by channel type:")
salient_error = np.mean(per_channel_error_rtn[salient_channels])
nonsalient_mask = np.ones(d_in, dtype=bool)
nonsalient_mask[salient_channels] = False
nonsalient_error = np.mean(per_channel_error_rtn[nonsalient_mask])

print(f"    Salient channel weight error:     {salient_error:.8f}")
print(f"    Non-salient channel weight error:  {nonsalient_error:.8f}")
print(f"    They have similar weight error, BUT the salient channels")
print(f"    contribute ~{np.sum(weighted_error_rtn[salient_channels])/np.sum(weighted_error_rtn)*100:.0f}% of the OUTPUT error due to large activations!")

# =====================================================================
# PART 3: AWQ -- Activation-Aware Scaling
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 3: AWQ -- Scale Salient Channels Before Quantization")
print("=" * 70)

def quantize_awq(W, X, num_bits=4, alpha=0.5):
    """
    AWQ quantization: scale weights by activation magnitudes before quantizing.

    Args:
        W: Weight matrix (d_out x d_in)
        X: Calibration activations (n_samples x d_in)
        num_bits: Quantization bits
        alpha: Scaling exponent (0=no scaling, 1=full scaling)

    Returns:
        W_deq: Dequantized weights (equivalent to original W, post-compensation)
        scales: Per-channel quantization scales
        s: Per-input-channel AWQ scaling factors
    """
    # Step 1: Compute activation magnitudes per input channel
    act_mags = np.mean(np.abs(X), axis=0)  # Shape: (d_in,)

    # Step 2: Compute scaling factors
    # s_c = activation_magnitude_c ^ alpha
    s = np.power(np.maximum(act_mags, 1e-10), alpha)

    # Step 3: Scale weights up (salient channels get larger)
    W_scaled = W * s[np.newaxis, :]  # Broadcast: (d_out, d_in) * (1, d_in)

    # Step 4: Quantize the scaled weights
    qmax = 2 ** (num_bits - 1) - 1
    scales = np.max(np.abs(W_scaled), axis=1, keepdims=True) / qmax
    scales = np.maximum(scales, 1e-10)
    W_q = np.clip(np.round(W_scaled / scales), -qmax, qmax)
    W_deq_scaled = W_q * scales

    # Step 5: Unscale (divide by s to get back to original weight space)
    W_deq = W_deq_scaled / s[np.newaxis, :]

    return W_deq, scales, s


# Try with alpha = 0.5 (typical default)
W_awq, _, s_awq = quantize_awq(W, X, num_bits=4, alpha=0.5)
Y_awq = W_awq @ X.T

mse_awq = np.mean((Y_original - Y_awq) ** 2)

print(f"\n  AWQ Output MSE (alpha=0.5): {mse_awq:.8f}")
print(f"  RTN Output MSE:             {mse_rtn:.8f}")

improvement = mse_rtn / mse_awq if mse_awq > 0 else float('inf')
print(f"\n  AWQ is {improvement:.1f}x better than RTN!")

# Show how scaling redistributes error
per_channel_error_awq = np.mean((W - W_awq) ** 2, axis=0)
weighted_error_awq = per_channel_error_awq * activation_magnitudes ** 2

print(f"\n  Error redistribution:")
print(f"  {'':>30s} {'RTN':>12s} {'AWQ':>12s}")
print(f"  {'-'*30} {'-'*12} {'-'*12}")

salient_weighted_rtn = np.sum(weighted_error_rtn[salient_channels])
salient_weighted_awq = np.sum(weighted_error_awq[salient_channels])
nonsalient_weighted_rtn = np.sum(weighted_error_rtn[nonsalient_mask])
nonsalient_weighted_awq = np.sum(weighted_error_awq[nonsalient_mask])

print(f"  {'Salient weighted error':>30s} {salient_weighted_rtn:>12.6f} {salient_weighted_awq:>12.6f}")
print(f"  {'Non-salient weighted error':>30s} {nonsalient_weighted_rtn:>12.6f} {nonsalient_weighted_awq:>12.6f}")
print(f"  {'Total weighted error':>30s} {np.sum(weighted_error_rtn):>12.6f} {np.sum(weighted_error_awq):>12.6f}")

print(f"""
  AWQ dramatically reduces error on salient channels!
  It may slightly increase error on non-salient channels,
  but since those channels have small activations, it barely matters.
""")

# =====================================================================
# PART 4: Finding Optimal Alpha
# =====================================================================

print("=" * 70)
print("PART 4: Searching for Optimal Alpha")
print("=" * 70)

print(f"\n  Alpha controls how aggressively we scale salient channels.")
print(f"  alpha=0: no scaling (same as RTN)")
print(f"  alpha=1: scale proportional to activation magnitude")
print(f"  optimal: somewhere in between\n")

alphas = np.arange(0.0, 1.05, 0.1)
best_alpha = 0.0
best_mse = float('inf')

print(f"  {'Alpha':>8s} {'Output MSE':>15s} {'vs RTN':>10s} {'Bar':>20s}")
print(f"  {'-'*8} {'-'*15} {'-'*10} {'-'*20}")

for alpha in alphas:
    W_q, _, _ = quantize_awq(W, X, num_bits=4, alpha=alpha)
    Y_q = W_q @ X.T
    mse = np.mean((Y_original - Y_q) ** 2)
    ratio = mse_rtn / mse if mse > 0 else 0

    bar_len = int(min(ratio, 5.0) * 4)
    bar = "#" * bar_len

    marker = " <-- BEST" if mse < best_mse else ""
    print(f"  {alpha:>8.1f} {mse:>15.8f} {ratio:>9.1f}x {bar:<20s}{marker}")

    if mse < best_mse:
        best_mse = mse
        best_alpha = alpha

print(f"\n  Best alpha: {best_alpha:.1f}")
print(f"  Best MSE:   {best_mse:.8f}")
print(f"  RTN MSE:    {mse_rtn:.8f}")
print(f"  Improvement: {mse_rtn/best_mse:.1f}x")

# =====================================================================
# PART 5: AWQ vs RTN vs GPTQ-Style (Comparison)
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 5: AWQ vs RTN vs GPTQ-Style Comparison")
print("=" * 70)


def gptq_quantize_simple(W, X, num_bits=4, block_size=32, damp_percent=0.01):
    """Simplified GPTQ (from step 04) for comparison."""
    d_out, d_in = W.shape
    qmax = 2 ** (num_bits - 1) - 1

    H = (X.T @ X) / X.shape[0]
    diag_mean = np.mean(np.diag(H))
    H += damp_percent * diag_mean * np.eye(d_in)

    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        H_inv = np.linalg.pinv(H)

    scales = np.max(np.abs(W), axis=1, keepdims=True) / qmax
    scales = np.maximum(scales, 1e-10)

    W_q = W.copy()

    for col in range(d_in):
        w_col = W_q[:, col]
        q_col = np.clip(np.round(w_col / scales[:, 0]), -qmax, qmax)
        w_col_quant = q_col * scales[:, 0]
        error = w_col - w_col_quant
        W_q[:, col] = w_col_quant

        # Compensate remaining columns
        if col + 1 < d_in:
            h_diag = H_inv[col, col]
            if h_diag > 1e-10:
                for remaining in range(col + 1, min(col + block_size, d_in)):
                    adjustment = error * (H_inv[col, remaining] / h_diag)
                    W_q[:, remaining] += adjustment

    return W_q


# RTN
start_rtn = time.time()
W_rtn_cmp, _ = quantize_rtn(W, num_bits=4)
time_rtn = time.time() - start_rtn
Y_rtn_cmp = W_rtn_cmp @ X.T
mse_rtn_cmp = np.mean((Y_original - Y_rtn_cmp) ** 2)

# AWQ (with optimal alpha)
start_awq = time.time()
W_awq_cmp, _, _ = quantize_awq(W, X, num_bits=4, alpha=best_alpha)
time_awq = time.time() - start_awq
Y_awq_cmp = W_awq_cmp @ X.T
mse_awq_cmp = np.mean((Y_original - Y_awq_cmp) ** 2)

# GPTQ
start_gptq = time.time()
W_gptq_cmp = gptq_quantize_simple(W, X, num_bits=4, block_size=32)
time_gptq = time.time() - start_gptq
Y_gptq_cmp = W_gptq_cmp @ X.T
mse_gptq_cmp = np.mean((Y_original - Y_gptq_cmp) ** 2)

print(f"\n  {'Method':<20s} {'Output MSE':>15s} {'vs RTN':>10s} {'Quant Time':>12s}")
print(f"  {'-'*20} {'-'*15} {'-'*10} {'-'*12}")
print(f"  {'RTN (baseline)':<20s} {mse_rtn_cmp:>15.8f} {'1.0x':>10s} {time_rtn*1000:>10.1f}ms")
print(f"  {'AWQ (alpha={best_alpha:.1f})':<20s} {mse_awq_cmp:>15.8f} {mse_rtn_cmp/mse_awq_cmp:>9.1f}x {time_awq*1000:>10.1f}ms")
print(f"  {'GPTQ (block=32)':<20s} {mse_gptq_cmp:>15.8f} {mse_rtn_cmp/mse_gptq_cmp:>9.1f}x {time_gptq*1000:>10.1f}ms")

print(f"""
  Both AWQ and GPTQ significantly outperform RTN.
  AWQ is faster (simple scaling) while GPTQ may achieve slightly
  lower error (column-by-column Hessian compensation).
  In practice, they achieve similar quality on real models.
""")

# =====================================================================
# PART 6: Varying Salience Levels
# =====================================================================

print("=" * 70)
print("PART 6: How Salience Level Affects AWQ Benefit")
print("=" * 70)

print(f"\n  What if salient channels have different magnitude ratios?")
print(f"  Testing with salience multiplier from 1x to 100x.\n")

multipliers = [1, 2, 5, 10, 20, 50, 100]
print(f"  {'Multiplier':>12s} {'RTN MSE':>15s} {'AWQ MSE':>15s} {'AWQ Benefit':>13s}")
print(f"  {'-'*12} {'-'*15} {'-'*15} {'-'*13}")

for mult in multipliers:
    # Create activations with specified salience
    X_test = np.random.randn(n_samples, d_in).astype(np.float32) * 0.1
    for ch in salient_channels:
        X_test[:, ch] *= mult

    Y_orig = W @ X_test.T

    W_rtn_t, _ = quantize_rtn(W, num_bits=4)
    Y_rtn_t = W_rtn_t @ X_test.T
    mse_rtn_t = np.mean((Y_orig - Y_rtn_t) ** 2)

    W_awq_t, _, _ = quantize_awq(W, X_test, num_bits=4, alpha=0.5)
    Y_awq_t = W_awq_t @ X_test.T
    mse_awq_t = np.mean((Y_orig - Y_awq_t) ** 2)

    benefit = mse_rtn_t / mse_awq_t if mse_awq_t > 0 else float('inf')
    print(f"  {mult:>12d}x {mse_rtn_t:>15.6f} {mse_awq_t:>15.6f} {benefit:>12.1f}x")

print(f"""
  Key insight: AWQ's benefit increases with the salience ratio!
  When salient channels are only 1-2x larger, AWQ barely helps.
  When they're 10-100x larger (as in real transformers), AWQ shines.
  This is why AWQ works so well in practice -- real models have
  extremely uneven activation distributions.
""")

# =====================================================================
# PART 7: Bit Width Comparison
# =====================================================================

print("=" * 70)
print("PART 7: AWQ at Different Bit Widths")
print("=" * 70)

print(f"\n  {'Bits':>6s} {'RTN MSE':>15s} {'AWQ MSE':>15s} {'Improvement':>13s}")
print(f"  {'-'*6} {'-'*15} {'-'*15} {'-'*13}")

for bits in [2, 3, 4, 8]:
    W_rtn_b, _ = quantize_rtn(W, num_bits=bits)
    Y_rtn_b = W_rtn_b @ X.T
    mse_rtn_b = np.mean((Y_original - Y_rtn_b) ** 2)

    W_awq_b, _, _ = quantize_awq(W, X, num_bits=bits, alpha=best_alpha)
    Y_awq_b = W_awq_b @ X.T
    mse_awq_b = np.mean((Y_original - Y_awq_b) ** 2)

    imp = mse_rtn_b / mse_awq_b if mse_awq_b > 0 else float('inf')
    print(f"  {bits:>6d} {mse_rtn_b:>15.8f} {mse_awq_b:>15.8f} {imp:>12.1f}x")

print(f"\n  AWQ provides the largest improvement at low bit widths (2-4 bit)")
print(f"  where quantization error matters most.")

# =====================================================================
# PART 8: AutoAWQ on a Real Model (if available)
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 8: AutoAWQ on a Real Model")
print("=" * 70)

import torch

try:
    from awq import AutoAWQForCausalLM
    from transformers import AutoTokenizer
    AUTOAWQ_AVAILABLE = True
    print(f"\n  AutoAWQ is available!")
except ImportError:
    AUTOAWQ_AVAILABLE = False
    print(f"\n  AutoAWQ not installed. Install with: pip install autoawq")
    print(f"  Showing the workflow with code examples instead.")

if AUTOAWQ_AVAILABLE and torch.cuda.is_available():
    model_name = "gpt2"
    print(f"\n  Using model: {model_name}")

    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"  Loading model for AWQ quantization...")
    model = AutoAWQForCausalLM.from_pretrained(model_name)

    # Configure quantization
    quant_config = {
        "zero_point": True,
        "q_group_size": 128,
        "w_bit": 4,
        "version": "GEMM",
    }

    print(f"\n  Quantization config:")
    for k, v in quant_config.items():
        print(f"    {k}: {v}")

    # Quantize
    print(f"\n  Running AWQ quantization...")
    start_time = time.time()

    # Use built-in calibration data
    model.quantize(tokenizer, quant_config=quant_config)

    quant_time = time.time() - start_time
    print(f"  Quantization time: {quant_time:.1f} seconds")

    # Save
    import tempfile
    import os

    save_dir = tempfile.mkdtemp(prefix="awq_model_")
    print(f"\n  Saving quantized model to: {save_dir}")
    model.save_quantized(save_dir)
    tokenizer.save_pretrained(save_dir)

    # Check saved size
    saved_size = sum(
        os.path.getsize(os.path.join(save_dir, f))
        for f in os.listdir(save_dir)
        if os.path.isfile(os.path.join(save_dir, f))
    )
    print(f"  Saved size: {saved_size / 1e6:.1f} MB")

    # Test generation
    print(f"\n  Testing quantized model...")
    test_prompt = "Artificial intelligence is"
    inputs = tokenizer(test_prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=False,
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"  Prompt: '{test_prompt}'")
    print(f"  Output: {generated[:200]}")

    # Clean up
    import shutil
    shutil.rmtree(save_dir)
    del model
    torch.cuda.empty_cache()

else:
    print(f"""
  AutoAWQ Workflow (code reference):

  # Install
  pip install autoawq

  # In Python
  from awq import AutoAWQForCausalLM
  from transformers import AutoTokenizer

  model_name = "meta-llama/Llama-3.2-1B"
  tokenizer = AutoTokenizer.from_pretrained(model_name)
  model = AutoAWQForCausalLM.from_pretrained(model_name)

  # Configure
  quant_config = {{
      "zero_point": True,
      "q_group_size": 128,
      "w_bit": 4,
      "version": "GEMM",
  }}

  # Quantize (uses built-in calibration data by default)
  model.quantize(tokenizer, quant_config=quant_config)

  # Save
  model.save_quantized("my-model-awq-4bit")
  tokenizer.save_pretrained("my-model-awq-4bit")

  # Later: Load quantized model
  model = AutoAWQForCausalLM.from_quantized("my-model-awq-4bit")
""")

# =====================================================================
# PART 9: Loading Pre-Quantized AWQ Models
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 9: Using Pre-Quantized AWQ Models from Hub")
print("=" * 70)

print(f"""
  Many models on Hugging Face Hub are already AWQ-quantized.
  Load them directly with no quantization step:

  Common providers:
  - TheBloke (thousands of AWQ models)
  - hugging-quants
  - Official model repos with AWQ variants

  Loading a pre-quantized AWQ model:
  -------------------------------------------------------
  from awq import AutoAWQForCausalLM
  from transformers import AutoTokenizer

  model_name = "TheBloke/Llama-2-7B-AWQ"
  tokenizer = AutoTokenizer.from_pretrained(model_name)
  model = AutoAWQForCausalLM.from_quantized(model_name)
  -------------------------------------------------------

  Or using transformers directly (with AWQ support):
  -------------------------------------------------------
  from transformers import AutoModelForCausalLM, AutoTokenizer

  model = AutoModelForCausalLM.from_pretrained(
      "TheBloke/Llama-2-7B-AWQ",
      device_map="auto",
  )
  -------------------------------------------------------

  AWQ vs GPTQ model naming on Hub:
    "model-name-AWQ"   -> AWQ quantized
    "model-name-GPTQ"  -> GPTQ quantized
    Both are 4-bit, both are good. Pick based on your inference stack.
""")

# =====================================================================
# PART 10: Summary
# =====================================================================

print("=" * 70)
print("PART 10: Summary")
print("=" * 70)

print(f"""
  AWQ Key Points:
  -------------------------------------------------------

  1. Core insight: Not all weights matter equally. Channels with
     large activations (salient channels) need careful quantization.

  2. Method: Scale up salient weights BEFORE quantization so they
     get more of the quantization range. Unscale AFTER.

  3. The scaling factor s_c = activation_magnitude_c ^ alpha,
     where alpha (~0.5) is found by grid search.

  4. AWQ keeps everything in uniform 4-bit (no mixed precision),
     making it hardware-friendly and fast at inference.

  5. AWQ and GPTQ achieve similar quality at 4-bit, but AWQ is:
     - Faster to quantize (no Hessian inversion)
     - More robust to calibration data distribution
     - Simpler to implement and understand

  When to use AWQ:
  - Fast, simple quantization
  - Robust to calibration data domain
  - Need efficient inference (GEMM/GEMV kernels)
  - Sharing quantized models (pre-quantize, load fast)

  When to consider GPTQ instead:
  - Need mathematically optimal quantization
  - Have perfect calibration data
  - Established tooling ecosystem (vLLM, TGI)

  In practice: Both are excellent. Try both and pick the one
  that gives better perplexity on YOUR evaluation data.
""")

print("=" * 70)
print("DONE!")
print("=" * 70)
