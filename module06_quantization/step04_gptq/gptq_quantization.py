"""
Module 06, Step 04: GPTQ Quantization
======================================

Demonstrate the GPTQ quantization workflow:
  1. Simulate the GPTQ algorithm from scratch (NumPy)
  2. Use AutoGPTQ library to quantize a real model (if available)
  3. Compare quantized vs original model quality and size

Requires: CUDA GPU for AutoGPTQ (NumPy simulation runs on CPU)
  pip install auto-gptq optimum
"""

import numpy as np
import time

# =====================================================================
# PART 1: Understanding GPTQ -- From-Scratch Simulation
# =====================================================================

print("=" * 70)
print("PART 1: GPTQ Algorithm Simulation (NumPy)")
print("=" * 70)

print("""
  GPTQ quantizes weights one column at a time, compensating for each
  rounding error by adjusting the remaining (unquantized) weights.

  We'll demonstrate this on a small matrix to see how it works.
""")

np.random.seed(42)

# Simulate a small linear layer: y = W @ x
d_out, d_in = 8, 16
W_original = np.random.randn(d_out, d_in).astype(np.float32) * 0.1

# Simulate calibration data (used to compute the Hessian)
n_samples = 64
X_calib = np.random.randn(n_samples, d_in).astype(np.float32)

print(f"  Weight matrix: {W_original.shape} (d_out={d_out}, d_in={d_in})")
print(f"  Calibration samples: {n_samples}")

# =====================================================================
# PART 2: Round-to-Nearest (Naive Baseline)
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 2: Round-to-Nearest Quantization (Baseline)")
print("=" * 70)

def quantize_rtn(W, num_bits=4):
    """Round-to-nearest quantization (naive approach)."""
    qmax = 2 ** (num_bits - 1) - 1  # 7 for 4-bit

    # Per-channel scale
    scales = np.max(np.abs(W), axis=1, keepdims=True) / qmax
    scales = np.maximum(scales, 1e-10)

    # Quantize
    W_q = np.clip(np.round(W / scales), -qmax, qmax)

    # Dequantize
    W_deq = W_q * scales

    return W_deq, scales


W_rtn, scales_rtn = quantize_rtn(W_original, num_bits=4)

# Measure error using calibration data
Y_original = W_original @ X_calib.T  # (d_out, n_samples)
Y_rtn = W_rtn @ X_calib.T

mse_rtn = np.mean((Y_original - Y_rtn) ** 2)
print(f"\n  Round-to-nearest (4-bit):")
print(f"  Output MSE: {mse_rtn:.8f}")
print(f"  Weight MSE: {np.mean((W_original - W_rtn)**2):.8f}")

# =====================================================================
# PART 3: GPTQ Algorithm (From Scratch)
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 3: GPTQ Algorithm (Column-by-Column with Compensation)")
print("=" * 70)

def gptq_quantize(W, X_calib, num_bits=4, block_size=4, damp_percent=0.01):
    """
    Simplified GPTQ algorithm.

    For each column (or block of columns):
      1. Quantize the column(s)
      2. Compute rounding error
      3. Compensate by adjusting remaining columns using the Hessian

    Args:
        W: Weight matrix (d_out x d_in)
        X_calib: Calibration data (n_samples x d_in)
        num_bits: Quantization bits
        block_size: Process this many columns at once
        damp_percent: Dampening for numerical stability

    Returns:
        W_q: Dequantized weight matrix
        scales: Per-channel scale factors
    """
    d_out, d_in = W.shape
    qmax = 2 ** (num_bits - 1) - 1

    # Step 1: Compute the Hessian (input covariance)
    # H = X^T @ X / n_samples
    H = (X_calib.T @ X_calib) / X_calib.shape[0]

    # Add dampening for numerical stability
    diag_mean = np.mean(np.diag(H))
    H += damp_percent * diag_mean * np.eye(d_in)

    # Step 2: Compute H_inv (inverse Hessian) using Cholesky
    try:
        L = np.linalg.cholesky(H)
        H_inv = np.linalg.inv(L.T) @ np.linalg.inv(L)
    except np.linalg.LinAlgError:
        # Fallback: use pseudoinverse
        H_inv = np.linalg.pinv(H)

    # Step 3: Per-channel scales (computed upfront)
    scales = np.max(np.abs(W), axis=1, keepdims=True) / qmax
    scales = np.maximum(scales, 1e-10)

    # Step 4: GPTQ column-by-column quantization
    W_q = W.copy()

    for col_start in range(0, d_in, block_size):
        col_end = min(col_start + block_size, d_in)

        # Quantize this block of columns
        for col in range(col_start, col_end):
            # Current weight values for this column (across all rows)
            w_col = W_q[:, col]

            # Quantize
            q_col = np.clip(np.round(w_col / scales[:, 0]), -qmax, qmax)
            w_col_quant = q_col * scales[:, 0]

            # Rounding error
            error = w_col - w_col_quant

            # Store quantized value
            W_q[:, col] = w_col_quant

            # Compensate remaining columns in this block
            if col + 1 < col_end:
                # Update remaining columns using Hessian information
                h_diag = H_inv[col, col]
                if h_diag > 1e-10:
                    for remaining_col in range(col + 1, col_end):
                        adjustment = error * (H_inv[col, remaining_col] / h_diag)
                        W_q[:, remaining_col] += adjustment

        # After processing the block, compensate ALL remaining columns
        if col_end < d_in:
            # Block error compensation for remaining columns
            block_cols = list(range(col_start, col_end))
            remaining_cols = list(range(col_end, d_in))

            block_error = W.copy()[:, block_cols] - W_q[:, block_cols]

            # Compute compensation using Hessian
            H_block_remaining = H_inv[np.ix_(block_cols, remaining_cols)]
            H_block_block = H_inv[np.ix_(block_cols, block_cols)]

            try:
                H_bb_inv = np.linalg.inv(H_block_block)
                compensation = block_error @ H_bb_inv @ H_block_remaining
                W_q[:, remaining_cols] += compensation
            except np.linalg.LinAlgError:
                pass  # Skip if singular

    return W_q, scales


print(f"\n  Running GPTQ quantization (4-bit, block_size=4)...")
start_time = time.time()
W_gptq, scales_gptq = gptq_quantize(W_original, X_calib, num_bits=4, block_size=4)
elapsed = time.time() - start_time
print(f"  Time: {elapsed:.3f}s")

# Measure error
Y_gptq = W_gptq @ X_calib.T
mse_gptq = np.mean((Y_original - Y_gptq) ** 2)

print(f"\n  GPTQ (4-bit):")
print(f"  Output MSE: {mse_gptq:.8f}")
print(f"  Weight MSE: {np.mean((W_original - W_gptq)**2):.8f}")

# =====================================================================
# PART 4: Comparison
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 4: RTN vs GPTQ Comparison")
print("=" * 70)

improvement = mse_rtn / mse_gptq if mse_gptq > 0 else float('inf')

print(f"\n  {'Method':<25s} {'Output MSE':>15s} {'Weight MSE':>15s}")
print(f"  {'-'*25} {'-'*15} {'-'*15}")
print(f"  {'Round-to-nearest':<25s} {mse_rtn:>15.8f} {np.mean((W_original - W_rtn)**2):>15.8f}")
print(f"  {'GPTQ':<25s} {mse_gptq:>15.8f} {np.mean((W_original - W_gptq)**2):>15.8f}")
print(f"\n  GPTQ output error is {improvement:.1f}x {'lower' if improvement > 1 else 'higher'} than RTN")

print(f"""
  Key insight: GPTQ's weight MSE may be HIGHER than RTN,
  but its OUTPUT MSE is LOWER. This is because GPTQ optimizes
  for output accuracy (using the Hessian), not weight accuracy.
  It may distort some weights more to keep the output close.
""")

# =====================================================================
# PART 5: Effect of Block Size
# =====================================================================

print("=" * 70)
print("PART 5: Effect of Block Size")
print("=" * 70)

print(f"\n  Block size controls how many columns are processed together.")
print(f"  Larger blocks = faster but slightly worse compensation.\n")

block_sizes = [1, 2, 4, 8, 16]
print(f"  {'Block Size':>12s} {'Output MSE':>15s} {'Time (ms)':>12s} {'vs RTN':>10s}")
print(f"  {'-'*12} {'-'*15} {'-'*12} {'-'*10}")

for bs in block_sizes:
    start = time.time()
    W_q, _ = gptq_quantize(W_original, X_calib, num_bits=4, block_size=bs)
    t = (time.time() - start) * 1000

    Y_q = W_q @ X_calib.T
    mse = np.mean((Y_original - Y_q) ** 2)
    ratio = mse_rtn / mse if mse > 0 else float('inf')

    print(f"  {bs:>12d} {mse:>15.8f} {t:>10.1f} ms {ratio:>9.1f}x")

print(f"\n  block_size=1 is optimal but slowest (processes one column at a time)")
print(f"  block_size=128 is the default in practice (good speed/quality tradeoff)")

# =====================================================================
# PART 6: Effect of Number of Calibration Samples
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 6: Effect of Calibration Dataset Size")
print("=" * 70)

sample_counts = [4, 16, 64, 256, 1024]
print(f"\n  {'Samples':>10s} {'Output MSE':>15s} {'vs RTN':>10s}")
print(f"  {'-'*10} {'-'*15} {'-'*10}")

for n in sample_counts:
    X_sub = np.random.randn(n, d_in).astype(np.float32)
    W_q, _ = gptq_quantize(W_original, X_sub, num_bits=4, block_size=4)

    Y_q = W_q @ X_calib.T  # Always evaluate on the same data
    mse = np.mean((Y_original - Y_q) ** 2)
    ratio = mse_rtn / mse if mse > 0 else float('inf')

    print(f"  {n:>10d} {mse:>15.8f} {ratio:>9.1f}x")

print(f"\n  Even 64 samples give a good Hessian estimate.")
print(f"  Diminishing returns beyond ~256 samples.")

# =====================================================================
# PART 7: Bit Width Comparison
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 7: Different Bit Widths")
print("=" * 70)

print(f"\n  {'Bits':>6s} {'Levels':>8s} {'RTN MSE':>15s} {'GPTQ MSE':>15s} {'Improvement':>13s}")
print(f"  {'-'*6} {'-'*8} {'-'*15} {'-'*15} {'-'*13}")

for bits in [2, 3, 4, 8]:
    W_rtn_b, _ = quantize_rtn(W_original, num_bits=bits)
    W_gptq_b, _ = gptq_quantize(W_original, X_calib, num_bits=bits, block_size=4)

    Y_rtn_b = W_rtn_b @ X_calib.T
    Y_gptq_b = W_gptq_b @ X_calib.T

    mse_r = np.mean((Y_original - Y_rtn_b) ** 2)
    mse_g = np.mean((Y_original - Y_gptq_b) ** 2)
    imp = mse_r / mse_g if mse_g > 0 else float('inf')

    levels = 2 ** bits
    print(f"  {bits:>6d} {levels:>8d} {mse_r:>15.8f} {mse_g:>15.8f} {imp:>12.1f}x")

print(f"""
  Observations:
  - GPTQ's advantage is largest at low bit widths (2-3 bit)
  - At 8-bit, RTN and GPTQ are very close (enough levels to be precise)
  - At 2-bit, even GPTQ struggles (only 4 levels!)
  - 4-bit is the sweet spot: good compression with manageable error
""")

# =====================================================================
# PART 8: AutoGPTQ on a Real Model (if available)
# =====================================================================

print("=" * 70)
print("PART 8: AutoGPTQ on a Real Model")
print("=" * 70)

import torch

try:
    from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
    from transformers import AutoTokenizer
    AUTOGPTQ_AVAILABLE = True
    print(f"\n  AutoGPTQ is available!")
except ImportError:
    AUTOGPTQ_AVAILABLE = False
    print(f"\n  AutoGPTQ not installed. Install with: pip install auto-gptq")
    print(f"  Showing the workflow with code examples instead.")

if AUTOGPTQ_AVAILABLE and torch.cuda.is_available():
    # Use a small model for demonstration
    model_name = "gpt2"
    print(f"\n  Using model: {model_name}")
    print(f"  (Small model for fast demonstration)")

    # Step 1: Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Step 2: Configure quantization
    quantize_config = BaseQuantizeConfig(
        bits=4,
        group_size=128,
        desc_act=False,
        damp_percent=0.1,
    )

    print(f"\n  Quantization config:")
    print(f"    bits: 4")
    print(f"    group_size: 128")
    print(f"    desc_act: False (no activation reordering)")
    print(f"    damp_percent: 0.1")

    # Step 3: Load model
    print(f"\n  Loading {model_name} in fp16...")
    model = AutoGPTQForCausalLM.from_pretrained(
        model_name,
        quantize_config=quantize_config,
    )

    # Step 4: Prepare calibration data
    print(f"  Preparing calibration data...")
    calibration_texts = [
        "The quick brown fox jumps over the lazy dog. In machine learning, models learn patterns from data.",
        "Natural language processing enables computers to understand human language. Transformers revolutionized NLP.",
        "Deep learning uses neural networks with many layers. Each layer learns increasingly abstract features.",
        "Quantization reduces model precision from 32-bit to 4-bit. This dramatically reduces memory requirements.",
        "Large language models contain billions of parameters. They can generate coherent text and answer questions.",
        "Transfer learning allows a model trained on one task to be applied to another related task.",
        "Attention mechanisms allow models to focus on relevant parts of the input when generating each output token.",
        "Gradient descent optimizes model parameters by moving in the direction that reduces the loss function.",
        "Backpropagation computes gradients through the network by applying the chain rule of calculus.",
        "Tokenization converts text into numerical tokens that the model can process as input.",
        "The transformer architecture consists of self-attention layers and feed-forward networks.",
        "Fine-tuning adapts a pre-trained model to a specific downstream task using a smaller dataset.",
        "Batch normalization stabilizes training by normalizing layer inputs to have zero mean and unit variance.",
        "Dropout randomly deactivates neurons during training to prevent overfitting and improve generalization.",
        "The softmax function converts raw logits into a probability distribution over possible output tokens.",
        "Embeddings map discrete tokens to continuous vector representations in a high-dimensional space.",
    ]

    calibration_dataset = []
    for text in calibration_texts:
        tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        calibration_dataset.append(tokens)

    print(f"  Calibration samples: {len(calibration_dataset)}")

    # Step 5: Quantize
    print(f"\n  Running GPTQ quantization...")
    start_time = time.time()
    model.quantize(calibration_dataset)
    quant_time = time.time() - start_time
    print(f"  Quantization time: {quant_time:.1f} seconds")

    # Step 6: Save quantized model
    import tempfile
    import os

    save_dir = tempfile.mkdtemp(prefix="gptq_model_")
    print(f"\n  Saving quantized model to: {save_dir}")
    model.save_quantized(save_dir)

    # Compare sizes
    original_size = sum(
        p.numel() * p.element_size() for p in model.model.parameters()
    )

    saved_files = os.listdir(save_dir)
    saved_size = sum(
        os.path.getsize(os.path.join(save_dir, f))
        for f in saved_files
    )

    print(f"\n  Saved files: {saved_files}")
    print(f"  Original model size (fp32): {sum(p.numel() for p in model.model.parameters()) * 4 / 1e6:.1f} MB")
    print(f"  Saved quantized size: {saved_size / 1e6:.1f} MB")

    # Step 7: Test generation
    print(f"\n  Testing quantized model generation...")
    test_prompt = "Machine learning is"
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
  AutoGPTQ Workflow (code reference):

  # Step 1: Install
  pip install auto-gptq optimum

  # Step 2: In Python
  from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
  from transformers import AutoTokenizer

  model_name = "meta-llama/Llama-3.2-1B"
  tokenizer = AutoTokenizer.from_pretrained(model_name)

  # Configure
  quantize_config = BaseQuantizeConfig(
      bits=4,
      group_size=128,
      desc_act=False,
  )

  # Load
  model = AutoGPTQForCausalLM.from_pretrained(
      model_name, quantize_config
  )

  # Prepare calibration data
  texts = ["Example text 1...", "Example text 2...", ...]
  dataset = [tokenizer(t, return_tensors="pt") for t in texts]

  # Quantize (this is the GPTQ algorithm)
  model.quantize(dataset)

  # Save
  model.save_quantized("my-model-gptq-4bit")

  # Later, load the quantized model (fast!)
  model = AutoGPTQForCausalLM.from_quantized("my-model-gptq-4bit")
""")

# =====================================================================
# PART 9: Loading Pre-Quantized Models from Hub
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 9: Using Pre-Quantized GPTQ Models")
print("=" * 70)

print(f"""
  Many models on Hugging Face Hub are already GPTQ-quantized.
  You can load them directly without doing quantization yourself.

  Popular GPTQ model providers:
  - TheBloke (thousands of GPTQ models)
  - Many official model repos include GPTQ variants

  Loading a pre-quantized model:
  -------------------------------------------------------
  from transformers import AutoModelForCausalLM, AutoTokenizer

  # Method 1: Using transformers (built-in GPTQ support)
  model = AutoModelForCausalLM.from_pretrained(
      "TheBloke/Llama-2-7B-GPTQ",
      device_map="auto",
  )

  # Method 2: Using AutoGPTQ directly
  from auto_gptq import AutoGPTQForCausalLM
  model = AutoGPTQForCausalLM.from_quantized(
      "TheBloke/Llama-2-7B-GPTQ",
      device="cuda:0",
  )
  -------------------------------------------------------

  Common GPTQ model naming conventions:
  - "model-name-GPTQ" (4-bit, group_size=128, default)
  - "model-name-3bit-GPTQ" (3-bit variant)
  - "model-name-GPTQ-128g" (group_size=128, explicit)

  The quantize_config.json inside the repo tells you the settings:
  {{
    "bits": 4,
    "group_size": 128,
    "damp_percent": 0.1,
    "desc_act": false,
    "sym": true,
    "model_name_or_path": "...",
    "model_file_base_name": "model"
  }}
""")

# =====================================================================
# PART 10: GPTQ vs Larger Matrix Simulation
# =====================================================================

print("=" * 70)
print("PART 10: GPTQ on Larger Matrix (Realistic Size)")
print("=" * 70)

# Simulate a more realistically-sized layer
d_out_large, d_in_large = 256, 512
W_large = np.random.randn(d_out_large, d_in_large).astype(np.float32) * 0.02
X_calib_large = np.random.randn(128, d_in_large).astype(np.float32)

Y_large_original = W_large @ X_calib_large.T

print(f"\n  Layer size: {d_out_large} x {d_in_large} ({d_out_large * d_in_large:,} weights)")
print(f"  Calibration samples: 128")

# RTN
W_rtn_large, _ = quantize_rtn(W_large, num_bits=4)
Y_rtn_large = W_rtn_large @ X_calib_large.T
mse_rtn_large = np.mean((Y_large_original - Y_rtn_large) ** 2)

# GPTQ
start = time.time()
W_gptq_large, _ = gptq_quantize(W_large, X_calib_large, num_bits=4, block_size=128)
gptq_time = time.time() - start
Y_gptq_large = W_gptq_large @ X_calib_large.T
mse_gptq_large = np.mean((Y_large_original - Y_gptq_large) ** 2)

improvement_large = mse_rtn_large / mse_gptq_large if mse_gptq_large > 0 else float('inf')

print(f"\n  {'Method':<20s} {'Output MSE':>15s} {'Time':>10s}")
print(f"  {'-'*20} {'-'*15} {'-'*10}")
print(f"  {'RTN (round-to-near)':<20s} {mse_rtn_large:>15.10f} {'<1 ms':>10s}")
print(f"  {'GPTQ (block=128)':<20s} {mse_gptq_large:>15.10f} {gptq_time*1000:>8.0f} ms")
print(f"\n  GPTQ output error is {improvement_large:.1f}x lower than RTN")

# Memory savings
original_bytes = d_out_large * d_in_large * 4  # fp32
quantized_bytes = d_out_large * d_in_large * 0.5  # 4-bit
scales_bytes = d_out_large * (d_in_large // 128) * 2  # fp16 scales

print(f"\n  Memory:")
print(f"    Original (fp32):  {original_bytes:>10,} bytes")
print(f"    Quantized (4-bit): {int(quantized_bytes + scales_bytes):>10,} bytes")
print(f"    Compression:       {original_bytes / (quantized_bytes + scales_bytes):.2f}x")

# =====================================================================
# PART 11: Summary
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 11: Summary")
print("=" * 70)

print(f"""
  GPTQ Key Points:
  -------------------------------------------------------

  1. GPTQ quantizes weights column-by-column, compensating for each
     rounding error by adjusting remaining weights using the Hessian.

  2. This error compensation is what makes GPTQ much better than
     naive round-to-nearest, especially at low bit widths (3-4 bit).

  3. GPTQ needs a small calibration dataset (~128 samples) to compute
     the Hessian, but quantization itself is fast (minutes, not hours).

  4. The quantized model is saved to disk and loaded directly --
     no quantization happens at load time (unlike BitsAndBytes).

  5. Group size (default 128) trades quality for overhead:
     smaller groups = better quality but more scale factors to store.

  6. In practice, GPTQ 4-bit achieves ~99% of fp16 quality on most
     benchmarks, while using 75% less memory.

  When to use GPTQ:
  - You want a pre-quantized model for fast loading
  - You need consistent inference speed (no on-the-fly quantization)
  - You can afford a one-time quantization step
  - You want to share quantized models (save once, load anywhere)

  When NOT to use GPTQ:
  - You need to fine-tune (use QLoRA/BitsAndBytes instead)
  - You don't have calibration data
  - You need 8-bit (use BitsAndBytes int8 instead)
""")

print("=" * 70)
print("DONE!")
print("=" * 70)
