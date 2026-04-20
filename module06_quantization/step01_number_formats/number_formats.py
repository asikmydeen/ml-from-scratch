"""
Module 06, Step 01: Number Formats for Machine Learning
========================================================

Explore how computers represent numbers and why it matters for ML:
  1. Binary representations of fp32, fp16, bf16
  2. Overflow and underflow demonstrations
  3. Precision comparison across formats
  4. Model memory calculations
"""

import numpy as np
import struct
import torch

# =====================================================================
# PART 1: Binary Representation of Numbers
# =====================================================================

print("=" * 70)
print("PART 1: Binary Representation of Numbers")
print("=" * 70)

def float32_to_binary(value):
    """Convert a float32 value to its binary representation."""
    packed = struct.pack('>f', value)
    binary = ''.join(f'{byte:08b}' for byte in packed)
    sign = binary[0]
    exponent = binary[1:9]
    mantissa = binary[9:]
    return sign, exponent, mantissa

def float16_to_binary(value):
    """Convert a float16 value to its binary representation."""
    arr = np.float16(value)
    packed = arr.tobytes()
    binary = ''.join(f'{byte:08b}' for byte in packed[::-1])  # little-endian
    sign = binary[0]
    exponent = binary[1:6]
    mantissa = binary[6:]
    return sign, exponent, mantissa

# Show float32 representation
values = [1.0, -1.0, 3.14159, 0.1, 100000.0, 0.000001]

print(f"\n--- Float32 (32 bits: 1 sign + 8 exponent + 23 mantissa) ---")
print(f"  {'Value':>12s}  {'Sign':>4s}  {'Exponent':>10s}  {'Mantissa':>25s}")
print(f"  {'-'*12}  {'-'*4}  {'-'*10}  {'-'*25}")

for v in values:
    s, e, m = float32_to_binary(v)
    print(f"  {v:>12.6f}  {s:>4s}  {e:>10s}  {m[:16]}...")

print(f"\n--- Float16 (16 bits: 1 sign + 5 exponent + 10 mantissa) ---")
print(f"  {'Value':>12s}  {'Sign':>4s}  {'Exponent':>7s}  {'Mantissa':>12s}")
print(f"  {'-'*12}  {'-'*4}  {'-'*7}  {'-'*12}")

for v in values:
    try:
        s, e, m = float16_to_binary(v)
        fp16_val = np.float16(v)
        print(f"  {v:>12.6f}  {s:>4s}  {e:>7s}  {m:>12s}  (stored as {float(fp16_val):.6f})")
    except (OverflowError, RuntimeWarning):
        print(f"  {v:>12.6f}  OVERFLOW in fp16!")

# =====================================================================
# PART 2: Overflow and Underflow in fp16
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 2: Overflow and Underflow in fp16")
print("=" * 70)

print(f"\n--- fp16 Range ---")
print(f"  Max positive:  {np.finfo(np.float16).max}")
print(f"  Min positive:  {np.finfo(np.float16).tiny}")
print(f"  Min (most neg): {np.finfo(np.float16).min}")

print(f"\n--- fp32 Range (for comparison) ---")
print(f"  Max positive:  {np.finfo(np.float32).max}")
print(f"  Min positive:  {np.finfo(np.float32).tiny}")

# Demonstrate overflow
print(f"\n--- Overflow Demo ---")
test_values = [10000, 50000, 65000, 65504, 65520, 100000]
for v in test_values:
    fp16 = np.float16(v)
    status = "OK" if np.isfinite(fp16) else "OVERFLOW -> inf!"
    print(f"  fp32: {v:>8.0f}  ->  fp16: {float(fp16):>10.1f}  {status}")

# Demonstrate underflow
print(f"\n--- Underflow Demo (small values vanish) ---")
small_values = [1e-4, 1e-6, 1e-7, 5e-8, 1e-8]
for v in small_values:
    fp16 = np.float16(v)
    lost = abs(float(fp16) - v) / abs(v) * 100 if v != 0 else 0
    status = "ZERO (underflow!)" if fp16 == 0 else f"~{lost:.1f}% error"
    print(f"  fp32: {v:.1e}  ->  fp16: {float(fp16):.1e}  {status}")

# Demonstrate why this matters for training
print(f"\n--- Why This Matters for Training ---")
print(f"  Gradients can be very small (1e-7) or large (1e5)")
print(f"  In fp16: small gradients underflow to 0 -> learning stops!")
print(f"  In fp16: large values overflow to inf -> training crashes!")
print(f"  Solution: use bf16 (same range as fp32) or loss scaling")

# =====================================================================
# PART 3: BFloat16 vs Float16
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 3: BFloat16 vs Float16")
print("=" * 70)

# Compare the three formats
print(f"\n--- Format Comparison ---")
print(f"  {'Property':<20s} {'fp32':>12s} {'fp16':>12s} {'bf16':>12s}")
print(f"  {'-'*20} {'-'*12} {'-'*12} {'-'*12}")
print(f"  {'Total bits':<20s} {'32':>12s} {'16':>12s} {'16':>12s}")
print(f"  {'Sign bits':<20s} {'1':>12s} {'1':>12s} {'1':>12s}")
print(f"  {'Exponent bits':<20s} {'8':>12s} {'5':>12s} {'8':>12s}")
print(f"  {'Mantissa bits':<20s} {'23':>12s} {'10':>12s} {'7':>12s}")
print(f"  {'Max value':<20s} {'3.4e38':>12s} {'65504':>12s} {'3.4e38':>12s}")
print(f"  {'Precision (digits)':<20s} {'~7':>12s} {'~3':>12s} {'~2':>12s}")
print(f"  {'Memory/param':<20s} {'4 bytes':>12s} {'2 bytes':>12s} {'2 bytes':>12s}")

# Compare precision
print(f"\n--- Precision Comparison ---")
test_values = [3.14159265, 1.23456789, 100.567, 0.123456, 50000.0]

print(f"  {'fp32':>14s} {'fp16':>14s} {'bf16':>14s} {'fp16 err':>10s} {'bf16 err':>10s}")
print(f"  {'-'*14} {'-'*14} {'-'*14} {'-'*10} {'-'*10}")

for v in test_values:
    fp32 = np.float32(v)
    fp16 = np.float16(v)
    bf16 = float(torch.tensor(v, dtype=torch.bfloat16).item())

    fp16_err = abs(float(fp16) - float(fp32)) / abs(float(fp32)) * 100
    bf16_err = abs(bf16 - float(fp32)) / abs(float(fp32)) * 100

    print(f"  {float(fp32):>14.6f} {float(fp16):>14.6f} {bf16:>14.6f} {fp16_err:>9.4f}% {bf16_err:>9.4f}%")

# Show bf16 advantage: no overflow on large values
print(f"\n--- bf16 Advantage: No Overflow ---")
large_values = [50000, 65504, 100000, 1e10, 1e30]
print(f"  {'Value':>12s} {'fp16':>14s} {'bf16':>14s}")
print(f"  {'-'*12} {'-'*14} {'-'*14}")
for v in large_values:
    fp16 = float(np.float16(v))
    bf16 = float(torch.tensor(v, dtype=torch.bfloat16).item())
    print(f"  {v:>12.1e} {fp16:>14.1f} {bf16:>14.1e}")

# =====================================================================
# PART 4: Integer Quantization Levels
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 4: Integer Quantization (int8, int4)")
print("=" * 70)

print(f"\n--- int8: 256 levels ---")
print(f"  Range: -128 to +127 (signed)")
print(f"  All possible values: [-128, -127, ..., -1, 0, 1, ..., 126, 127]")
print(f"  Memory: 1 byte per value")

print(f"\n--- int4: 16 levels ---")
print(f"  Range: -8 to +7 (signed)")
print(f"  All possible values: [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7]")
print(f"  Memory: 0.5 bytes per value (two int4 packed in one byte)")

# Visualize quantization levels
print(f"\n--- Quantization Level Density ---")
print(f"  int4 (16 levels):  |{'|'.join(['*'] * 16)}|")
print(f"  int8 (256 levels): |{'*' * 50}| (256 levels, showing 50)")
print(f"  fp16 (1024 levels between each power of 2)")
print(f"  fp32 (~8M levels between each power of 2)")

# Show what quantization does
print(f"\n--- What Quantization Does ---")
original_weights = np.array([0.132, -0.017, 0.891, -0.456, 0.023, 0.567, -0.234, 0.789])
print(f"  Original weights (fp32): {original_weights}")

# Simulate int8 quantization
scale = (original_weights.max() - original_weights.min()) / 255
zero_point = int(-original_weights.min() / scale)
quantized = np.round(original_weights / scale + zero_point).astype(np.int8)
dequantized = (quantized.astype(np.float32) - zero_point) * scale

print(f"  Int8 quantized:          {quantized}")
print(f"  Dequantized:             {np.round(dequantized, 4)}")
print(f"  Quantization error:      {np.round(original_weights - dequantized, 6)}")
print(f"  Mean absolute error:     {np.mean(np.abs(original_weights - dequantized)):.6f}")

# =====================================================================
# PART 5: Model Memory Calculations
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 5: Model Memory Requirements")
print("=" * 70)

models = [
    ("DistilBERT", 66_000_000),
    ("BERT-base", 110_000_000),
    ("GPT-2", 124_000_000),
    ("Llama 3.2 1B", 1_000_000_000),
    ("Gemma 2 2B", 2_000_000_000),
    ("Llama 3.2 3B", 3_000_000_000),
    ("Llama 3.1 8B", 8_000_000_000),
    ("Llama 3.1 70B", 70_000_000_000),
    ("Llama 3.1 405B", 405_000_000_000),
]

print(f"\n  {'Model':<18s} {'Params':>10s} {'fp32':>8s} {'fp16':>8s} {'int8':>8s} {'int4':>8s}")
print(f"  {'-'*18} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

for name, params in models:
    fp32 = params * 4 / 1e9
    fp16 = params * 2 / 1e9
    int8 = params * 1 / 1e9
    int4 = params * 0.5 / 1e9

    # Choose appropriate unit
    def fmt(gb):
        if gb >= 1:
            return f"{gb:.1f} GB"
        return f"{gb*1000:.0f} MB"

    print(f"  {name:<18s} {params/1e9:>9.1f}B {fmt(fp32):>8s} {fmt(fp16):>8s} {fmt(int8):>8s} {fmt(int4):>8s}")

# =====================================================================
# PART 6: Practical Implications
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 6: Practical Implications (Which Format for What?)")
print("=" * 70)

print(f"""
  Use Case                   Recommended Format    Why
  -------------------------  --------------------  -------------------------
  Research / debugging       fp32                  Maximum precision
  Training                   bf16                  Half memory, full range
  Training (older GPU)       fp16 + loss scaling   When bf16 not supported
  Inference (GPU)            fp16 or bf16          Good balance
  Inference (memory tight)   int8                  4x less memory, minimal loss
  Inference (very tight)     int4 (GPTQ/AWQ/NF4)  8x less memory, some loss
  Edge / mobile              int4 GGUF             Minimal memory, CPU-friendly

  GPU Support:
  +-----------+--------+--------+--------+--------+
  | GPU       | fp32   | fp16   | bf16   | int8   |
  +-----------+--------+--------+--------+--------+
  | V100      | Yes    | Yes    | No     | Yes    |
  | A100      | Yes    | Yes    | Yes    | Yes    |
  | RTX 3090  | Yes    | Yes    | No*    | Yes    |
  | RTX 4090  | Yes    | Yes    | Yes    | Yes    |
  | L40S      | Yes    | Yes    | Yes    | Yes    |
  +-----------+--------+--------+--------+--------+
  * RTX 3090 has limited bf16 support
""")

# =====================================================================
# PART 7: PyTorch dtype demo
# =====================================================================

print("=" * 70)
print("PART 7: PyTorch Number Formats in Practice")
print("=" * 70)

# Creating tensors in different dtypes
value = 3.14159265358979

dtypes = [
    ("float32", torch.float32),
    ("float16", torch.float16),
    ("bfloat16", torch.bfloat16),
]

print(f"\n  Original value: {value}")
print(f"\n  {'Format':<12s} {'Stored Value':>16s} {'Error':>14s} {'Bytes':>8s}")
print(f"  {'-'*12} {'-'*16} {'-'*14} {'-'*8}")

for name, dtype in dtypes:
    t = torch.tensor(value, dtype=dtype)
    stored = t.item()
    error = abs(stored - value)
    bytes_per = t.element_size()
    print(f"  {name:<12s} {stored:>16.10f} {error:>14.10f} {bytes_per:>8d}")

# Memory comparison with a realistic tensor
print(f"\n--- Memory for a 4096 x 4096 weight matrix ---")
for name, dtype in dtypes + [("int8", torch.int8)]:
    t = torch.zeros(4096, 4096, dtype=dtype)
    size_mb = t.element_size() * t.numel() / 1e6
    print(f"  {name:<12s}: {size_mb:>8.1f} MB")

print("\n" + "=" * 70)
print("DONE!")
print("=" * 70)
