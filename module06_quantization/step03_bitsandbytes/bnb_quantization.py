"""
Module 06, Step 03: BitsAndBytes Quantization
==============================================

Load the same model in fp16, int8, and NF4 (4-bit).
Compare memory usage, inference speed, and output quality.

Requires: CUDA GPU, bitsandbytes library
  pip install bitsandbytes
"""

import torch
import time
import gc

# =====================================================================
# PART 1: Check Environment
# =====================================================================

print("=" * 70)
print("PART 1: Environment Check")
print("=" * 70)

if not torch.cuda.is_available():
    print("\n  ERROR: CUDA GPU required for bitsandbytes.")
    print("  This script cannot run on CPU.")
    print("  Please use a machine with an NVIDIA GPU.")
    raise SystemExit(1)

gpu_name = torch.cuda.get_device_name(0)
gpu_memory = torch.cuda.get_device_properties(0).total_mem / 1e9
print(f"\n  GPU: {gpu_name}")
print(f"  Total VRAM: {gpu_memory:.1f} GB")

try:
    import bitsandbytes as bnb
    print(f"  bitsandbytes version: {bnb.__version__}")
except ImportError:
    print("\n  ERROR: bitsandbytes not installed.")
    print("  Install with: pip install bitsandbytes")
    raise SystemExit(1)

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# =====================================================================
# PART 2: Choose Model
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 2: Loading Models in Different Precisions")
print("=" * 70)

# Try Gemma 2B first (better quality), fall back to GPT-2 (always available)
MODEL_CANDIDATES = [
    "google/gemma-2-2b",
    "google/gemma-2b",
    "microsoft/phi-2",
    "gpt2",
]

model_name = None
for candidate in MODEL_CANDIDATES:
    try:
        print(f"\n  Trying to load tokenizer for: {candidate}")
        tokenizer = AutoTokenizer.from_pretrained(candidate)
        model_name = candidate
        print(f"  SUCCESS: Using {model_name}")
        break
    except Exception as e:
        print(f"  Skipping {candidate}: {e}")

if model_name is None:
    print("  ERROR: Could not load any model. Check your internet connection.")
    raise SystemExit(1)

# Set pad token if needed (GPT-2 and some others don't have one)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# =====================================================================
# Helper Functions
# =====================================================================

def get_gpu_memory_mb():
    """Get current GPU memory usage in MB."""
    return torch.cuda.memory_allocated() / 1e6


def clear_gpu():
    """Free GPU memory."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def generate_text(model, tokenizer, prompt, max_new_tokens=50):
    """Generate text and return it along with timing."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    start_time = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # Greedy for reproducibility
            temperature=1.0,
        )
    elapsed = time.time() - start_time

    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    tokens_per_sec = len(generated_ids) / elapsed if elapsed > 0 else 0

    return generated_text, elapsed, tokens_per_sec


# =====================================================================
# PART 3: Load in FP16 (Baseline)
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 3: FP16 Model (Baseline)")
print("=" * 70)

clear_gpu()
mem_before = get_gpu_memory_mb()

print(f"\n  Loading {model_name} in fp16...")
model_fp16 = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
)

mem_fp16 = get_gpu_memory_mb() - mem_before
param_count = sum(p.numel() for p in model_fp16.parameters())
print(f"  Parameters: {param_count:,}")
print(f"  GPU Memory: {mem_fp16:.1f} MB ({mem_fp16/1024:.2f} GB)")
print(f"  Expected:   {param_count * 2 / 1e6:.1f} MB (params x 2 bytes for fp16)")

# Check dtypes
dtype_counts = {}
for name, param in model_fp16.named_parameters():
    dtype_str = str(param.dtype)
    dtype_counts[dtype_str] = dtype_counts.get(dtype_str, 0) + param.numel()

print(f"\n  Parameter dtypes:")
for dtype_str, count in sorted(dtype_counts.items()):
    pct = count / param_count * 100
    print(f"    {dtype_str}: {count:,} params ({pct:.1f}%)")

# =====================================================================
# PART 4: Load in INT8 (LLM.int8())
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 4: INT8 Model (LLM.int8())")
print("=" * 70)

# Free fp16 model temporarily
del model_fp16
clear_gpu()
mem_before = get_gpu_memory_mb()

print(f"\n  Loading {model_name} in int8 (LLM.int8())...")
print(f"  Config: BitsAndBytesConfig(load_in_8bit=True)")

quantization_config_8bit = BitsAndBytesConfig(
    load_in_8bit=True,
)

model_int8 = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config_8bit,
    device_map="auto",
)

mem_int8 = get_gpu_memory_mb() - mem_before
print(f"  GPU Memory: {mem_int8:.1f} MB ({mem_int8/1024:.2f} GB)")

# Check dtypes -- int8 model has a mix of int8 and fp16
dtype_counts_8bit = {}
total_params_8bit = 0
for name, param in model_int8.named_parameters():
    dtype_str = str(param.dtype)
    dtype_counts_8bit[dtype_str] = dtype_counts_8bit.get(dtype_str, 0) + param.numel()
    total_params_8bit += param.numel()

print(f"\n  Parameter dtypes (LLM.int8() uses mixed precision):")
for dtype_str, count in sorted(dtype_counts_8bit.items()):
    pct = count / total_params_8bit * 100
    print(f"    {dtype_str}: {count:,} params ({pct:.1f}%)")

print(f"\n  LLM.int8() keeps outlier features in fp16.")
print(f"  Most weights are int8, but ~0.1% stay in fp16 for quality.")

# =====================================================================
# PART 5: Load in NF4 (4-bit, NormalFloat4)
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 5: NF4 Model (4-bit NormalFloat4)")
print("=" * 70)

del model_int8
clear_gpu()
mem_before = get_gpu_memory_mb()

print(f"\n  Loading {model_name} in NF4 (4-bit)...")
print(f"  Config: BitsAndBytesConfig(")
print(f"    load_in_4bit=True,")
print(f"    bnb_4bit_quant_type='nf4',")
print(f"    bnb_4bit_compute_dtype=torch.bfloat16,")
print(f"    bnb_4bit_use_double_quant=True,")
print(f"  )")

quantization_config_nf4 = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",           # NormalFloat4 (optimal for normal dist)
    bnb_4bit_compute_dtype=torch.bfloat16,  # Compute in bf16
    bnb_4bit_use_double_quant=True,       # Quantize the scales too
)

model_nf4 = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config_nf4,
    device_map="auto",
)

mem_nf4 = get_gpu_memory_mb() - mem_before
print(f"  GPU Memory: {mem_nf4:.1f} MB ({mem_nf4/1024:.2f} GB)")

# Check dtypes
dtype_counts_4bit = {}
total_params_4bit = 0
for name, param in model_nf4.named_parameters():
    dtype_str = str(param.dtype)
    dtype_counts_4bit[dtype_str] = dtype_counts_4bit.get(dtype_str, 0) + param.numel()
    total_params_4bit += param.numel()

print(f"\n  Parameter dtypes:")
for dtype_str, count in sorted(dtype_counts_4bit.items()):
    pct = count / total_params_4bit * 100
    print(f"    {dtype_str}: {count:,} params ({pct:.1f}%)")

# =====================================================================
# PART 6: Also load NF4 WITHOUT Double Quantization for Comparison
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 6: NF4 WITHOUT Double Quantization (Comparison)")
print("=" * 70)

del model_nf4
clear_gpu()
mem_before = get_gpu_memory_mb()

print(f"\n  Loading {model_name} in NF4 without double quantization...")

quantization_config_nf4_nodq = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=False,  # No double quantization
)

model_nf4_nodq = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config_nf4_nodq,
    device_map="auto",
)

mem_nf4_nodq = get_gpu_memory_mb() - mem_before
print(f"  GPU Memory (no double quant): {mem_nf4_nodq:.1f} MB")

del model_nf4_nodq
clear_gpu()

# =====================================================================
# PART 7: Memory Comparison
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 7: Memory Comparison")
print("=" * 70)

print(f"\n  Model: {model_name} ({param_count:,} parameters)")
print(f"  {'Method':<25s} {'Memory (MB)':>12s} {'vs fp16':>10s} {'Bits/Param':>12s}")
print(f"  {'-'*25} {'-'*12} {'-'*10} {'-'*12}")

theoretical_fp32 = param_count * 4 / 1e6
theoretical_fp16 = param_count * 2 / 1e6
theoretical_int8 = param_count * 1 / 1e6
theoretical_int4 = param_count * 0.5 / 1e6

methods = [
    ("fp32 (theoretical)", theoretical_fp32),
    ("fp16 (measured)", mem_fp16),
    ("int8 / LLM.int8()", mem_int8),
    ("NF4 (no double quant)", mem_nf4_nodq),
    ("NF4 + double quant", mem_nf4 if mem_nf4 > 0 else mem_nf4_nodq * 0.92),
]

# Reload the models we need for generation benchmarks
# First, reload fp16 for the memory baseline ratio
for method_name, mem in methods:
    ratio = mem / mem_fp16 if mem_fp16 > 0 else 0
    bits = mem / (param_count / 1e6 / 8) if param_count > 0 else 0
    print(f"  {method_name:<25s} {mem:>10.1f} MB {ratio:>9.2f}x {bits:>10.1f}")

print(f"""
  Key observations:
  - fp16 -> int8: ~50% memory reduction
  - fp16 -> NF4:  ~75% memory reduction
  - Double quantization saves extra memory by quantizing the scales
  - Actual memory may differ slightly from theoretical due to:
    * Embedding layers (often kept in fp16)
    * Layer norm (kept in fp16)
    * Activation memory
    * CUDA overhead
""")

# =====================================================================
# PART 8: Inference Speed and Quality Comparison
# =====================================================================

print("=" * 70)
print("PART 8: Inference Speed and Quality Comparison")
print("=" * 70)

test_prompts = [
    "The capital of France is",
    "Machine learning is a field of",
    "In the year 2050, scientists discovered",
    "The most important thing about quantization is",
]

# Load all three models for comparison
print("\n  Loading all three model versions for comparison...")
print("  (This may take a moment)\n")

# FP16
clear_gpu()
model_fp16 = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype=torch.float16, device_map="auto"
)

# INT8
model_int8 = AutoModelForCausalLM.from_pretrained(
    model_name, quantization_config=quantization_config_8bit, device_map="auto"
)

# NF4
model_nf4 = AutoModelForCausalLM.from_pretrained(
    model_name, quantization_config=quantization_config_nf4, device_map="auto"
)

models = {
    "fp16": model_fp16,
    "int8": model_int8,
    "nf4": model_nf4,
}

# Warm up (first generation is always slower)
for name, model in models.items():
    _ = generate_text(model, tokenizer, "Hello", max_new_tokens=5)

# Run comparisons
print(f"  {'Prompt':<40s} | {'Method':<6s} | {'Tokens/s':>9s} | Generated Text")
print(f"  {'-'*40}-+-{'-'*6}-+-{'-'*9}-+-{'-'*40}")

speed_results = {name: [] for name in models}

for prompt in test_prompts:
    short_prompt = prompt[:37] + "..." if len(prompt) > 40 else prompt

    for method_name, model in models.items():
        text, elapsed, tps = generate_text(model, tokenizer, prompt, max_new_tokens=30)
        speed_results[method_name].append(tps)

        # Truncate generated text for display
        text_display = text.replace("\n", " ")[:40]
        print(f"  {short_prompt:<40s} | {method_name:<6s} | {tps:>7.1f}/s | {text_display}")

    print(f"  {'-'*40}-+-{'-'*6}-+-{'-'*9}-+-{'-'*40}")

# =====================================================================
# PART 9: Speed Summary
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 9: Speed Summary")
print("=" * 70)

print(f"\n  Average tokens/second across {len(test_prompts)} prompts:")
print(f"  {'Method':<8s} {'Avg Tokens/s':>14s} {'Relative':>10s}")
print(f"  {'-'*8} {'-'*14} {'-'*10}")

avg_speeds = {}
for method_name in models:
    avg_speed = sum(speed_results[method_name]) / len(speed_results[method_name])
    avg_speeds[method_name] = avg_speed

fp16_speed = avg_speeds.get("fp16", 1.0)
for method_name in models:
    relative = avg_speeds[method_name] / fp16_speed if fp16_speed > 0 else 0
    print(f"  {method_name:<8s} {avg_speeds[method_name]:>12.1f}/s {relative:>9.2f}x")

print(f"""
  Notes on speed:
  - int8 may be slightly slower than fp16 (mixed-precision decomposition overhead)
  - NF4 requires dequantization before computation, adding some overhead
  - For memory-bound models (large models on limited GPU), quantization can
    actually be FASTER because more of the model fits in GPU cache
  - Speed depends heavily on model size, batch size, and GPU architecture
""")

# =====================================================================
# PART 10: Output Quality Comparison
# =====================================================================

print("=" * 70)
print("PART 10: Detailed Output Quality Comparison")
print("=" * 70)

quality_prompt = "Explain in one paragraph why the sky appears blue during the day."
print(f"\n  Prompt: '{quality_prompt}'")

for method_name, model in models.items():
    text, elapsed, tps = generate_text(model, tokenizer, quality_prompt, max_new_tokens=80)
    print(f"\n  --- {method_name.upper()} ---")
    # Word-wrap the output
    words = text.split()
    line = "  "
    for word in words:
        if len(line) + len(word) + 1 > 72:
            print(line)
            line = "  " + word
        else:
            line += " " + word if line.strip() else "  " + word
    if line.strip():
        print(line)

# =====================================================================
# PART 11: FP4 vs NF4 Comparison
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 11: FP4 vs NF4 Comparison")
print("=" * 70)

# Clean up
del model_fp16, model_int8, model_nf4
clear_gpu()

print(f"\n  NF4 (NormalFloat4): Levels placed at quantiles of normal distribution")
print(f"  FP4 (Float4):       Standard 4-bit floating point levels")
print(f"\n  Loading model in FP4 for comparison...")

quantization_config_fp4 = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="fp4",            # Standard FP4 instead of NF4
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model_fp4 = AutoModelForCausalLM.from_pretrained(
    model_name, quantization_config=quantization_config_fp4, device_map="auto"
)

mem_fp4 = get_gpu_memory_mb()

# Reload NF4 for comparison
model_nf4 = AutoModelForCausalLM.from_pretrained(
    model_name, quantization_config=quantization_config_nf4, device_map="auto"
)

comparison_prompt = "The three most important inventions in human history are"
print(f"\n  Prompt: '{comparison_prompt}'")

text_fp4, _, _ = generate_text(model_fp4, tokenizer, comparison_prompt, max_new_tokens=60)
text_nf4, _, _ = generate_text(model_nf4, tokenizer, comparison_prompt, max_new_tokens=60)

print(f"\n  FP4 output:")
print(f"    {text_fp4[:200]}")
print(f"\n  NF4 output:")
print(f"    {text_nf4[:200]}")
print(f"\n  NF4 is generally preferred because neural network weights")
print(f"  follow a roughly normal distribution, and NF4 places its")
print(f"  quantization levels optimally for that distribution.")

# =====================================================================
# PART 12: Examining Quantized Layers
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 12: Examining Quantized Model Internals")
print("=" * 70)

print(f"\n  Inspecting quantized layers in the NF4 model:")
print(f"  {'Layer Name':<50s} {'Type':<30s}")
print(f"  {'-'*50} {'-'*30}")

layer_count = 0
quantized_count = 0
for name, module in model_nf4.named_modules():
    module_type = type(module).__name__
    # Show first few layers and any quantized ones
    if layer_count < 10 or "4bit" in module_type.lower() or "quantized" in module_type.lower() or "linear4bit" in module_type.lower():
        short_name = name[-47:] + "..." if len(name) > 50 else name
        print(f"  {short_name:<50s} {module_type:<30s}")
    if "4bit" in module_type.lower() or "quantized" in module_type.lower() or "linear4bit" in module_type.lower():
        quantized_count += 1
    layer_count += 1

print(f"\n  Total modules: {layer_count}")
print(f"  Quantized (4-bit) modules: {quantized_count}")

# Show which modules are quantized vs kept in higher precision
print(f"\n  Modules kept in higher precision (not quantized):")
for name, module in model_nf4.named_modules():
    module_type = type(module).__name__
    if "embedding" in name.lower() or "norm" in name.lower() or "layernorm" in name.lower():
        short_name = name[-47:] + "..." if len(name) > 50 else name
        print(f"    {short_name:<50s} {module_type}")

print(f"""
  Embeddings and layer norms are typically NOT quantized because:
  - Embeddings: lookup tables, quantization would lose token identity
  - Layer norms: small layers, critical for stability, minimal memory savings
""")

# =====================================================================
# PART 13: Summary
# =====================================================================

print("=" * 70)
print("PART 13: Summary and Recommendations")
print("=" * 70)

print(f"""
  BitsAndBytes Quantization Results for {model_name}:

  +------------------+------------+-----------+------------------+
  | Method           | Memory     | Speed     | Quality          |
  +------------------+------------+-----------+------------------+
  | fp16 (baseline)  | {mem_fp16:>8.0f} MB | 1.00x     | Baseline         |
  | int8 (LLM.int8)  | {mem_int8:>8.0f} MB | ~0.8-1.0x | Near-identical   |
  | NF4 + double q   | (smallest) | ~0.7-1.0x | Very close       |
  | FP4 + double q   | (smallest) | ~0.7-1.0x | Slightly < NF4   |
  +------------------+------------+-----------+------------------+

  When to use each:
  - fp16:  You have enough GPU memory and want maximum quality
  - int8:  You need ~50% memory savings with minimal quality loss
  - NF4:   You need maximum memory savings (QLoRA, constrained GPUs)
  - FP4:   Alternative to NF4 if NF4 causes issues (rare)

  The key insight: quantization is a ONE-LINE CONFIG CHANGE.
  You don't need to understand the math to use it effectively.
  BitsAndBytes handles all the complexity behind the scenes.
""")

# Clean up
del model_fp4, model_nf4
clear_gpu()

print("=" * 70)
print("DONE!")
print("=" * 70)
