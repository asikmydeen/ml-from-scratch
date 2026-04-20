"""
KV Cache Demo -- The #1 Inference Optimization
================================================

This script demonstrates:
1. Generation WITH and WITHOUT KV cache
2. Measuring the speedup from KV caching
3. Visualizing what gets cached and reused
4. Calculating memory usage at different sequence lengths
5. The O(n^2) vs O(n) scaling difference

The KV cache stores previously computed Key and Value vectors
so they don't need to be recomputed at every generation step.
"""

import torch
import time
import math
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================
# Configuration
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
if DEVICE == "cuda":
    gpu_name = torch.cuda.get_device_name()
    gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1e9
    print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")


def load_model(model_name: str = "gpt2"):
    """Load model and tokenizer."""
    print(f"\nLoading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map=DEVICE,
    )
    model.requires_grad_(False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


# ============================================================
# Part 1: Generation WITHOUT KV Cache (naive approach)
# ============================================================

def generate_without_cache(model, tokenizer, prompt: str, max_new_tokens: int = 50):
    """
    Generate tokens WITHOUT KV cache.

    At each step, we pass the ENTIRE sequence through the model,
    recomputing K and V for all previous tokens. This is wasteful
    but helps demonstrate the speedup from caching.
    """
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)
    generated_ids = input_ids.clone()

    start_time = time.time()
    step_times = []

    for step in range(max_new_tokens):
        step_start = time.time()

        # Pass the FULL sequence every time (no cache)
        with torch.no_grad():
            outputs = model(generated_ids, use_cache=False)

        # Get next token
        next_token_logits = outputs.logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        generated_ids = torch.cat([generated_ids, next_token], dim=-1)

        step_time = time.time() - step_start
        step_times.append(step_time)

        # Stop at EOS
        if next_token.item() == tokenizer.eos_token_id:
            break

    total_time = time.time() - start_time
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

    return {
        "text": generated_text,
        "total_time": total_time,
        "step_times": step_times,
        "tokens_generated": len(step_times),
        "tokens_per_second": len(step_times) / total_time if total_time > 0 else 0,
    }


# ============================================================
# Part 2: Generation WITH KV Cache (optimized)
# ============================================================

def generate_with_cache(model, tokenizer, prompt: str, max_new_tokens: int = 50):
    """
    Generate tokens WITH KV cache.

    At each step after the first, we only pass the NEW token and
    reuse the cached K and V from previous steps. Much faster!
    """
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)
    generated_ids = input_ids.clone()
    past_key_values = None

    start_time = time.time()
    step_times = []
    cache_sizes = []

    for step in range(max_new_tokens):
        step_start = time.time()

        if past_key_values is None:
            # First step: process entire prompt (prefill)
            with torch.no_grad():
                outputs = model(generated_ids, use_cache=True)
        else:
            # Subsequent steps: only process the new token
            with torch.no_grad():
                outputs = model(
                    generated_ids[:, -1:],  # Only the last token!
                    past_key_values=past_key_values,
                    use_cache=True,
                )

        # Update cache
        past_key_values = outputs.past_key_values

        # Track cache size
        if past_key_values:
            # Each layer has (key, value), each is [batch, heads, seq_len, head_dim]
            layer_0_k = past_key_values[0][0]
            cached_seq_len = layer_0_k.shape[2]
            num_layers = len(past_key_values)
            cache_bytes = sum(
                kv[0].nelement() * kv[0].element_size() +
                kv[1].nelement() * kv[1].element_size()
                for kv in past_key_values
            )
            cache_sizes.append({
                "seq_len": cached_seq_len,
                "num_layers": num_layers,
                "bytes": cache_bytes,
                "mb": cache_bytes / 1e6,
            })

        # Get next token
        next_token_logits = outputs.logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        generated_ids = torch.cat([generated_ids, next_token], dim=-1)

        step_time = time.time() - step_start
        step_times.append(step_time)

        # Stop at EOS
        if next_token.item() == tokenizer.eos_token_id:
            break

    total_time = time.time() - start_time
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

    return {
        "text": generated_text,
        "total_time": total_time,
        "step_times": step_times,
        "tokens_generated": len(step_times),
        "tokens_per_second": len(step_times) / total_time if total_time > 0 else 0,
        "cache_sizes": cache_sizes,
    }


# ============================================================
# Part 3: KV Cache Memory Calculator
# ============================================================

def calculate_kv_cache_memory(
    num_layers: int,
    model_dim: int,
    num_kv_heads: int,
    head_dim: int,
    seq_length: int,
    dtype_bytes: int = 2,  # fp16
    batch_size: int = 1,
):
    """
    Calculate KV cache memory usage.

    KV Cache Memory = 2 * num_layers * num_kv_heads * head_dim * seq_length * dtype_bytes * batch_size
    Factor of 2: one for K, one for V
    """
    # Total elements
    elements_per_token = 2 * num_layers * num_kv_heads * head_dim  # K + V
    total_elements = elements_per_token * seq_length * batch_size
    total_bytes = total_elements * dtype_bytes

    return {
        "elements_per_token": elements_per_token,
        "total_elements": total_elements,
        "total_bytes": total_bytes,
        "total_mb": total_bytes / 1e6,
        "total_gb": total_bytes / 1e9,
    }


def print_cache_memory_table():
    """Print KV cache memory requirements for popular models."""
    print("\n" + "=" * 70)
    print("  KV CACHE MEMORY REQUIREMENTS (fp16, batch_size=1)")
    print("=" * 70)

    models = [
        ("GPT-2 (124M)", 12, 768, 12, 64, 1024),
        ("GPT-2 Medium (355M)", 24, 1024, 16, 64, 1024),
        ("LLaMA-2 7B", 32, 4096, 32, 128, 4096),
        ("LLaMA-2 13B", 40, 5120, 40, 128, 4096),
        ("LLaMA-2 70B (GQA)", 80, 8192, 8, 128, 4096),  # GQA: 8 KV heads
        ("LLaMA-2 70B (MHA)", 80, 8192, 64, 128, 4096),  # If it used full MHA
        ("Mistral 7B (GQA)", 32, 4096, 8, 128, 32768),  # 32K context, 8 KV heads
    ]

    print(f"  {'Model':<25} {'Layers':>7} {'KV Heads':>9} {'Seq Len':>8} {'Cache':>10}")
    print(f"  {'-'*25} {'-'*7} {'-'*9} {'-'*8} {'-'*10}")

    for name, layers, dim, kv_heads, head_dim, seq_len in models:
        cache = calculate_kv_cache_memory(layers, dim, kv_heads, head_dim, seq_len)
        if cache["total_gb"] >= 1.0:
            size_str = f"{cache['total_gb']:.2f} GB"
        else:
            size_str = f"{cache['total_mb']:.0f} MB"
        print(f"  {name:<25} {layers:>7} {kv_heads:>9} {seq_len:>8} {size_str:>10}")

    print(f"\n  Note: LLaMA-2 70B with GQA uses 8 KV heads instead of 64,")
    print(f"  reducing cache from ~10 GB to ~1.3 GB -- a massive saving!")


def print_cache_scaling():
    """Show how cache memory scales with sequence length."""
    print("\n" + "=" * 70)
    print("  KV CACHE SCALING WITH SEQUENCE LENGTH (LLaMA-2 7B, fp16)")
    print("=" * 70)

    seq_lengths = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]

    print(f"\n  {'Seq Length':>10} {'Cache Size':>12} {'Per-Request':>14}")
    print(f"  {'-'*10} {'-'*12} {'-'*14}")

    for seq_len in seq_lengths:
        cache = calculate_kv_cache_memory(32, 4096, 32, 128, seq_len)
        print(f"  {seq_len:>10} {cache['total_mb']:>10.1f} MB {cache['total_mb']:>10.1f} MB")

    print(f"\n  Cache grows LINEARLY with sequence length.")
    print(f"  For batch_size=8 at seq_len=4096: {calculate_kv_cache_memory(32, 4096, 32, 128, 4096, batch_size=8)['total_gb']:.1f} GB")
    print(f"  This is why long-context models need careful memory management!")


# ============================================================
# Part 4: Visualizing Cache Reuse
# ============================================================

def visualize_cache_reuse():
    """Show step-by-step what the KV cache stores and reuses."""
    print("\n" + "=" * 70)
    print("  VISUALIZING KV CACHE REUSE")
    print("=" * 70)

    tokens = ["The", "cat", "sat", "on", "the", "mat"]
    print(f"\n  Generating: {' '.join(tokens)}")

    print(f"\n  WITHOUT Cache (full recomputation):")
    print(f"  {'Step':<6} {'Input':<35} {'Compute K,V for':<25} {'Wasted':>8}")
    print(f"  {'-'*6} {'-'*35} {'-'*25} {'-'*8}")

    total_wasted = 0
    for i in range(1, len(tokens)):
        input_seq = ' '.join(tokens[:i])
        computed = ' '.join(tokens[:i])
        wasted = i - 1  # All but the last are re-computed
        total_wasted += wasted
        print(f"  {i:<6} [{input_seq:<33}] {computed:<25} {wasted:>8}")
    print(f"  {'':>67} {total_wasted:>8} total")

    print(f"\n  WITH Cache (incremental):")
    print(f"  {'Step':<6} {'New Input':<15} {'Compute K,V for':<15} {'Cache Contains':<30}")
    print(f"  {'-'*6} {'-'*15} {'-'*15} {'-'*30}")

    cache = []
    for i in range(1, len(tokens)):
        new_token = tokens[i-1]
        cache.append(new_token)
        cache_str = ', '.join(cache)
        print(f"  {i:<6} {new_token:<15} {new_token:<15} [{cache_str}]")

    speedup = total_wasted / len(tokens) if len(tokens) > 0 else 1
    print(f"\n  Wasted computations: {total_wasted} (without cache) vs 0 (with cache)")
    print(f"  For longer sequences, the savings grow quadratically!")


# ============================================================
# Main execution
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  KV CACHE -- The #1 Inference Optimization")
    print("=" * 70)

    # Part 1: Visualize the concept
    visualize_cache_reuse()

    # Part 2: Memory calculations
    print_cache_memory_table()
    print_cache_scaling()

    # Part 3: Real timing comparison
    print("\n" + "=" * 70)
    print("  REAL TIMING: With vs Without KV Cache")
    print("=" * 70)

    model, tokenizer = load_model("gpt2")

    prompt = "The future of artificial intelligence is"
    max_tokens = 30

    print(f"\n  Prompt: '{prompt}'")
    print(f"  Generating {max_tokens} tokens...\n")

    # Generate WITHOUT cache
    print("  --- Without KV Cache ---")
    result_no_cache = generate_without_cache(model, tokenizer, prompt, max_tokens)
    print(f"  Time: {result_no_cache['total_time']:.3f}s")
    print(f"  Tokens/s: {result_no_cache['tokens_per_second']:.1f}")
    print(f"  Generated: {result_no_cache['text'][:80]}...")

    # Generate WITH cache
    print("\n  --- With KV Cache ---")
    result_with_cache = generate_with_cache(model, tokenizer, prompt, max_tokens)
    print(f"  Time: {result_with_cache['total_time']:.3f}s")
    print(f"  Tokens/s: {result_with_cache['tokens_per_second']:.1f}")
    print(f"  Generated: {result_with_cache['text'][:80]}...")

    # Speedup
    if result_no_cache['total_time'] > 0:
        speedup = result_no_cache['total_time'] / result_with_cache['total_time']
        print(f"\n  SPEEDUP: {speedup:.2f}x faster with KV cache!")

    # Show per-step times
    print(f"\n  Per-step time comparison (first 10 steps):")
    print(f"  {'Step':>6} {'No Cache (ms)':>14} {'With Cache (ms)':>16} {'Speedup':>10}")
    print(f"  {'-'*6} {'-'*14} {'-'*16} {'-'*10}")
    for i in range(min(10, len(result_no_cache['step_times']))):
        t_no = result_no_cache['step_times'][i] * 1000
        t_yes = result_with_cache['step_times'][i] * 1000
        step_speedup = t_no / t_yes if t_yes > 0 else 0
        print(f"  {i+1:>6} {t_no:>14.2f} {t_yes:>16.2f} {step_speedup:>9.2f}x")

    # Show cache growth
    if result_with_cache.get('cache_sizes'):
        print(f"\n  Cache memory growth:")
        print(f"  {'Step':>6} {'Cached Tokens':>14} {'Cache Size (MB)':>16}")
        print(f"  {'-'*6} {'-'*14} {'-'*16}")
        for i, cs in enumerate(result_with_cache['cache_sizes'][:10]):
            print(f"  {i+1:>6} {cs['seq_len']:>14} {cs['mb']:>16.2f}")

    # Part 4: Scaling comparison
    print("\n" + "=" * 70)
    print("  SCALING: Generation Time vs Sequence Length")
    print("=" * 70)

    generation_lengths = [10, 20, 40]
    print(f"\n  {'Tokens':>8} {'No Cache (s)':>14} {'With Cache (s)':>16} {'Speedup':>10}")
    print(f"  {'-'*8} {'-'*14} {'-'*16} {'-'*10}")

    for n_tokens in generation_lengths:
        t_no = generate_without_cache(model, tokenizer, prompt, n_tokens)
        t_yes = generate_with_cache(model, tokenizer, prompt, n_tokens)
        sp = t_no['total_time'] / t_yes['total_time'] if t_yes['total_time'] > 0 else 0
        print(f"  {n_tokens:>8} {t_no['total_time']:>14.3f} {t_yes['total_time']:>16.3f} {sp:>9.2f}x")

    print(f"\n  Notice: speedup INCREASES with longer generation!")
    print(f"  Without cache: O(n^2) total computation")
    print(f"  With cache:    O(n) total computation")

    # Summary
    print("\n" + "=" * 70)
    print("  KEY INSIGHTS")
    print("=" * 70)
    print("""
  1. KV CACHE stores previously computed Key and Value vectors
  2. Without cache: O(n^2) total computation (recompute everything)
  3. With cache: O(n) total computation (only compute new token)
  4. Speedup grows with sequence length (bigger savings for long text)
  5. Tradeoff: cache uses memory (linear in sequence length)
  6. For LLaMA-2 7B at 4096 tokens: ~1 GB per request
  7. GQA reduces cache size dramatically (8 KV heads vs 64)
  8. This is the FOUNDATION of all inference optimization
     -- everything else (speculative decoding, continuous batching,
     PagedAttention) builds on top of KV caching
    """)
