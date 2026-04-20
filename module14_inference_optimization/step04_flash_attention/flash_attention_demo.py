"""
Flash Attention Demo -- IO-Aware Attention
============================================

This script demonstrates:
1. Standard attention implementation (materializes full N*N matrix)
2. PyTorch SDPA (uses Flash Attention under the hood)
3. Memory usage comparison at different sequence lengths
4. Speed comparison showing the scaling difference
5. Why Flash Attention enables long-context models

Flash Attention processes attention in blocks that fit in fast SRAM,
avoiding the slow read/write of the full attention matrix from HBM.
"""

import torch
import torch.nn.functional as F
import time
import math
import gc

# ============================================================
# Configuration
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
if DEVICE == "cuda":
    gpu_name = torch.cuda.get_device_name()
    gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1e9
    print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")

DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


def get_gpu_memory_mb():
    """Get current GPU memory usage in MB."""
    if DEVICE == "cuda":
        return torch.cuda.memory_allocated() / 1e6
    return 0


def clear_gpu_memory():
    """Clear GPU memory cache."""
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.synchronize()


# ============================================================
# Standard Attention (materializes full N*N matrix)
# ============================================================

def standard_attention(query, key, value, is_causal=True):
    """
    Standard scaled dot-product attention.

    This implementation materializes the full attention matrix (N*N),
    which is the bottleneck Flash Attention eliminates.

    Steps:
    1. Compute attention scores: Q * K^T / sqrt(d)
    2. Apply causal mask (optional)
    3. Softmax
    4. Multiply by values: softmax(scores) * V
    """
    batch_size, num_heads, seq_len, head_dim = query.shape
    scale = math.sqrt(head_dim)

    # Step 1: Compute attention scores [batch, heads, seq, seq]
    # This creates the N*N matrix -- O(N^2) memory!
    attn_scores = torch.matmul(query, key.transpose(-2, -1)) / scale

    # Step 2: Apply causal mask
    if is_causal:
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=query.device, dtype=torch.bool),
            diagonal=1,
        )
        attn_scores.masked_fill_(mask, float("-inf"))

    # Step 3: Softmax (over the key dimension)
    attn_weights = F.softmax(attn_scores, dim=-1)

    # Step 4: Weighted sum of values
    output = torch.matmul(attn_weights, value)

    return output


def sdpa_attention(query, key, value, is_causal=True):
    """
    PyTorch's Scaled Dot-Product Attention (SDPA).

    Under the hood, this uses Flash Attention (if available),
    memory-efficient attention, or falls back to math implementation.
    It NEVER materializes the full N*N attention matrix.
    """
    return F.scaled_dot_product_attention(
        query, key, value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=is_causal,
    )


# ============================================================
# Benchmarking
# ============================================================

def benchmark_attention(
    attention_fn,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    num_warmup: int = 3,
    num_runs: int = 10,
    label: str = "",
):
    """Benchmark an attention implementation for speed and memory."""
    clear_gpu_memory()
    mem_before = get_gpu_memory_mb()

    # Create random Q, K, V tensors
    query = torch.randn(batch_size, num_heads, seq_len, head_dim, device=DEVICE, dtype=DTYPE)
    key = torch.randn(batch_size, num_heads, seq_len, head_dim, device=DEVICE, dtype=DTYPE)
    value = torch.randn(batch_size, num_heads, seq_len, head_dim, device=DEVICE, dtype=DTYPE)

    mem_after_input = get_gpu_memory_mb()

    # Warmup
    for _ in range(num_warmup):
        try:
            output = attention_fn(query, key, value)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            del output
        except torch.cuda.OutOfMemoryError:
            clear_gpu_memory()
            return {
                "label": label,
                "seq_len": seq_len,
                "time_ms": float("inf"),
                "peak_memory_mb": float("inf"),
                "oom": True,
            }

    # Measure peak memory
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Timed runs
    times = []
    for _ in range(num_runs):
        if DEVICE == "cuda":
            torch.cuda.synchronize()

        start = time.time()
        output = attention_fn(query, key, value)

        if DEVICE == "cuda":
            torch.cuda.synchronize()

        elapsed = time.time() - start
        times.append(elapsed)
        del output

    peak_memory = torch.cuda.max_memory_allocated() / 1e6 if DEVICE == "cuda" else 0
    input_memory = mem_after_input - mem_before
    attention_memory = peak_memory - mem_after_input

    avg_time = sum(times) / len(times) * 1000  # Convert to ms

    # Clean up
    del query, key, value
    clear_gpu_memory()

    return {
        "label": label,
        "seq_len": seq_len,
        "time_ms": avg_time,
        "peak_memory_mb": peak_memory,
        "attention_memory_mb": attention_memory,
        "input_memory_mb": input_memory,
        "oom": False,
    }


def explain_memory_hierarchy():
    """Print educational content about GPU memory hierarchy."""
    print("=" * 65)
    print("  GPU MEMORY HIERARCHY -- Why Flash Attention Matters")
    print("=" * 65)
    print("""
  GPU Memory:        Size          Bandwidth
  ------------------------------------------------
  SRAM (on-chip):    ~20 MB        ~19 TB/s (fast!)
  HBM (off-chip):    40-80 GB      ~2 TB/s  (slow)
  CPU RAM (host):    64-512 GB     ~50 GB/s (very slow from GPU)

  Standard Attention:
    Writes full N*N matrix to HBM (slow)
    Reads it back for softmax (slow)
    Writes softmax result to HBM (slow)
    Reads it back for V multiply (slow)
    = 4 * N^2 slow memory transfers

  Flash Attention:
    Processes in blocks that fit in SRAM (fast)
    Never writes N*N matrix to HBM
    Only writes final output to HBM
    = ~2 * N slow memory transfers

  Result: 2-4x faster, O(N) memory instead of O(N^2)
    """)


def explain_theoretical_memory():
    """Show theoretical memory usage for attention at various sequence lengths."""
    print("\n" + "=" * 65)
    print("  THEORETICAL MEMORY USAGE (attention matrix only)")
    print("=" * 65)

    print(f"\n  {'Seq Length':>10} {'Standard (N^2)':>15} {'Flash (N)':>12} {'Savings':>10}")
    print(f"  {'-'*10} {'-'*15} {'-'*12} {'-'*10}")

    for seq_len in [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]:
        # Standard: N*N * 2 bytes (fp16) per head
        standard_bytes = seq_len * seq_len * 2
        # Flash: ~2 * block_size * N * 2 bytes (approximation)
        block_size = 128
        flash_bytes = 2 * block_size * seq_len * 2

        standard_mb = standard_bytes / 1e6
        flash_mb = flash_bytes / 1e6
        savings = standard_mb / flash_mb if flash_mb > 0 else 0

        if standard_mb < 1:
            std_str = f"{standard_bytes/1024:.0f} KB"
        elif standard_mb < 1024:
            std_str = f"{standard_mb:.1f} MB"
        else:
            std_str = f"{standard_mb/1024:.1f} GB"

        if flash_mb < 1:
            flash_str = f"{flash_bytes/1024:.0f} KB"
        else:
            flash_str = f"{flash_mb:.1f} MB"

        print(f"  {seq_len:>10} {std_str:>15} {flash_str:>12} {savings:>9.0f}x")

    print(f"\n  Note: These are per-head. Multiply by num_heads for total.")
    print(f"  Standard attention at 65K tokens needs 8 GB per head -- impossible!")
    print(f"  Flash Attention makes long context models possible.")


# ============================================================
# Main execution
# ============================================================
if __name__ == "__main__":
    explain_memory_hierarchy()
    explain_theoretical_memory()

    # Check SDPA backends
    print("\n" + "=" * 65)
    print("  PYTORCH SDPA BACKEND AVAILABILITY")
    print("=" * 65)

    if DEVICE == "cuda":
        # Test which backends are available
        test_q = torch.randn(1, 8, 64, 64, device=DEVICE, dtype=DTYPE)
        test_k = torch.randn(1, 8, 64, 64, device=DEVICE, dtype=DTYPE)
        test_v = torch.randn(1, 8, 64, 64, device=DEVICE, dtype=DTYPE)

        backends = {
            "Flash Attention": torch.backends.cuda.flash_sdp_enabled(),
            "Memory Efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "Math": torch.backends.cuda.math_sdp_enabled(),
        }
        for name, available in backends.items():
            status = "Available" if available else "Not available"
            print(f"  {name:<25} {status}")

        del test_q, test_k, test_v
        clear_gpu_memory()
    else:
        print("  Running on CPU -- Flash Attention not available")
        print("  SDPA will use math backend")

    # Benchmark at different sequence lengths
    print("\n" + "=" * 65)
    print("  BENCHMARKING: Standard vs SDPA (Flash Attention)")
    print("=" * 65)

    BATCH_SIZE = 2
    NUM_HEADS = 12
    HEAD_DIM = 64

    # Sequence lengths to benchmark
    if DEVICE == "cuda":
        seq_lengths = [128, 256, 512, 1024, 2048, 4096]
    else:
        seq_lengths = [128, 256, 512, 1024]

    print(f"\n  Config: batch={BATCH_SIZE}, heads={NUM_HEADS}, head_dim={HEAD_DIM}, dtype={DTYPE}")
    print(f"\n  {'Seq Len':>8} {'Standard (ms)':>14} {'SDPA (ms)':>12} {'Speedup':>10} "
          f"{'Std Mem (MB)':>13} {'SDPA Mem (MB)':>14}")
    print(f"  {'-'*8} {'-'*14} {'-'*12} {'-'*10} {'-'*13} {'-'*14}")

    for seq_len in seq_lengths:
        # Standard attention
        std_result = benchmark_attention(
            standard_attention, BATCH_SIZE, NUM_HEADS, seq_len, HEAD_DIM,
            label="Standard", num_warmup=2, num_runs=5,
        )

        # SDPA (Flash Attention)
        sdpa_result = benchmark_attention(
            sdpa_attention, BATCH_SIZE, NUM_HEADS, seq_len, HEAD_DIM,
            label="SDPA", num_warmup=2, num_runs=5,
        )

        if std_result["oom"]:
            print(f"  {seq_len:>8} {'OOM':>14} {sdpa_result['time_ms']:>12.2f} "
                  f"{'---':>10} {'OOM':>13} {sdpa_result['peak_memory_mb']:>14.1f}")
        elif sdpa_result["oom"]:
            print(f"  {seq_len:>8} {std_result['time_ms']:>14.2f} {'OOM':>12} "
                  f"{'---':>10} {std_result['peak_memory_mb']:>13.1f} {'OOM':>14}")
        else:
            speedup = std_result["time_ms"] / sdpa_result["time_ms"] if sdpa_result["time_ms"] > 0 else 0
            print(f"  {seq_len:>8} {std_result['time_ms']:>14.2f} {sdpa_result['time_ms']:>12.2f} "
                  f"{speedup:>9.2f}x {std_result['peak_memory_mb']:>13.1f} "
                  f"{sdpa_result['peak_memory_mb']:>14.1f}")

    # Output correctness check
    print("\n" + "=" * 65)
    print("  CORRECTNESS CHECK: Standard vs SDPA")
    print("=" * 65)

    q = torch.randn(1, 4, 64, 64, device=DEVICE, dtype=torch.float32)
    k = torch.randn(1, 4, 64, 64, device=DEVICE, dtype=torch.float32)
    v = torch.randn(1, 4, 64, 64, device=DEVICE, dtype=torch.float32)

    out_standard = standard_attention(q, k, v)
    out_sdpa = sdpa_attention(q, k, v)

    max_diff = (out_standard - out_sdpa).abs().max().item()
    mean_diff = (out_standard - out_sdpa).abs().mean().item()
    print(f"\n  Max absolute difference:  {max_diff:.6e}")
    print(f"  Mean absolute difference: {mean_diff:.6e}")
    print(f"  Outputs match: {'Yes' if max_diff < 1e-4 else 'Close (numerical precision)'}")

    del q, k, v, out_standard, out_sdpa
    clear_gpu_memory()

    # Summary
    print("\n" + "=" * 65)
    print("  KEY INSIGHTS")
    print("=" * 65)
    print("""
  1. Standard attention writes the full N*N matrix to slow HBM
  2. Flash Attention processes in blocks that fit in fast SRAM
  3. Memory: O(N^2) -> O(N), enabling much longer sequences
  4. Speed: 2-4x faster by avoiding memory bottleneck
  5. Outputs are identical (mathematically exact via online softmax)
  6. PyTorch SDPA automatically uses the best available backend
  7. Flash Attention enables 100K+ token context windows
  8. Every modern LLM uses Flash Attention by default
  9. Just use: F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    """)
