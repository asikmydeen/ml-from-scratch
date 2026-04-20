# Step 04: Flash Attention — IO-Aware Attention Computation

## Prerequisites
- Understanding of the attention mechanism (Q*K^T*V)
- Basic understanding of GPU memory hierarchy (HBM vs SRAM)
- Familiarity with memory-bound vs compute-bound operations
- Understanding of KV cache (Step 01)

## The Big Idea

Standard attention computes a full N x N attention matrix (where N is the sequence length), stores it in GPU HBM (High Bandwidth Memory — the main but slow GPU memory), reads it back for the softmax operation, stores the softmax result again, and reads it once more for the final multiplication with V. This creates a massive memory bottleneck: the GPU spends most of its time moving data between HBM and the compute cores, not actually computing.

Flash Attention rewrites the attention computation to be "IO-aware" — it processes attention in small blocks that fit entirely in SRAM (the fast on-chip memory, like CPU L1 cache). Instead of materializing the full N x N attention matrix, it computes attention block by block, keeping intermediate results in fast SRAM and only writing the final output to slow HBM. This reduces memory reads/writes from O(N^2) to O(N), achieving 2-4x speedup and enabling much longer context windows without running out of memory.

Flash Attention has become so fundamental that PyTorch includes it natively via `torch.nn.functional.scaled_dot_product_attention` (SDPA). Every modern LLM uses Flash Attention by default, and it is a key enabler of the long-context models (100K+ tokens) we see today. Understanding Flash Attention means understanding why GPU memory hierarchy matters as much as raw compute power.

## Key Concepts

### 1. GPU Memory Hierarchy

```
GPU Memory Hierarchy (NVIDIA A100/H100/L40S):

  SRAM (on-chip):     ~20 MB     ~19 TB/s bandwidth
  HBM (off-chip):     40-80 GB   ~2 TB/s bandwidth
  CPU RAM (host):     64-512 GB  ~50 GB/s bandwidth

  Speed ratio: SRAM is ~10x faster than HBM
  Size ratio: HBM is ~1000x larger than SRAM

  The bottleneck for attention:
    Standard attention writes the N*N matrix to HBM (slow)
    then reads it back from HBM (slow again)
    The actual multiply is fast, but the memory transfers are slow

  Analogy: Imagine doing math on a huge whiteboard (HBM)
    vs doing it on a small sticky note you hold (SRAM).
    The sticky note is faster to read/write, but tiny.
```

### 2. Standard Attention Memory Pattern

```
Standard Attention: Q * K^T -> Softmax -> * V

Step 1: Compute S = Q * K^T     (N x N matrix)
        Write S to HBM           <- SLOW (N^2 writes)

Step 2: Read S from HBM          <- SLOW (N^2 reads)
        Compute P = softmax(S)
        Write P to HBM           <- SLOW (N^2 writes)

Step 3: Read P from HBM          <- SLOW (N^2 reads)
        Compute O = P * V
        Write O to HBM           <- normal (N writes)

Total HBM reads/writes: ~4 * N^2 values
Total compute: ~2 * N^2 * d operations (where d = head_dim)

Memory access dominates when N is large!
The GPU is "memory-bound" — waiting for data, not computing.
```

### 3. Flash Attention: Block-by-Block Processing

```
Flash Attention processes attention in BLOCKS:

For each block of queries Q_block:
  For each block of keys K_block and values V_block:
    1. Load Q_block, K_block, V_block into SRAM (small!)
    2. Compute S_block = Q_block * K_block^T  (in SRAM)
    3. Compute softmax INCREMENTALLY (in SRAM)
    4. Update output O_block (in SRAM)
  Write final O_block to HBM

Key insight: We NEVER materialize the full N*N matrix!
Each block is small enough to fit in SRAM (fast memory).

Total HBM reads/writes: ~N * d values (linear, not quadratic!)
Total compute: same ~2 * N^2 * d operations
But now compute DOMINATES over memory access = faster!
```

### 4. The Online Softmax Trick

```
Normal softmax needs ALL values to compute:
  softmax(x_i) = exp(x_i) / sum(exp(x_j) for all j)

Problem: In block-by-block processing, we don't have all values!

Solution: Online softmax (Milakov & Gimelshein, 2018)
  Keep running max and running sum, update as new blocks arrive.

  For block 1: m1 = max(block1), l1 = sum(exp(block1 - m1))
  For block 2: m2 = max(m1, max(block2))
               Rescale: l1' = l1 * exp(m1 - m2)
               l2 = l1' + sum(exp(block2 - m2))

  This gives EXACT softmax, not an approximation!
  No numerical precision loss.
```

### 5. Memory Savings

```
Standard Attention memory:
  Attention matrix: O(N^2) -- HUGE for long sequences
  N = 1024:   4 MB per head (fp32)
  N = 4096:  64 MB per head
  N = 16384:  1 GB per head
  N = 65536: 16 GB per head -- exceeds most GPUs!

Flash Attention memory:
  Only block-sized intermediates in SRAM: O(block_size^2)
  Typical block_size = 128
  Memory per head: 128 * 128 * 4 bytes = 64 KB
  Independent of sequence length!

  This enables:
  - N = 65536 tokens: standard attention would need 16 GB
    Flash Attention uses the same 64 KB (per head, per block)
  - Long-context models (100K+ tokens) are only possible
    because of Flash Attention
```

### 6. Flash Attention Evolution

```
Flash Attention 1 (2022):
  - Block-wise attention with online softmax
  - 2-4x speedup, O(N) memory
  - Key paper: Dao et al., "FlashAttention"

Flash Attention 2 (2023):
  - Better work partitioning across GPU threads
  - Reduced non-matmul FLOPs
  - 2x faster than Flash Attention 1
  - Key change: parallelize over sequence length dimension

Flash Attention 3 (2024):
  - Optimized for Hopper GPUs (H100)
  - Uses asynchronous data movement
  - FP8 quantization support
  - Further 1.5-2x speedup on H100

PyTorch SDPA:
  - torch.nn.functional.scaled_dot_product_attention()
  - Automatically uses the best backend:
    Flash Attention, memory-efficient attention, or math
  - No code changes needed -- just use SDPA
```

### 7. Using Flash Attention in Practice

```python
import torch
import torch.nn.functional as F

# PyTorch SDPA (automatically uses Flash Attention on GPU)
output = F.scaled_dot_product_attention(
    query,      # [batch, heads, seq_len, head_dim]
    key,        # [batch, heads, seq_len, head_dim]
    value,      # [batch, heads, seq_len, head_dim]
    attn_mask=None,
    dropout_p=0.0,
    is_causal=True,  # For autoregressive models
)

# HuggingFace models use Flash Attention automatically:
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b",
    attn_implementation="flash_attention_2",  # Explicit
    torch_dtype=torch.float16,
)
```

## Code Walkthrough

**Files:**
- `flash_attention_demo.py` — Compares standard attention vs PyTorch's SDPA (which uses Flash Attention under the hood). Measures memory usage and speed at different sequence lengths. Shows the O(N^2) vs O(N) memory scaling. Benchmarks throughput to demonstrate the speedup.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module14_inference_optimization/step04_flash_attention/
python flash_attention_demo.py
```

Expected runtime: 3-5 minutes (benchmarks at different sequence lengths).

## Exercises

1. **Sequence Length Scaling**: Benchmark at sequence lengths 256, 512, 1024, 2048, 4096, 8192. Plot time and memory for both methods. At what sequence length does Flash Attention become clearly superior?

2. **Head Dimension**: Try different head dimensions (32, 64, 128, 256). How does head dimension affect the relative speedup of Flash Attention?

3. **Causal vs Non-Causal**: Compare with and without the causal mask (is_causal parameter). How does the causal mask affect performance?

4. **Batch Size**: How does batch size affect the relative speedup? Try batch sizes 1, 4, 16, 64.

5. **Memory Limit**: Find the maximum sequence length you can process with standard attention vs Flash Attention on your GPU. How much longer context does Flash Attention enable?

## Key Takeaway

Flash Attention transforms attention from a memory-bound operation to a compute-bound one by processing attention in blocks that fit in fast SRAM, avoiding the need to materialize the full N x N attention matrix in slow HBM. This achieves 2-4x speedup and reduces memory from O(N^2) to O(N), enabling long-context models with 100K+ tokens. It is now built into PyTorch via SDPA and is used by default in every modern LLM — one of the most impactful optimizations in the history of deep learning.
