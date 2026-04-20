# Step 01: KV Cache — The #1 Inference Optimization

## Prerequisites
- Understanding of the Transformer attention mechanism (Q, K, V matrices)
- Basic understanding of autoregressive generation (token by token)
- Familiarity with PyTorch tensor operations
- Understanding of GPU memory concepts

## The Big Idea

When a language model generates text, it produces one token at a time. To generate token N, it needs to compute attention over all previous tokens (1 through N-1). Without optimization, this means re-computing the Key and Value projections for ALL previous tokens at every single step — even though those tokens haven't changed. This is enormously wasteful: generating a 1000-token response requires re-computing the same K and V matrices roughly 500,000 times in total (quadratic cost).

The KV cache solves this by storing the computed Key and Value vectors from previous steps and reusing them. When generating token N, only the K and V for the new token need to be computed — the previous ones are simply retrieved from the cache. This transforms generation from O(n^2) total computation to O(n) per step (linear overall for the attention component), providing dramatic speedups especially for long sequences.

The tradeoff is memory: the KV cache grows with sequence length. For a model like LLaMA-2 70B, the KV cache for a 4096-token sequence consumes about 2.5 GB of GPU memory per request. This is why KV cache management (PagedAttention in vLLM, for example) is so critical for serving models at scale. Understanding the KV cache is foundational to understanding ALL other inference optimizations — it is the single most important concept in LLM serving.

## Key Concepts

### 1. Why Autoregressive Generation Is Slow

```
Generating "The cat sat on the mat":

Step 1: Input: [The]           -> Predict: "cat"
Step 2: Input: [The, cat]      -> Predict: "sat"
Step 3: Input: [The, cat, sat] -> Predict: "on"
...

At step N, attention must look at ALL previous N-1 tokens.
This means computing:
  Q_N * K_1, Q_N * K_2, ..., Q_N * K_{N-1}

Total computation across all steps:
  Step 1: 0 attention ops
  Step 2: 1 attention op
  Step 3: 2 attention ops
  ...
  Step N: N-1 attention ops

  Total = 0 + 1 + 2 + ... + (N-1) = N*(N-1)/2 = O(N^2)
```

### 2. Without KV Cache: Full Recomputation

```
Step 1: Compute Q1, K1, V1 from "The"
Step 2: Compute Q1, K1, V1 from "The"     <- WASTED (already did this)
        Compute Q2, K2, V2 from "cat"
Step 3: Compute Q1, K1, V1 from "The"     <- WASTED
        Compute Q2, K2, V2 from "cat"     <- WASTED
        Compute Q3, K3, V3 from "sat"
...

At step N, we compute N sets of Q, K, V projections
but only the Nth one is new!

Total projections computed: N + (N-1) + (N-2) + ... + 1 = O(N^2)
Total projections NEEDED:  N (each token's projection once)
Waste factor: O(N) redundant computations
```

### 3. With KV Cache: Incremental Computation

```
Step 1: Compute K1, V1 from "The"     -> CACHE: [K1, V1]
Step 2: Compute K2, V2 from "cat"     -> CACHE: [K1, K2], [V1, V2]
Step 3: Compute K3, V3 from "sat"     -> CACHE: [K1, K2, K3], [V1, V2, V3]
...

At each step:
  1. Compute Q_new, K_new, V_new for the NEW token only (1 projection)
  2. Append K_new, V_new to cache
  3. Compute attention: Q_new * [cached K1...K_N] -> attention weights
  4. Weighted sum of [cached V1...V_N] -> output

Total projections: N (one per token, once each)
Speedup: from O(N^2) to O(N) projections
```

### 4. Cache Memory Calculation

```
KV Cache Memory per token per layer:
  K: [num_heads * head_dim] = model_dim values
  V: [num_heads * head_dim] = model_dim values
  Total per layer: 2 * model_dim * bytes_per_value

Total KV Cache Memory:
  = 2 * num_layers * model_dim * seq_length * bytes_per_value

Example: LLaMA-2 7B (fp16)
  num_layers = 32
  model_dim = 4096
  seq_length = 2048
  bytes = 2 (fp16)

  Cache = 2 * 32 * 4096 * 2048 * 2 bytes
        = 1,073,741,824 bytes
        = 1.0 GB

Example: LLaMA-2 70B (fp16)
  num_layers = 80
  model_dim = 8192
  seq_length = 4096

  Cache = 2 * 80 * 8192 * 4096 * 2 bytes
        = 10.7 GB (!)

This is why serving 70B models requires careful memory management!
```

### 5. Prefill vs Decode Phases

```
Generation has two phases:

PREFILL (processing the prompt):
  Input: [The, user, asked, about, cats]
  - Process ALL prompt tokens in parallel (like training)
  - Compute K, V for each token
  - Store in cache
  - Very fast (parallel computation)
  - Compute-bound (lots of matrix multiplies)

DECODE (generating tokens one by one):
  Step 1: Generate "Cats" using cached K,V
  Step 2: Generate "are" using cached K,V + K,V for "Cats"
  Step 3: Generate "wonderful" using all cached K,V
  - One token at a time (sequential)
  - Much slower than prefill
  - Memory-bound (reading cache is the bottleneck)

Prefill is compute-bound. Decode is memory-bound.
This difference drives many optimization strategies.
```

### 6. Multi-Query and Grouped-Query Attention

```
Standard Multi-Head Attention:
  Each head has its own K, V     -> cache size = num_heads * head_dim
  32 heads, 128 dim each         -> 32 * 128 = 4096 per layer per token

Multi-Query Attention (MQA):
  All heads SHARE one K, V       -> cache size = 1 * head_dim
  32 heads share 1 K,V of 128    -> 1 * 128 = 128 per layer per token
  Cache reduction: 32x smaller!
  Tradeoff: slight quality loss

Grouped-Query Attention (GQA):
  Groups of heads share K, V     -> cache size = num_groups * head_dim
  32 heads, 8 groups of 4        -> 8 * 128 = 1024 per layer per token
  Cache reduction: 4x smaller
  Tradeoff: minimal quality loss (best of both worlds)

LLaMA-2 70B uses GQA (8 KV heads for 64 query heads)
This reduces its KV cache from 10.7 GB to ~1.3 GB at 4096 tokens!
```

### 7. KV Cache in the HuggingFace API

```python
# HuggingFace handles KV cache automatically in generate()
output = model.generate(
    input_ids,
    max_new_tokens=100,
    use_cache=True,        # This enables KV caching (default)
)

# Manual control via past_key_values
outputs = model(input_ids)
past_kv = outputs.past_key_values  # Tuple of (K, V) per layer

# Next token: only pass the new token + cached KV
next_outputs = model(
    new_token_id,
    past_key_values=past_kv,  # Reuse cached K, V
)
```

## Code Walkthrough

**Files:**
- `kv_cache_demo.py` — Implements text generation with and without KV cache from scratch. Measures the speedup. Visualizes what gets cached and reused at each step. Calculates memory usage at different sequence lengths. Compares generation time for increasing sequence lengths to demonstrate the O(n^2) vs O(n) difference.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module14_inference_optimization/step01_kv_cache/
python kv_cache_demo.py
```

Expected runtime: 3-5 minutes.

## Exercises

1. **Memory vs Speed Tradeoff**: Measure KV cache memory usage at sequence lengths 128, 256, 512, 1024, 2048, 4096. Plot memory usage vs sequence length. At what point does the cache exceed your GPU memory?

2. **GQA Savings**: Modify the cache calculation for a model using Grouped-Query Attention with 8 KV heads instead of 32. How much memory is saved?

3. **Batch KV Cache**: Measure cache memory when serving 2, 4, 8, 16 concurrent requests. How does batching affect total memory? When does the server run out of memory?

4. **Cache Precision**: Compare cache memory with fp32 vs fp16 vs int8 values. How does reduced precision affect generation quality?

5. **Prefill vs Decode Timing**: Time the prefill phase (processing a 500-token prompt) vs the decode phase (generating 100 tokens). Which phase is faster per token? Why?

## Key Takeaway

The KV cache is the single most important inference optimization for language models. By storing previously computed Key and Value projections instead of recomputing them at every step, it transforms generation from O(n^2) to O(n) total computation. The tradeoff is memory — the cache grows linearly with sequence length and can consume gigabytes for large models. Understanding this tradeoff is essential for every other inference optimization: speculative decoding, continuous batching, PagedAttention, and quantization all interact with the KV cache.
