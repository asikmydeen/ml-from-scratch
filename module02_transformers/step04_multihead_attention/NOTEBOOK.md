# Step 04: Multi-Head Attention

## Prerequisites
- Step 03 (self-attention -- Q/K/V, scores, softmax, weighted sum)
- Understanding of why one attention pattern is not enough

## The Big Idea

A single attention head learns ONE way to relate tokens -- maybe it captures syntactic relationships (subject-verb), or maybe it captures semantic ones (pronouns to their referents). But language has MANY types of relationships simultaneously. "The tired cat, which had been running all day, finally sat on the soft mat" has syntactic structure, coreference, modifier relationships, and temporal ordering all at once.

**Multi-head attention** solves this by running several attention heads in parallel, each with its own Q/K/V projections. Each head learns to focus on a different type of relationship. One head might attend to the previous word (local context), another to the subject of the sentence (long-range dependency), another to adjective-noun pairs. After all heads compute their outputs, the results are concatenated and projected back to the model dimension.

This is not just a theoretical nicety -- multi-head attention is significantly more powerful than single-head attention with the same parameter count. It is used in every transformer model.

## Key Concepts

### 1. Why Multiple Heads?

A single attention head produces ONE set of attention weights -- one way of looking at the sequence. But consider:

```
"The cat that I saw yesterday at the park sat on the mat"

Relationships a model needs to capture:
  - "cat" → "sat" (subject-verb agreement, 8 tokens apart)
  - "cat" → "the" (article-noun)
  - "sat" → "on" → "mat" (verb-preposition-object)
  - "I" → "saw" (subject-verb, different clause)
  - "yesterday" → "saw" (temporal modifier)
```

One attention pattern cannot capture all of these simultaneously. Multiple heads can each specialize.

### 2. How It Works

```
Input X: shape (batch, seq_len, d_model)

For each head h = 1, ..., n_heads:
    Q_h = X @ W_Q_h     shape: (batch, seq_len, d_k)
    K_h = X @ W_K_h     shape: (batch, seq_len, d_k)
    V_h = X @ W_V_h     shape: (batch, seq_len, d_v)

    head_h = Attention(Q_h, K_h, V_h)   shape: (batch, seq_len, d_v)

Concatenate all heads:
    concat = [head_1, head_2, ..., head_n]  shape: (batch, seq_len, n_heads * d_v)

Final projection:
    output = concat @ W_O    shape: (batch, seq_len, d_model)
```

### 3. Dimension Math

The key insight: split the model dimension across heads rather than multiplying it.

```
d_model = 512 (total dimension)
n_heads = 8

d_k = d_v = d_model / n_heads = 64  (per-head dimension)
```

| Component | Shape | Parameters |
|---|---|---|
| W_Q per head | (512, 64) | 32,768 |
| W_K per head | (512, 64) | 32,768 |
| W_V per head | (512, 64) | 32,768 |
| All heads Q | (512, 512) | 262,144 |
| All heads K | (512, 512) | 262,144 |
| All heads V | (512, 512) | 262,144 |
| W_O (output) | (512, 512) | 262,144 |
| **Total** | | **1,048,576** (~1M) |

This is the same parameter count as a single head with d_k = 512, but much more powerful because 8 separate attention patterns are learned.

### 4. Efficient Implementation

Rather than looping over heads, we project to the full dimension and then reshape:

```python
# Instead of 8 separate (512, 64) projections:
Q_all = X @ W_Q   # (batch, seq_len, 512)
# Reshape to (batch, n_heads, seq_len, d_k)
Q = Q_all.reshape(batch, seq_len, n_heads, d_k).transpose(1, 2)
```

This makes one big matrix multiply instead of n_heads small ones -- much faster on GPUs.

### 5. What Different Heads Learn

Research has shown that in trained transformers:
- **Some heads** attend to the previous token (local/positional)
- **Some heads** attend to specific syntactic roles (subject, object)
- **Some heads** attend to the separator/CLS token
- **Some heads** capture long-range coreference
- **Some heads** focus on rare/important words

This specialization emerges naturally from training -- nobody programs it.

### 6. Attention Output Shapes

```
Input:              (batch, seq_len, d_model)     e.g. (32, 100, 512)
Per-head Q/K/V:     (batch, n_heads, seq_len, d_k)  e.g. (32, 8, 100, 64)
Attention weights:  (batch, n_heads, seq_len, seq_len)  e.g. (32, 8, 100, 100)
Per-head output:    (batch, n_heads, seq_len, d_v)  e.g. (32, 8, 100, 64)
Concatenated:       (batch, seq_len, n_heads * d_v)  e.g. (32, 100, 512)
Final output:       (batch, seq_len, d_model)     e.g. (32, 100, 512)
```

Input and output have the same shape -- this is important for stacking multiple transformer blocks.

## Code Walkthrough

**File:** `multihead_attention.py`

Implements multi-head attention from scratch in both NumPy and PyTorch. Shows how each head produces different attention patterns. Visualizes the attention weights for each head to demonstrate specialization. Includes the efficient implementation (project-reshape-transpose) alongside the head-by-head version for clarity.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module02_transformers/step04_multihead_attention/
python multihead_attention.py
```

## Exercises

### Exercise 1: Head Count
Try n_heads = 1, 2, 4, 8, 16 with d_model = 128. How does the per-head dimension change? Is there a minimum useful d_k?

### Exercise 2: Attention Pattern Diversity
After running the code, compare attention patterns across heads. Are they different? If using random weights (untrained), they will be -- but after training, the differences become meaningful.

### Exercise 3: Remove the Output Projection
Remove W_O and just concatenate the heads. How does the output change? W_O mixes information across heads -- it is not just reshaping.

### Exercise 4: Parameter Count Comparison
Compare total parameters for: (a) single head with d_k = 512, (b) 8 heads with d_k = 64. Are they the same? (They should be, plus the output projection W_O.)

### Exercise 5: Causal Multi-Head
Add causal masking to the multi-head attention. Verify that each head's attention pattern is properly masked (lower triangular).

## Key Takeaway

Multi-head attention runs several attention mechanisms in parallel, each learning to focus on different types of relationships in the input. By splitting the model dimension across heads (d_k = d_model / n_heads), we get multiple attention patterns at roughly the same computational cost as a single large attention head. The outputs are concatenated and projected, producing a rich representation that captures many aspects of the input simultaneously.
