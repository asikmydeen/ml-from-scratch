"""
Module 02, Step 04: Multi-Head Attention
==========================================

Multi-head attention runs several attention mechanisms in parallel,
each learning different relationships between tokens.

This script:
1. Head-by-head implementation (clear, educational)
2. Efficient implementation (project-reshape-transpose, production-style)
3. Visualization of per-head attention patterns
4. Both NumPy and PyTorch implementations
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===================================================================
# 1. MULTI-HEAD ATTENTION: Head by Head (NumPy)
# ===================================================================

print("=" * 60)
print("MULTI-HEAD ATTENTION: Head by Head")
print("=" * 60)

np.random.seed(42)

# Setup
seq_len = 5
d_model = 16    # Embedding dimension
n_heads = 4     # Number of attention heads
d_k = d_model // n_heads  # Per-head dimension = 4

tokens = ["The", "big", "cat", "sat", "down"]
X = np.random.randn(seq_len, d_model)

print(f"\nInput: {seq_len} tokens, d_model={d_model}")
print(f"Heads: {n_heads}, d_k per head: {d_k}")
print(f"Total: {n_heads} x {d_k} = {n_heads * d_k} = d_model (dimensions preserved)")

def softmax(x, axis=-1):
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def single_head_attention(X, W_Q, W_K, W_V, d_k, causal=False):
    """One attention head."""
    Q = X @ W_Q
    K = X @ W_K
    V = X @ W_V
    scores = Q @ K.T / np.sqrt(d_k)
    if causal:
        mask = np.triu(np.ones((X.shape[0], X.shape[0])), k=1).astype(bool)
        scores[mask] = -1e9
    weights = softmax(scores)
    output = weights @ V
    return output, weights

# Create separate weight matrices for each head
heads_output = []
heads_weights = []

for h in range(n_heads):
    # Each head has its own Q, K, V projections
    W_Q_h = np.random.randn(d_model, d_k) * 0.3
    W_K_h = np.random.randn(d_model, d_k) * 0.3
    W_V_h = np.random.randn(d_model, d_k) * 0.3

    output_h, weights_h = single_head_attention(X, W_Q_h, W_K_h, W_V_h, d_k, causal=True)
    heads_output.append(output_h)
    heads_weights.append(weights_h)

    print(f"\n--- Head {h} attention weights ---")
    print(f"{'':>6}", end="")
    for token in tokens:
        print(f" {token:>5s}", end="")
    print()
    for i, token in enumerate(tokens):
        print(f"{token:>6s}", end="")
        for j in range(seq_len):
            w = weights_h[i][j]
            if w > 0.3:
                marker = f"{w:.2f}"  # Strong attention
            elif w > 0.1:
                marker = f"{w:.2f}"
            else:
                marker = f" {w:.2f}"[1:]  # Weak attention
            print(f" {marker:>5s}", end="")
        print()

# Concatenate all heads
concat = np.concatenate(heads_output, axis=-1)  # (seq_len, n_heads * d_k)
print(f"\nConcatenated heads shape: {concat.shape}")
print(f"  = {n_heads} heads x {d_k} dims = {n_heads * d_k} (= d_model)")

# Output projection
W_O = np.random.randn(d_model, d_model) * 0.3
output = concat @ W_O  # (seq_len, d_model)
print(f"After output projection: {output.shape} (back to d_model)")

# Show that each head attends differently
print(f"\n--- Head Specialization ---")
print("Which token does each head focus on most? (per query token)")
for h in range(n_heads):
    max_attn_per_query = []
    for i in range(seq_len):
        j = np.argmax(heads_weights[h][i])
        max_attn_per_query.append(tokens[j])
    print(f"  Head {h}: {max_attn_per_query}")

print("\nDifferent heads focus on different tokens — this is the power of multi-head!")


# ===================================================================
# 2. EFFICIENT PYTORCH IMPLEMENTATION
# ===================================================================

print(f"\n{'=' * 60}")
print("EFFICIENT PYTORCH IMPLEMENTATION")
print("=" * 60)

class MultiHeadAttention(nn.Module):
    """
    Multi-head attention: the efficient implementation.

    Instead of n_heads separate matrix multiplies, we:
    1. Project to (d_model) dimensions with one big matrix
    2. Reshape to (n_heads, d_k) — splitting across heads
    3. Compute attention for all heads at once
    4. Reshape back and project with W_O

    This is much faster on GPUs due to fewer, larger matrix operations.
    """

    def __init__(self, d_model, n_heads, causal=False):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.causal = causal

        # One big projection for all heads at once
        # This is equivalent to n_heads separate (d_model, d_k) matrices
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        """
        x: (batch, seq_len, d_model)
        Returns: (batch, seq_len, d_model), (batch, n_heads, seq_len, seq_len)
        """
        batch_size, seq_len, _ = x.shape

        # Step 1: Project all heads at once
        Q = self.W_Q(x)  # (batch, seq_len, d_model)
        K = self.W_K(x)
        V = self.W_V(x)

        # Step 2: Reshape to separate heads
        # (batch, seq_len, d_model) → (batch, seq_len, n_heads, d_k) → (batch, n_heads, seq_len, d_k)
        Q = Q.reshape(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = K.reshape(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = V.reshape(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # Step 3: Compute attention for all heads simultaneously
        # scores: (batch, n_heads, seq_len, seq_len)
        scores = Q @ K.transpose(-2, -1) / (self.d_k ** 0.5)

        if self.causal:
            mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
            scores = scores.masked_fill(mask, float('-inf'))

        weights = F.softmax(scores, dim=-1)

        # Weighted sum: (batch, n_heads, seq_len, d_k)
        attn_output = weights @ V

        # Step 4: Reshape back — concatenate heads
        # (batch, n_heads, seq_len, d_k) → (batch, seq_len, n_heads, d_k) → (batch, seq_len, d_model)
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, self.d_model)

        # Step 5: Output projection
        output = self.W_O(attn_output)

        return output, weights


# Demonstrate
d_model = 64
n_heads = 4
mha = MultiHeadAttention(d_model, n_heads, causal=True)

# Create sample input
batch_size = 2
seq_len = 8
x = torch.randn(batch_size, seq_len, d_model)

output, weights = mha(x)

print(f"\nInput shape:   {x.shape}  (batch={batch_size}, seq_len={seq_len}, d_model={d_model})")
print(f"Output shape:  {output.shape}  (same as input — stackable!)")
print(f"Weights shape: {weights.shape}  (batch, n_heads, seq_len, seq_len)")

# Parameter count
total_params = sum(p.numel() for p in mha.parameters())
print(f"\nParameters:")
for name, param in mha.named_parameters():
    print(f"  {name:12s}: {list(param.shape)} = {param.numel():,}")
print(f"  Total: {total_params:,}")

# Show attention weights for each head (first example)
print(f"\nAttention patterns per head (first example, showing diagonals):")
for h in range(n_heads):
    # Show how much each token attends to itself vs others
    w = weights[0, h].detach().numpy()
    self_attn = [f"{w[i, i]:.2f}" for i in range(min(seq_len, 5))]
    print(f"  Head {h}: self-attention = [{', '.join(self_attn)}, ...]")


# ===================================================================
# 3. HEAD-BY-HEAD vs EFFICIENT: Same Result
# ===================================================================

print(f"\n{'=' * 60}")
print("VERIFICATION: Head-by-Head = Efficient Implementation")
print("=" * 60)

# Show they produce the same output shape and structure
print(f"""
Head-by-head approach:
    for h in range(n_heads):
        Q_h = x @ W_Q_h                    # (batch, seq_len, d_k)
        K_h = x @ W_K_h
        V_h = x @ W_V_h
        head_h = softmax(Q_h @ K_h^T / sqrt(d_k)) @ V_h
    concat = cat(head_0, head_1, ..., head_n)  # (batch, seq_len, d_model)
    output = concat @ W_O

Efficient approach:
    Q = x @ W_Q                             # (batch, seq_len, d_model)
    Q = Q.reshape(batch, seq_len, n_heads, d_k).transpose(1, 2)
                                             # (batch, n_heads, seq_len, d_k)
    K, V = same reshape
    heads = softmax(Q @ K^T / sqrt(d_k)) @ V  # all heads at once!
    concat = heads.transpose(1, 2).reshape(batch, seq_len, d_model)
    output = concat @ W_O

Same math, same result. Efficient version is faster because:
  - One big matmul instead of n_heads small ones
  - GPUs love large, regular operations
  - Batched attention computation
""")


# ===================================================================
# 4. COMPARISON WITH nn.MultiheadAttention
# ===================================================================

print("=" * 60)
print("PyTorch BUILT-IN: nn.MultiheadAttention")
print("=" * 60)

# PyTorch has this built in
pytorch_mha = nn.MultiheadAttention(
    embed_dim=d_model,
    num_heads=n_heads,
    batch_first=True,
)

# Generate a causal mask for the built-in
causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()

output_builtin, weights_builtin = pytorch_mha(x, x, x, attn_mask=causal_mask)

print(f"\nnn.MultiheadAttention:")
print(f"  Input:   {x.shape}")
print(f"  Output:  {output_builtin.shape}")
print(f"  Weights: {weights_builtin.shape}")
print(f"  Params:  {sum(p.numel() for p in pytorch_mha.parameters()):,}")

print(f"""
Our implementation vs PyTorch built-in:
  - Same shapes, same concept
  - PyTorch version is more optimized (fused kernels on GPU)
  - PyTorch supports additional features (key_padding_mask, etc.)
  - Understanding our version means understanding the built-in
""")


# ===================================================================
# Summary
# ===================================================================

print("=" * 60)
print("MULTI-HEAD ATTENTION SUMMARY")
print("=" * 60)

print(f"""
Multi-head attention = multiple attention heads in parallel.

Each head learns different relationships:
  Head 0: might focus on adjacent words (syntax)
  Head 1: might focus on the subject (coreference)
  Head 2: might focus on modifiers (semantics)
  Head 3: might focus on punctuation/structure

The math:
  Q, K, V = X @ W_Q, X @ W_K, X @ W_V    (project)
  Reshape to separate heads                 (split)
  Attention per head                        (attend)
  Concatenate + project with W_O            (combine)

Dimensions:
  d_model = n_heads * d_k
  Parameters = 4 * d_model^2  (for W_Q, W_K, W_V, W_O)

This is one half of a transformer block.
The other half: Feed-Forward Network + Layer Norm + Residuals.
That's Step 05.
""")
