"""
Module 02, Step 03: Self-Attention from Scratch
=================================================

The core mechanism of all transformers, implemented step by step.

Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

This script:
1. Builds attention step by step with NumPy (every matrix shown)
2. Demonstrates causal masking for autoregressive models
3. Provides a clean PyTorch implementation
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===================================================================
# 1. SELF-ATTENTION: STEP BY STEP
# ===================================================================

print("=" * 60)
print("SELF-ATTENTION: Step by Step (NumPy)")
print("=" * 60)

np.random.seed(42)

# Setup: 4 tokens, each with a 6-dimensional embedding
# Imagine these are the word embeddings for: "The cat sat down"
seq_len = 4
d_model = 6   # Embedding dimension
d_k = 4       # Key/Query dimension (often d_model // n_heads)

tokens = ["The", "cat", "sat", "down"]
X = np.random.randn(seq_len, d_model)  # (4, 6) — input embeddings

print(f"\nInput: {seq_len} tokens, each {d_model}-dimensional")
print(f"Tokens: {tokens}")
print(f"\nX (input embeddings):")
for i, token in enumerate(tokens):
    print(f"  {token:4s}: [{', '.join(f'{v:+.2f}' for v in X[i])}]")

# ---- Step 1: Project to Q, K, V ----
print(f"\n--- Step 1: Project input to Q, K, V ---")
print(f"Q = X @ W_Q,  K = X @ W_K,  V = X @ W_V")

# Weight matrices (normally learned, here random for demo)
W_Q = np.random.randn(d_model, d_k) * 0.5
W_K = np.random.randn(d_model, d_k) * 0.5
W_V = np.random.randn(d_model, d_k) * 0.5

Q = X @ W_Q   # (4, 4) — each token's query vector
K = X @ W_K   # (4, 4) — each token's key vector
V = X @ W_V   # (4, 4) — each token's value vector

print(f"\nQ (queries — 'what am I looking for?'):")
for i, token in enumerate(tokens):
    print(f"  {token:4s}: [{', '.join(f'{v:+.2f}' for v in Q[i])}]")

print(f"\nK (keys — 'what do I contain?'):")
for i, token in enumerate(tokens):
    print(f"  {token:4s}: [{', '.join(f'{v:+.2f}' for v in K[i])}]")

print(f"\nV (values — 'what information do I carry?'):")
for i, token in enumerate(tokens):
    print(f"  {token:4s}: [{', '.join(f'{v:+.2f}' for v in V[i])}]")

# ---- Step 2: Compute attention scores ----
print(f"\n--- Step 2: Attention scores = Q @ K^T ---")
scores = Q @ K.T   # (4, 4) — score[i][j] = how much token i attends to token j

print(f"\nScore matrix (Q @ K^T):")
print(f"{'':>6}", end="")
for token in tokens:
    print(f"  {token:>6s}", end="")
print()
for i, token in enumerate(tokens):
    print(f"{token:>6s}", end="")
    for j in range(seq_len):
        print(f"  {scores[i][j]:6.2f}", end="")
    print()

print(f"\nEach row shows: how much does this token attend to each other token?")
print(f"Higher score = more attention. The scores are raw (not yet normalized).")

# ---- Step 3: Scale ----
print(f"\n--- Step 3: Scale by sqrt(d_k) = sqrt({d_k}) = {np.sqrt(d_k):.2f} ---")
scaled_scores = scores / np.sqrt(d_k)

print(f"\nScaled score matrix:")
print(f"{'':>6}", end="")
for token in tokens:
    print(f"  {token:>6s}", end="")
print()
for i, token in enumerate(tokens):
    print(f"{token:>6s}", end="")
    for j in range(seq_len):
        print(f"  {scaled_scores[i][j]:6.2f}", end="")
    print()

print(f"\nWhy scale? Without scaling, large dot products push softmax to extremes")
print(f"(all weight on one token, zero on others). Scaling keeps gradients healthy.")

# ---- Step 4: Softmax ----
print(f"\n--- Step 4: Softmax (convert scores to probabilities) ---")

def softmax(x, axis=-1):
    """Numerically stable softmax."""
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

attention_weights = softmax(scaled_scores)

print(f"\nAttention weights (each row sums to 1.0):")
print(f"{'':>6}", end="")
for token in tokens:
    print(f"  {token:>6s}", end="")
print("    sum")
for i, token in enumerate(tokens):
    print(f"{token:>6s}", end="")
    for j in range(seq_len):
        print(f"  {attention_weights[i][j]:6.3f}", end="")
    print(f"  = {attention_weights[i].sum():.3f}")

print(f"\nReading the attention matrix:")
print(f"  Row = which token is 'looking'")
print(f"  Col = which token is being 'looked at'")
print(f"  Value = how much attention (0 = ignore, 1 = full focus)")

# Find strongest attention for each token
for i, token in enumerate(tokens):
    j = np.argmax(attention_weights[i])
    print(f"  '{token}' attends most to '{tokens[j]}' ({attention_weights[i][j]:.3f})")

# ---- Step 5: Weighted sum of Values ----
print(f"\n--- Step 5: Output = Attention_weights @ V ---")
output = attention_weights @ V   # (4, 4)

print(f"\nOutput (each token's new representation):")
for i, token in enumerate(tokens):
    print(f"  {token:4s}: [{', '.join(f'{v:+.2f}' for v in output[i])}]")

print(f"""
Each token's output is a weighted combination of ALL value vectors.
Token '{tokens[0]}' output = {attention_weights[0][0]:.2f}*V({tokens[0]}) + {attention_weights[0][1]:.2f}*V({tokens[1]}) + {attention_weights[0][2]:.2f}*V({tokens[2]}) + {attention_weights[0][3]:.2f}*V({tokens[3]})

The complete formula:
    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
""")


# ===================================================================
# 2. CAUSAL MASKING (for autoregressive models)
# ===================================================================

print("=" * 60)
print("CAUSAL MASKING (for GPT-like models)")
print("=" * 60)

print("""
In language models that generate text left-to-right (GPT, Llama),
each token must NOT see future tokens during training.

'The cat sat down' — when processing 'sat', the model can see
'The' and 'cat' but NOT 'down'.

We enforce this with a causal mask: set future scores to -infinity.
After softmax, -infinity becomes 0 (zero attention to future tokens).
""")

# Create causal mask
# mask[i][j] = True if j > i (future position)
causal_mask = np.triu(np.ones((seq_len, seq_len)), k=1).astype(bool)

print(f"Causal mask (True = blocked):")
print(f"{'':>6}", end="")
for token in tokens:
    print(f"  {token:>6s}", end="")
print()
for i, token in enumerate(tokens):
    print(f"{token:>6s}", end="")
    for j in range(seq_len):
        symbol = "BLOCK" if causal_mask[i][j] else "  ok "
        print(f"  {symbol}", end="")
    print()

# Apply mask: set blocked positions to -infinity
masked_scores = scaled_scores.copy()
masked_scores[causal_mask] = -1e9  # -infinity (practically)

print(f"\nMasked scores (future positions = -inf):")
print(f"{'':>6}", end="")
for token in tokens:
    print(f"  {token:>6s}", end="")
print()
for i, token in enumerate(tokens):
    print(f"{token:>6s}", end="")
    for j in range(seq_len):
        val = masked_scores[i][j]
        if val < -1e8:
            print(f"  {'  -inf':>6s}", end="")
        else:
            print(f"  {val:6.2f}", end="")
    print()

# Softmax of masked scores
causal_weights = softmax(masked_scores)

print(f"\nCausal attention weights:")
print(f"{'':>6}", end="")
for token in tokens:
    print(f"  {token:>6s}", end="")
print("    sum")
for i, token in enumerate(tokens):
    print(f"{token:>6s}", end="")
    for j in range(seq_len):
        print(f"  {causal_weights[i][j]:6.3f}", end="")
    print(f"  = {causal_weights[i].sum():.3f}")

print(f"""
Compare with unmasked attention above:
  'The'  can only see itself → all weight on itself
  'cat'  can see 'The' and itself
  'sat'  can see 'The', 'cat', and itself
  'down' can see all tokens (last position)

This is how GPT generates text: each position only uses past context.
""")

causal_output = causal_weights @ V
print(f"Causal attention output:")
for i, token in enumerate(tokens):
    print(f"  {token:4s}: [{', '.join(f'{v:+.2f}' for v in causal_output[i])}]")


# ===================================================================
# 3. PYTORCH IMPLEMENTATION
# ===================================================================

print(f"\n{'=' * 60}")
print("PYTORCH IMPLEMENTATION")
print("=" * 60)

class SelfAttention(nn.Module):
    """
    Single-head self-attention in PyTorch.

    This is the building block of all transformer models.
    Multi-head attention (Step 04) runs multiple of these in parallel.
    """

    def __init__(self, d_model, d_k, causal=False):
        super().__init__()
        self.d_k = d_k
        self.causal = causal

        # Projection matrices (learnable)
        self.W_Q = nn.Linear(d_model, d_k, bias=False)
        self.W_K = nn.Linear(d_model, d_k, bias=False)
        self.W_V = nn.Linear(d_model, d_k, bias=False)

    def forward(self, x):
        """
        x: (batch_size, seq_len, d_model)
        Returns: (batch_size, seq_len, d_k)
        """
        Q = self.W_Q(x)  # (batch, seq_len, d_k)
        K = self.W_K(x)  # (batch, seq_len, d_k)
        V = self.W_V(x)  # (batch, seq_len, d_k)

        # Attention scores
        scores = Q @ K.transpose(-2, -1) / (self.d_k ** 0.5)  # (batch, seq_len, seq_len)

        # Causal mask
        if self.causal:
            seq_len = x.size(1)
            mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
            scores = scores.masked_fill(mask, float('-inf'))

        # Softmax and weighted sum
        weights = F.softmax(scores, dim=-1)  # (batch, seq_len, seq_len)
        output = weights @ V                   # (batch, seq_len, d_k)

        return output, weights


# Demonstrate
d_model = 6
d_k = 4
attn = SelfAttention(d_model, d_k, causal=True)

# Same input as our NumPy example
X_torch = torch.tensor(X, dtype=torch.float32).unsqueeze(0)  # Add batch dim
output_torch, weights_torch = attn(X_torch)

print(f"\nPyTorch self-attention:")
print(f"  Input shape:   {X_torch.shape}  (batch=1, seq_len=4, d_model=6)")
print(f"  Output shape:  {output_torch.shape}  (batch=1, seq_len=4, d_k=4)")
print(f"  Weights shape: {weights_torch.shape}  (batch=1, seq_len=4, seq_len=4)")

print(f"\nAttention weights (PyTorch, causal):")
w = weights_torch[0].detach().numpy()
print(f"{'':>6}", end="")
for token in tokens:
    print(f"  {token:>6s}", end="")
print()
for i, token in enumerate(tokens):
    print(f"{token:>6s}", end="")
    for j in range(seq_len):
        print(f"  {w[i][j]:6.3f}", end="")
    print()

print(f"""
{'=' * 60}
THE COMPLETE SELF-ATTENTION FORMULA
{'=' * 60}

    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

Where:
    Q = X @ W_Q    (queries: what am I looking for?)
    K = X @ W_K    (keys: what do I contain?)
    V = X @ W_V    (values: what info do I carry?)

    Q @ K^T        → score matrix (who is relevant to whom?)
    / sqrt(d_k)    → scale to prevent extreme softmax
    softmax        → normalize to probabilities (weights sum to 1)
    @ V            → weighted sum of values (gather information)

This is the most important equation in modern AI.
Every transformer — GPT, BERT, Llama, Gemma — is built from this.

Causal mask (for language models):
    Block future positions by setting scores to -infinity before softmax.
    This ensures each token only sees past tokens during generation.

Parameters: 3 weight matrices (W_Q, W_K, W_V) — that's it!
    For d_model=512, d_k=64: 3 * 512 * 64 = 98,304 parameters

Next: Multi-head attention — running multiple attention heads in parallel
to capture different types of relationships.
""")
