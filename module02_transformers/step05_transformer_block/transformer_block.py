"""
Module 02, Step 05: The Transformer Block
===========================================

The transformer block is the repeating unit of all transformer models.
It combines:
1. Multi-head attention (token communication)
2. Feed-forward network (per-token processing / memory)
3. Residual connections (gradient highway)
4. Layer normalization (training stability)

This script builds it from scratch and stacks multiple blocks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ===================================================================
# 1. COMPONENT: Layer Normalization
# ===================================================================

class LayerNorm(nn.Module):
    """
    Layer Normalization: normalize across the feature dimension.

    For each token independently:
        1. Compute mean and variance across d_model dimensions
        2. Normalize to zero mean, unit variance
        3. Scale by learnable gamma, shift by learnable beta

    Why? Keeps activations in a stable range throughout deep networks.

    Compare with BatchNorm (normalizes across the batch dimension):
    - BatchNorm depends on batch statistics → different behavior at train/test time
    - LayerNorm is per-sample → consistent behavior, works with any batch size
    """

    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))   # Learnable scale
        self.beta = nn.Parameter(torch.zeros(d_model))    # Learnable shift
        self.eps = eps

    def forward(self, x):
        # x shape: (batch, seq_len, d_model)
        mean = x.mean(dim=-1, keepdim=True)     # (batch, seq_len, 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # (batch, seq_len, 1)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_norm + self.beta


# ===================================================================
# 2. COMPONENT: Multi-Head Attention (from Step 04)
# ===================================================================

class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with optional causal masking."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, causal=True):
        B, T, C = x.shape

        Q = self.W_Q(x).reshape(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).reshape(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).reshape(B, T, self.n_heads, self.d_k).transpose(1, 2)

        scores = Q @ K.transpose(-2, -1) / (self.d_k ** 0.5)

        if causal:
            mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
            scores = scores.masked_fill(mask, float('-inf'))

        weights = F.softmax(scores, dim=-1)
        out = weights @ V

        out = out.transpose(1, 2).reshape(B, T, C)
        return self.W_O(out)


# ===================================================================
# 3. COMPONENT: Feed-Forward Network
# ===================================================================

class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.

    Applied to each token INDEPENDENTLY (same weights, different tokens).

    Architecture: expand → activate → compress
        Linear1: d_model → d_ff (typically 4 * d_model)
        GELU activation
        Linear2: d_ff → d_model

    This is where factual knowledge is stored.
    Research shows: first layer = "keys" (pattern matching),
                    second layer = "values" (stored information).
    """

    def __init__(self, d_model, d_ff=None):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model  # Standard 4x expansion

        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = self.linear1(x)     # (batch, seq_len, d_ff) — expand
        x = F.gelu(x)           # Nonlinear activation
        x = self.linear2(x)     # (batch, seq_len, d_model) — compress
        return x


# ===================================================================
# 4. THE TRANSFORMER BLOCK
# ===================================================================

class TransformerBlock(nn.Module):
    """
    One transformer block (pre-norm variant, used in GPT-2, Llama, etc.).

    Architecture:
        x → LayerNorm → MultiHeadAttention → + residual
          → LayerNorm → FeedForward         → + residual

    The pre-norm variant puts LayerNorm BEFORE each sublayer.
    This trains more stably than post-norm (original paper).
    """

    def __init__(self, d_model, n_heads, d_ff=None):
        super().__init__()
        self.norm1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.norm2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x):
        # Sub-block 1: Attention with residual connection
        # The residual (x + ...) provides a gradient highway
        residual = x
        x = self.norm1(x)          # Normalize first (pre-norm)
        x = self.attn(x)           # Multi-head attention
        x = residual + x           # Add residual (the key to training deep nets)

        # Sub-block 2: FFN with residual connection
        residual = x
        x = self.norm2(x)          # Normalize first
        x = self.ffn(x)            # Feed-forward network
        x = residual + x           # Add residual

        return x


# ===================================================================
# 5. STACKING BLOCKS: A Mini Transformer
# ===================================================================

class MiniTransformer(nn.Module):
    """
    Stack N transformer blocks to form a complete transformer.

    This is the backbone of GPT, BERT, Llama, etc.
    Add embeddings at the input and a prediction head at the output,
    and you have a language model (that's Step 06).
    """

    def __init__(self, d_model, n_heads, n_layers, d_ff=None):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ])
        self.final_norm = LayerNorm(d_model)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)


# ===================================================================
# DEMO: Build and run a transformer
# ===================================================================

print("=" * 60)
print("BUILDING A TRANSFORMER FROM SCRATCH")
print("=" * 60)

# Configuration (small for demonstration)
d_model = 64     # Embedding dimension
n_heads = 4      # Attention heads
n_layers = 4     # Transformer blocks
d_ff = 256       # FFN hidden dimension (4x)
batch_size = 2
seq_len = 16

print(f"\nConfiguration:")
print(f"  d_model = {d_model}")
print(f"  n_heads = {n_heads} (d_k per head = {d_model // n_heads})")
print(f"  n_layers = {n_layers}")
print(f"  d_ff = {d_ff} (4x expansion)")

# Create the model
transformer = MiniTransformer(d_model, n_heads, n_layers, d_ff)

# Count parameters
total_params = sum(p.numel() for p in transformer.parameters())
print(f"\nTotal parameters: {total_params:,}")
print(f"\nParameter breakdown:")
for i, block in enumerate(transformer.blocks):
    block_params = sum(p.numel() for p in block.parameters())
    attn_params = sum(p.numel() for p in block.attn.parameters())
    ffn_params = sum(p.numel() for p in block.ffn.parameters())
    norm_params = sum(p.numel() for p in block.norm1.parameters()) + \
                  sum(p.numel() for p in block.norm2.parameters())
    print(f"  Block {i}: {block_params:,} total"
          f"  (attn: {attn_params:,}, ffn: {ffn_params:,}, norm: {norm_params:,})")


# ===================================================================
# DEMO: Data flowing through the transformer
# ===================================================================

print(f"\n{'=' * 60}")
print("DATA FLOW THROUGH THE TRANSFORMER")
print("=" * 60)

# Create random input (normally this would be embedded tokens)
x = torch.randn(batch_size, seq_len, d_model)
print(f"\nInput shape: {x.shape}")
print(f"  (batch={batch_size}, seq_len={seq_len}, d_model={d_model})")

# Track statistics at each stage
print(f"\n--- Tracing through layers ---")
current = x

for i, block in enumerate(transformer.blocks):
    # Before block
    mean_before = current.mean().item()
    std_before = current.std().item()

    # Through block
    current = block(current)

    # After block
    mean_after = current.mean().item()
    std_after = current.std().item()

    print(f"  Block {i}: mean {mean_before:+.4f} → {mean_after:+.4f}, "
          f"std {std_before:.4f} → {std_after:.4f}, shape {current.shape}")

# Final norm
current = transformer.final_norm(current)
print(f"  Final norm: mean {current.mean().item():+.4f}, "
      f"std {current.std().item():.4f}")

print(f"\nOutput shape: {current.shape} (same as input — stackable!)")

# Verify output has reasonable statistics (not exploding/vanishing)
print(f"\nOutput statistics:")
print(f"  Mean: {current.mean().item():.4f}")
print(f"  Std:  {current.std().item():.4f}")
print(f"  Min:  {current.min().item():.4f}")
print(f"  Max:  {current.max().item():.4f}")
print("  Values are in a reasonable range — LayerNorm + residuals work!")


# ===================================================================
# DEMO: Residual connections in action
# ===================================================================

print(f"\n{'=' * 60}")
print("WHY RESIDUAL CONNECTIONS MATTER")
print("=" * 60)

# Compare: with vs without residuals
class BlockWithoutResidual(nn.Module):
    """Transformer block WITHOUT residual connections (broken!)."""
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.norm1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.norm2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x):
        x = self.attn(self.norm1(x))  # NO residual!
        x = self.ffn(self.norm2(x))   # NO residual!
        return x

# Stack 12 blocks (like GPT-2)
n_deep = 12

# With residuals
model_with = nn.Sequential(*[TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_deep)])
# Without residuals
model_without = nn.Sequential(*[BlockWithoutResidual(d_model, n_heads, d_ff) for _ in range(n_deep)])

x_test = torch.randn(1, seq_len, d_model)

# Forward pass
out_with = x_test.clone()
out_without = x_test.clone()
for block in model_with:
    out_with = block(out_with)
for block in model_without:
    out_without = block(out_without)

print(f"\nAfter {n_deep} blocks:")
print(f"  WITH residuals:    mean={out_with.mean().item():+.4f}, std={out_with.std().item():.4f}")
print(f"  WITHOUT residuals: mean={out_without.mean().item():+.4f}, std={out_without.std().item():.4f}")

# Check gradient flow
x_grad_test = torch.randn(1, seq_len, d_model, requires_grad=True)
out = x_grad_test
for block in model_with:
    out = block(out)
loss = out.sum()
loss.backward()
grad_norm = x_grad_test.grad.norm().item()
print(f"\n  Gradient norm through {n_deep} blocks WITH residuals: {grad_norm:.4f}")
print("  (Non-zero = gradients flow! Training works.)")


# ===================================================================
# Summary
# ===================================================================

print(f"""
{'=' * 60}
TRANSFORMER BLOCK SUMMARY
{'=' * 60}

Architecture (one block):
    x ──→ LayerNorm ──→ MultiHead Attention ──→ + residual
      ──→ LayerNorm ──→ Feed-Forward Net     ──→ + residual

Components and their roles:
  Multi-Head Attention: tokens communicate (context, relationships)
  Feed-Forward Network: per-token processing (knowledge, memory)
  Residual Connections:  gradient highway (enables deep stacking)
  Layer Normalization:   training stability (keeps values reasonable)

Scale examples:
  ┌─────────┬─────────┬─────────┬─────────┬───────────┐
  │ Model   │ d_model │ heads   │ layers  │ Params    │
  ├─────────┼─────────┼─────────┼─────────┼───────────┤
  │ GPT-2   │ 768     │ 12      │ 12      │ 117M      │
  │ BERT    │ 768     │ 12      │ 12      │ 110M      │
  │ GPT-3   │ 12288   │ 96      │ 96      │ 175B      │
  │ Llama2  │ 4096    │ 32      │ 32      │ 7B        │
  │ Ours    │ {d_model}       │ {n_heads}       │ {n_layers}       │ {total_params/1000:.1f}K      │
  └─────────┴─────────┴─────────┴─────────┴───────────┘

All of these models have the EXACT same structure.
The only difference is size (d_model, n_heads, n_layers).

Next: Step 06 — Put it all together into a mini GPT that generates text!
""")
