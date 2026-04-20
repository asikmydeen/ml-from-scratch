"""
Module 02, Step 02: Positional Encoding
=========================================

Transformers process all tokens in parallel — they have no built-in
notion of word order. Positional encoding injects position information
so the model can distinguish "dog bites man" from "man bites dog".

This script implements:
1. Sinusoidal positional encoding (original transformer)
2. RoPE (Rotary Position Embedding — used in Llama/Gemma)
3. Visualizations showing how position is encoded
"""

import numpy as np
import torch
import torch.nn as nn


# ===================================================================
# 1. SINUSOIDAL POSITIONAL ENCODING
# ===================================================================

print("=" * 60)
print("SINUSOIDAL POSITIONAL ENCODING")
print("=" * 60)

def sinusoidal_encoding(max_len, d_model):
    """
    Compute sinusoidal positional encodings.

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Each dimension oscillates at a different frequency:
    - Low-index dimensions: fast oscillation
    - High-index dimensions: slow oscillation

    Args:
        max_len: maximum sequence length
        d_model: embedding dimension (must be even)

    Returns:
        PE: shape (max_len, d_model) — position encoding matrix
    """
    PE = np.zeros((max_len, d_model))

    for pos in range(max_len):
        for i in range(0, d_model, 2):
            # The frequency decreases exponentially with dimension index
            # Low i = high frequency, high i = low frequency
            freq = 1.0 / (10000 ** (i / d_model))

            PE[pos, i]     = np.sin(pos * freq)   # Even dimensions: sine
            PE[pos, i + 1] = np.cos(pos * freq)   # Odd dimensions: cosine

    return PE


# Generate positional encodings
max_len = 50
d_model = 32
PE = sinusoidal_encoding(max_len, d_model)

print(f"\nPositional encoding shape: ({max_len}, {d_model})")
print(f"Each position gets a unique {d_model}-dimensional vector.")

# Show the encoding for first few positions
print(f"\nFirst 4 positions (showing first 8 dimensions):")
print(f"{'Pos':>3} | {'dim0':>6} {'dim1':>6} {'dim2':>6} {'dim3':>6} {'dim4':>6} {'dim5':>6} {'dim6':>6} {'dim7':>6}")
print("-" * 60)
for pos in range(4):
    vals = " ".join(f"{PE[pos, d]:6.3f}" for d in range(8))
    print(f"{pos:3d} | {vals}")

# Visualize the wave patterns for different dimensions
print(f"\n--- Wave Patterns Across Positions ---")
print(f"Showing how each dimension oscillates over position 0-49:")
print(f"Low dimensions = fast oscillation, high dimensions = slow\n")

for dim_idx in [0, 2, 8, 16, 30]:
    # Create a simple ASCII visualization
    values = PE[:, dim_idx]
    line = ""
    for v in values:
        # Map from [-1, 1] to characters
        if v > 0.5:
            line += "#"
        elif v > 0.0:
            line += "+"
        elif v > -0.5:
            line += "."
        else:
            line += " "
    print(f"  Dim {dim_idx:2d}: [{line}]")
    freq = 1.0 / (10000 ** (dim_idx / d_model))
    print(f"          frequency = {freq:.6f}")


# ===================================================================
# 2. UNIQUENESS OF POSITION VECTORS
# ===================================================================

print(f"\n{'=' * 60}")
print("UNIQUENESS: Every Position Has a Different Vector")
print("=" * 60)

# Compute dot products between position vectors
# Similar positions should have higher dot products
print(f"\nDot product between position vectors:")
print(f"(Higher = more similar)\n")
print(f"{'':>6}", end="")
positions_to_show = [0, 1, 2, 5, 10, 25, 49]
for p in positions_to_show:
    print(f"  pos{p:<3d}", end="")
print()

for p1 in positions_to_show:
    print(f"pos{p1:<3d}", end="")
    for p2 in positions_to_show:
        dot = np.dot(PE[p1], PE[p2])
        print(f"  {dot:6.2f}", end="")
    print()

print("\nNotice: diagonal = high (self-similarity), off-diagonal decreases with distance.")


# ===================================================================
# 3. HOW POSITION IS ADDED TO EMBEDDINGS
# ===================================================================

print(f"\n{'=' * 60}")
print("ADDING POSITION TO TOKEN EMBEDDINGS")
print("=" * 60)

# Simulate a simple example
print("""
Example: "the cat sat on the mat"

Step 1: Token embedding (what the word means)
Step 2: Position encoding (where the word is)
Step 3: Add them together (meaning + position)
""")

# Simulated token embeddings (normally from nn.Embedding)
np.random.seed(42)
tokens = ["the", "cat", "sat", "on", "the", "mat"]
token_embeds = np.random.randn(len(tokens), 8)  # 6 tokens, 8 dims (small for demo)
pos_encodes = sinusoidal_encoding(len(tokens), 8)

print(f"Token embeddings (first 4 dims):")
for i, token in enumerate(tokens):
    print(f"  {token:4s} [{i}]: {token_embeds[i, :4]}")

print(f"\nPosition encodings (first 4 dims):")
for i in range(len(tokens)):
    print(f"  pos {i}:    {pos_encodes[i, :4]}")

combined = token_embeds + pos_encodes
print(f"\nCombined = token + position (first 4 dims):")
for i, token in enumerate(tokens):
    print(f"  {token:4s} [{i}]: {combined[i, :4]}")

print("""
Now "the" at position 0 and "the" at position 4 have DIFFERENT vectors,
even though they're the same word. The model can tell them apart!
""")


# ===================================================================
# 4. PYTORCH IMPLEMENTATION
# ===================================================================

print("=" * 60)
print("PYTORCH IMPLEMENTATION")
print("=" * 60)

class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding as a PyTorch module.

    This creates the encoding once and registers it as a buffer
    (non-learnable parameter that moves to GPU with the model).
    """

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # Compute the frequency terms: 10000^(-2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)  # Even dims
        pe[:, 1::2] = torch.cos(position * div_term)  # Odd dims
        pe = pe.unsqueeze(0)  # Add batch dimension: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        x: (batch_size, seq_len, d_model) — token embeddings
        Returns: x + positional encoding
        """
        # Add positional encoding (broadcast across batch)
        return x + self.pe[:, :x.size(1)]


# Demonstrate
d_model = 64
pos_enc = SinusoidalPositionalEncoding(d_model, max_len=100)

# Simulated batch of token embeddings
batch_size = 2
seq_len = 10
token_embeddings = torch.randn(batch_size, seq_len, d_model)
encoded = pos_enc(token_embeddings)

print(f"\nInput:  token embeddings shape {token_embeddings.shape}")
print(f"Output: encoded shape {encoded.shape}  (same shape — position added)")
print(f"\nDifference (position encoding) at pos 0: {(encoded[0, 0] - token_embeddings[0, 0])[:6]}")
print(f"Difference (position encoding) at pos 5: {(encoded[0, 5] - token_embeddings[0, 5])[:6]}")
print("Different position → different encoding added!")


# ===================================================================
# 5. ROPE (ROTARY POSITION EMBEDDING)
# ===================================================================

print(f"\n{'=' * 60}")
print("ROPE: ROTARY POSITION EMBEDDING")
print("=" * 60)

print("""
RoPE is used in modern LLMs (Llama, Gemma, Mistral).
Instead of ADDING position, it ROTATES the vectors.

Key idea: treat pairs of dimensions as 2D coordinates,
then rotate them by position-dependent angles.

Rotation of (x, y) by angle theta:
    x' = x * cos(theta) - y * sin(theta)
    y' = x * sin(theta) + y * cos(theta)
""")


def apply_rope(x, positions):
    """
    Apply Rotary Position Embedding to tensor x.

    x: shape (..., d_model) — vectors to rotate
    positions: shape (...) — position indices

    For each pair of adjacent dimensions (d, d+1):
        Apply rotation by angle = position * base_frequency_for_that_pair
    """
    d_model = x.shape[-1]
    assert d_model % 2 == 0, "d_model must be even"

    # Compute rotation angles for each dimension pair and position
    # Same multi-frequency idea as sinusoidal encoding
    freqs = 1.0 / (10000 ** (torch.arange(0, d_model, 2).float() / d_model))  # (d_model/2,)
    angles = positions.unsqueeze(-1).float() * freqs  # (..., d_model/2)

    cos_angles = torch.cos(angles)
    sin_angles = torch.sin(angles)

    # Split x into pairs: (x0, x1), (x2, x3), ...
    x_even = x[..., 0::2]  # Even dimensions
    x_odd  = x[..., 1::2]  # Odd dimensions

    # Apply 2D rotation to each pair
    x_rotated_even = x_even * cos_angles - x_odd * sin_angles
    x_rotated_odd  = x_even * sin_angles + x_odd * cos_angles

    # Interleave back
    x_rotated = torch.stack([x_rotated_even, x_rotated_odd], dim=-1)
    x_rotated = x_rotated.reshape(x.shape)

    return x_rotated


# Demonstrate RoPE
d_model = 8  # Small for visibility
q = torch.randn(1, d_model)  # A query vector
k = torch.randn(1, d_model)  # A key vector

print(f"Original vectors (d_model={d_model}):")
print(f"  q = {q[0].tolist()}")
print(f"  k = {k[0].tolist()}")

# Apply RoPE at different positions
for pos in [0, 1, 5, 10]:
    q_rotated = apply_rope(q, torch.tensor([pos]))
    print(f"\n  RoPE(q, pos={pos:2d}) = [{', '.join(f'{v:.3f}' for v in q_rotated[0])}]")

# The key property: dot product depends on RELATIVE position
print(f"\n--- RoPE Key Property: Relative Position ---")
print("dot(RoPE(q, m), RoPE(k, n)) depends only on (m - n)\n")

for m, n in [(0, 0), (5, 5), (10, 10), (1, 0), (6, 5), (11, 10), (3, 0), (8, 5)]:
    q_rot = apply_rope(q, torch.tensor([m]))
    k_rot = apply_rope(k, torch.tensor([n]))
    dot_product = torch.dot(q_rot[0], k_rot[0]).item()
    print(f"  dot(RoPE(q,{m:2d}), RoPE(k,{n:2d})) = {dot_product:+.4f}   (m-n = {m-n})")

print("""
Notice: pairs with the same (m-n) give the same dot product!
  (0,0), (5,5), (10,10) all have m-n=0 → same dot product
  (1,0), (6,5), (11,10) all have m-n=1 → same dot product

This means attention weights automatically depend on RELATIVE position,
not absolute position. Very elegant!
""")


# ===================================================================
# 6. COMPARISON
# ===================================================================

print("=" * 60)
print("COMPARISON OF APPROACHES")
print("=" * 60)

print("""
┌───────────────┬─────────────────┬────────────────┬────────────────┐
│ Method        │ How it works    │ Parameters     │ Used by        │
├───────────────┼─────────────────┼────────────────┼────────────────┤
│ Sinusoidal    │ Add sin/cos     │ 0 (computed)   │ Original       │
│               │ patterns to     │                │ Transformer    │
│               │ embeddings      │                │ (2017)         │
├───────────────┼─────────────────┼────────────────┼────────────────┤
│ Learned       │ Learn a vector  │ max_len *      │ BERT, GPT-2    │
│               │ for each pos    │ d_model        │                │
├───────────────┼─────────────────┼────────────────┼────────────────┤
│ RoPE          │ Rotate Q/K      │ 0 (computed)   │ Llama, Gemma,  │
│               │ vectors by      │                │ Mistral, most  │
│               │ position angle  │                │ modern LLMs    │
└───────────────┴─────────────────┴────────────────┴────────────────┘

Key insight: All methods solve the same problem (encode position)
but in different ways. RoPE has become dominant because:
  1. Zero parameters (efficient)
  2. Naturally captures relative position
  3. Good extrapolation to longer sequences
  4. Applied inside attention (cleaner separation of concerns)

Next: Self-attention — the mechanism that lets tokens "look at" each other.
""")
