"""
Module 02, Step 06: Mini GPT — A Complete Language Model
==========================================================

This is the culmination of Module 02: all components assembled into
a working GPT-style language model.

Components (all built from scratch in previous steps):
  - Token embedding (Step 01)
  - Positional embedding (Step 02)
  - Multi-head self-attention with causal mask (Steps 03-04)
  - Feed-forward network (Step 05)
  - Residual connections + LayerNorm (Step 05)
  - Output projection + next-token prediction

This file defines the model. See train_shakespeare.py for training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ===================================================================
# Components (self-contained — no cross-module imports)
# ===================================================================

class LayerNorm(nn.Module):
    """Layer normalization with learnable scale and shift."""

    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta


class CausalSelfAttention(nn.Module):
    """
    Multi-head self-attention with causal mask.

    Each token can only attend to previous tokens (and itself).
    This is what makes it a language model — it generates left to right.
    """

    def __init__(self, d_model, n_heads, max_seq_len, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Pre-compute the causal mask (lower triangular)
        # This is registered as a buffer (non-learnable, moves with .to(device))
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        self.register_buffer('mask', mask)

    def forward(self, x):
        B, T, C = x.shape

        Q = self.W_Q(x).reshape(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).reshape(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).reshape(B, T, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention with causal mask
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)
        scores = scores.masked_fill(self.mask[:T, :T], float('-inf'))
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        out = weights @ V
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.resid_dropout(self.W_O(out))


class FeedForward(nn.Module):
    """Position-wise feed-forward network with GELU activation."""

    def __init__(self, d_model, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """One transformer block: attention + FFN with pre-norm and residuals."""

    def __init__(self, d_model, n_heads, max_seq_len, d_ff=None, dropout=0.1):
        super().__init__()
        self.norm1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len, dropout)
        self.norm2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))   # Attention + residual
        x = x + self.ffn(self.norm2(x))    # FFN + residual
        return x


# ===================================================================
# The Complete GPT Model
# ===================================================================

class MiniGPT(nn.Module):
    """
    A minimal GPT-style language model.

    Architecture:
        Token embedding + Position embedding
        → N Transformer blocks (each: attention + FFN + residuals + norms)
        → Final LayerNorm
        → Output projection (predict next token)

    This is structurally identical to GPT-2, GPT-3, etc.
    The only difference is size.
    """

    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=4,
                 max_seq_len=256, d_ff=None, dropout=0.1):
        super().__init__()

        self.max_seq_len = max_seq_len

        # Embeddings: convert token IDs to vectors
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.embedding_dropout = nn.Dropout(dropout)

        # Transformer blocks: the main processing layers
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, max_seq_len, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # Final layer norm
        self.final_norm = LayerNorm(d_model)

        # Output projection: map d_model → vocab_size (predict next token)
        self.output_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: share weights between token embedding and output projection
        # This is a common trick that reduces parameters and improves performance
        # The intuition: if two tokens are similar in embedding space,
        # they should also be likely alternatives as predictions
        self.output_head.weight = self.token_embedding.weight

        # Initialize weights
        self.apply(self._init_weights)

        # Report model size
        n_params = sum(p.numel() for p in self.parameters())
        print(f"MiniGPT: {n_params:,} parameters")
        print(f"  vocab_size={vocab_size}, d_model={d_model}, n_heads={n_heads}")
        print(f"  n_layers={n_layers}, max_seq_len={max_seq_len}")

    def _init_weights(self, module):
        """Initialize weights using GPT-2 style initialization."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids, targets=None):
        """
        Forward pass.

        token_ids: (batch, seq_len) — integer token IDs
        targets: (batch, seq_len) — target token IDs for loss computation

        Returns:
            logits: (batch, seq_len, vocab_size) — prediction for each position
            loss: scalar — cross-entropy loss (only if targets provided)
        """
        B, T = token_ids.shape
        assert T <= self.max_seq_len, f"Sequence length {T} exceeds max {self.max_seq_len}"

        # Create position indices: [0, 1, 2, ..., T-1]
        positions = torch.arange(0, T, dtype=torch.long, device=token_ids.device)

        # Embed tokens and positions
        tok_emb = self.token_embedding(token_ids)    # (B, T, d_model)
        pos_emb = self.position_embedding(positions)  # (T, d_model)
        x = self.embedding_dropout(tok_emb + pos_emb)  # Combine

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final normalization
        x = self.final_norm(x)

        # Project to vocabulary
        logits = self.output_head(x)  # (B, T, vocab_size)

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            # Reshape for cross-entropy: (B*T, vocab_size) vs (B*T,)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, token_ids, max_new_tokens, temperature=1.0, top_k=None):
        """
        Generate text by predicting one token at a time.

        This is the inference loop:
        1. Forward pass to get logits for the next position
        2. Apply temperature scaling
        3. Sample from the distribution
        4. Append the sampled token
        5. Repeat

        Args:
            token_ids: (1, seq_len) — starting token IDs
            max_new_tokens: how many tokens to generate
            temperature: controls randomness (lower = more deterministic)
            top_k: if set, only sample from the top-k most likely tokens
        """
        for _ in range(max_new_tokens):
            # Crop to max_seq_len if needed (sliding window)
            context = token_ids[:, -self.max_seq_len:]

            # Forward pass
            logits, _ = self(context)

            # Get logits for the LAST position (next token prediction)
            logits = logits[:, -1, :]  # (B, vocab_size)

            # Apply temperature
            logits = logits / temperature

            # Optional: top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            # Convert to probabilities and sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # Append to sequence
            token_ids = torch.cat([token_ids, next_token], dim=1)

        return token_ids
