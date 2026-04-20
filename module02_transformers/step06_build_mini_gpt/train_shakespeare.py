"""
Module 02, Step 06: Train Mini GPT on Shakespeare
====================================================

Downloads tiny-shakespeare (~1MB of Shakespeare text), trains our
mini GPT model, and generates text at intervals.

Watch the model go from random characters to recognizable English!

Usage:
    python train_shakespeare.py

Training takes 5-15 minutes on CPU, 1-3 minutes on GPU.
"""

import torch
import os
import urllib.request
import time
from mini_gpt import MiniGPT


# ===================================================================
# 1. DATA: Download and prepare Shakespeare
# ===================================================================

def download_shakespeare(data_dir="."):
    """Download the tiny-shakespeare dataset (~1MB)."""
    filepath = os.path.join(data_dir, "tiny_shakespeare.txt")
    if not os.path.exists(filepath):
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        print(f"Downloading tiny-shakespeare...")
        urllib.request.urlretrieve(url, filepath)
        print(f"  Saved to {filepath}")
    return filepath


class CharTokenizer:
    """
    Character-level tokenizer: each unique character is a token.

    This is the simplest possible tokenization:
        "Hello" → [20, 33, 44, 44, 51]

    Real models use subword tokenizers (BPE, WordPiece) that
    handle larger vocabularies more efficiently. We'll cover
    those in Module 03.
    """

    def __init__(self, text):
        # Build vocabulary from all unique characters in the text
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        self.char_to_idx = {ch: i for i, ch in enumerate(self.chars)}
        self.idx_to_char = {i: ch for ch, i in self.char_to_idx.items()}

    def encode(self, text):
        """Convert string to list of token IDs."""
        return [self.char_to_idx[ch] for ch in text]

    def decode(self, token_ids):
        """Convert list of token IDs back to string."""
        return ''.join(self.idx_to_char[i] for i in token_ids)


# ===================================================================
# 2. TRAINING
# ===================================================================

def get_batch(data, batch_size, block_size, device):
    """
    Get a random batch of training examples.

    For each example:
        x = data[i : i + block_size]         (input)
        y = data[i + 1 : i + block_size + 1] (target — shifted by 1)

    This is next-token prediction: for each position in x,
    the target is the next character.
    """
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def train():
    print("=" * 60)
    print("TRAINING MINI GPT ON SHAKESPEARE")
    print("=" * 60)

    # ----- Configuration -----
    # Model
    d_model = 128       # Embedding dimension
    n_heads = 4         # Attention heads
    n_layers = 4        # Transformer blocks
    block_size = 256    # Max sequence length (context window)
    dropout = 0.1

    # Training
    batch_size = 32
    max_steps = 5000
    learning_rate = 3e-4    # Standard for transformer training
    log_interval = 500      # Print loss every N steps
    generate_interval = 1000  # Generate sample every N steps
    eval_steps = 200        # Steps to evaluate loss

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    # ----- Load data -----
    filepath = download_shakespeare()
    with open(filepath, 'r') as f:
        text = f.read()

    print(f"\nDataset: {len(text):,} characters")
    print(f"First 200 chars:\n{text[:200]}\n...")

    # Tokenize
    tokenizer = CharTokenizer(text)
    print(f"\nVocabulary: {tokenizer.vocab_size} unique characters")
    print(f"Characters: {''.join(tokenizer.chars)}")

    # Encode entire text
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    # Split into train (90%) and validation (10%)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    print(f"\nTrain: {len(train_data):,} tokens")
    print(f"Val:   {len(val_data):,} tokens")

    # ----- Create model -----
    print(f"\n--- Creating model ---")
    model = MiniGPT(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        max_seq_len=block_size,
        dropout=dropout,
    ).to(device)

    # Optimizer: AdamW (Adam with proper weight decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # ----- Generate before training (should be random garbage) -----
    print(f"\n--- Sample BEFORE training (random weights) ---")
    model.train(False)
    prompt = torch.zeros((1, 1), dtype=torch.long, device=device)  # Start with token 0
    generated = model.generate(prompt, max_new_tokens=200, temperature=1.0)
    print(tokenizer.decode(generated[0].tolist()))
    print("---")

    # ----- Training loop -----
    print(f"\n{'=' * 60}")
    print(f"TRAINING ({max_steps} steps)")
    print(f"{'=' * 60}")

    model.train()
    start_time = time.time()

    for step in range(max_steps):
        # Get a batch
        xb, yb = get_batch(train_data, batch_size, block_size, device)

        # Forward pass
        logits, loss = model(xb, targets=yb)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping (prevents exploding gradients)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()

        # Log progress
        if step % log_interval == 0 or step == max_steps - 1:
            # Estimate validation loss
            model.train(False)
            val_losses = []
            for _ in range(eval_steps):
                xv, yv = get_batch(val_data, batch_size, block_size, device)
                _, val_loss = model(xv, targets=yv)
                val_losses.append(val_loss.item())
            avg_val_loss = sum(val_losses) / len(val_losses)
            model.train()

            elapsed = time.time() - start_time
            print(f"Step {step:5d}/{max_steps} | "
                  f"train_loss: {loss.item():.4f} | "
                  f"val_loss: {avg_val_loss:.4f} | "
                  f"time: {elapsed:.1f}s")

        # Generate sample
        if step > 0 and step % generate_interval == 0:
            model.train(False)
            prompt = torch.zeros((1, 1), dtype=torch.long, device=device)
            generated = model.generate(prompt, max_new_tokens=200, temperature=0.8)
            print(f"\n--- Sample at step {step} ---")
            print(tokenizer.decode(generated[0].tolist()))
            print("---\n")
            model.train()

    total_time = time.time() - start_time

    # ----- Final generation -----
    print(f"\n{'=' * 60}")
    print(f"TRAINING COMPLETE ({total_time:.1f}s)")
    print(f"{'=' * 60}")

    model.train(False)

    # Generate with different temperatures
    for temp in [0.3, 0.8, 1.2]:
        print(f"\n--- Generated text (temperature={temp}) ---")
        prompt = torch.zeros((1, 1), dtype=torch.long, device=device)
        generated = model.generate(prompt, max_new_tokens=300, temperature=temp)
        print(tokenizer.decode(generated[0].tolist()))

    # Generate from a specific prompt
    print(f"\n--- Generated from prompt 'KING:' ---")
    prompt_text = "KING:"
    prompt_ids = tokenizer.encode(prompt_text)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = model.generate(prompt_tensor, max_new_tokens=200, temperature=0.8)
    print(tokenizer.decode(generated[0].tolist()))

    print(f"""
{'=' * 60}
WHAT WE BUILT
{'=' * 60}

A complete GPT-style language model:
  - Character-level tokenization ({tokenizer.vocab_size} tokens)
  - Token + position embeddings
  - {n_layers} transformer blocks (attention + FFN + residuals + norms)
  - Next-token prediction training objective
  - Temperature-controlled text generation

Total parameters: {sum(p.numel() for p in model.parameters()):,}
Training time: {total_time:.1f}s
Device: {device}

This is the EXACT architecture of GPT-2, GPT-3, GPT-4, Claude, Llama.
The only difference is scale:
  Our model:  ~800K parameters, 4 layers, character-level
  GPT-2:      117M parameters, 12 layers, BPE tokenizer
  GPT-4:      ~1.8T parameters, ~120 layers, advanced tokenizer

Same architecture. Same training. Different scale.

MODULE 02 COMPLETE.
Next: Module 03 — Training at Scale (tokenization, optimizers, mixed precision, etc.)
""")


if __name__ == "__main__":
    torch.manual_seed(42)
    train()
