"""
Module 02, Step 07: BERT from Scratch
======================================

BERT = Bidirectional Encoder Representations from Transformers

The OTHER half of the transformer story. GPT reads left-to-right (decoder).
BERT reads EVERYTHING at once (encoder). This makes it better at understanding.

We build:
1. BERT embeddings (token + position + segment)
2. Bidirectional self-attention (no causal mask!)
3. Full BERT model with MLM head
4. Training on masked language modeling
5. Side-by-side comparison with GPT attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random

# ============================================================
# Part 1: BERT Embeddings
# ============================================================
print("=" * 60)
print("PART 1: BERT Embeddings")
print("=" * 60)

class BertEmbeddings(nn.Module):
    """
    BERT uses THREE embeddings added together:
    1. Token embedding:    what word is this?
    2. Position embedding: where in the sequence?
    3. Segment embedding:  sentence A or sentence B?
    """

    def __init__(self, vocab_size, hidden_size, max_seq_len, num_segments=2):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_size)
        self.segment_embedding = nn.Embedding(num_segments, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, token_ids, segment_ids):
        seq_len = token_ids.size(1)
        position_ids = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)

        # Add all three embeddings together
        embeddings = (
            self.token_embedding(token_ids)
            + self.position_embedding(position_ids)
            + self.segment_embedding(segment_ids)
        )
        return self.dropout(self.layer_norm(embeddings))


# Demo
VOCAB_SIZE = 100
HIDDEN_SIZE = 128
MAX_SEQ_LEN = 64
BATCH_SIZE = 2
SEQ_LEN = 10

emb = BertEmbeddings(VOCAB_SIZE, HIDDEN_SIZE, MAX_SEQ_LEN)
dummy_tokens = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))
dummy_segments = torch.zeros(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
dummy_segments[:, 6:] = 1  # tokens 6+ are sentence B

out = emb(dummy_tokens, dummy_segments)
print(f"  Token IDs shape:    {dummy_tokens.shape}")
print(f"  Segment IDs:        {dummy_segments[0].tolist()}")
print(f"  Embedding output:   {out.shape}")
print(f"  (batch={BATCH_SIZE}, seq_len={SEQ_LEN}, hidden={HIDDEN_SIZE})")


# ============================================================
# Part 2: Bidirectional Self-Attention (THE Key Difference)
# ============================================================
print("\n" + "=" * 60)
print("PART 2: Bidirectional Self-Attention")
print("=" * 60)

class BertSelfAttention(nn.Module):
    """
    Multi-head self-attention WITHOUT causal mask.

    This is THE difference from GPT:
    - GPT: applies a triangular mask so each token only sees PREVIOUS tokens
    - BERT: NO mask — every token sees EVERY other token
    """

    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        assert hidden_size % num_heads == 0

        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        B, T, C = x.shape

        # Project to Q, K, V and reshape for multi-head
        q = self.query(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention scores
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # NO CAUSAL MASK! This is BERT's superpower.
        # Every token attends to every other token.

        weights = F.softmax(scores, dim=-1)

        # Apply attention
        out = (weights @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out), weights


# Demo: show attention is bidirectional
attn = BertSelfAttention(HIDDEN_SIZE, num_heads=4)
attn_out, weights = attn(out)
print(f"\n  Attention output shape: {attn_out.shape}")
print(f"  Attention weights shape: {weights.shape}")
print(f"  (batch, heads, seq_len, seq_len)")

# Show that token 0 attends to ALL tokens (including future ones)
w = weights[0, 0, 0].detach()  # first batch, first head, first token
print(f"\n  Token 0 attends to all {SEQ_LEN} positions:")
print(f"  Weights: {[f'{x:.3f}' for x in w.tolist()]}")
print(f"  Sum: {w.sum():.4f} (should be 1.0)")
print(f"\n  KEY: Token 0 sees tokens at positions 1,2,3...{SEQ_LEN-1}")
print(f"  In GPT, token 0 would ONLY see itself!")


# ============================================================
# Part 3: BERT Transformer Block
# ============================================================
print("\n" + "=" * 60)
print("PART 3: BERT Transformer Block")
print("=" * 60)

class BertBlock(nn.Module):
    """One BERT transformer block: attention + FFN with residuals and LayerNorm."""

    def __init__(self, hidden_size, num_heads, ff_size):
        super().__init__()
        self.attention = BertSelfAttention(hidden_size, num_heads)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, ff_size),
            nn.GELU(),  # BERT uses GELU, not ReLU
            nn.Linear(ff_size, hidden_size),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        # Self-attention with residual
        attn_out, _ = self.attention(x)
        x = self.norm1(x + attn_out)

        # FFN with residual
        x = self.norm2(x + self.ffn(x))
        return x


block = BertBlock(HIDDEN_SIZE, num_heads=4, ff_size=HIDDEN_SIZE * 4)
block_out = block(out)
print(f"  Block input:  {out.shape}")
print(f"  Block output: {block_out.shape}")
print(f"  (Same shape — transformer blocks preserve dimensions)")


# ============================================================
# Part 4: Full BERT Model
# ============================================================
print("\n" + "=" * 60)
print("PART 4: Full BERT Model")
print("=" * 60)

class BertModel(nn.Module):
    """
    Full BERT model:
    - Embeddings (token + position + segment)
    - N transformer blocks
    - [CLS] pooler for classification tasks
    """

    def __init__(self, vocab_size, hidden_size, num_layers, num_heads, ff_size, max_seq_len):
        super().__init__()
        self.embeddings = BertEmbeddings(vocab_size, hidden_size, max_seq_len)
        self.blocks = nn.ModuleList([
            BertBlock(hidden_size, num_heads, ff_size)
            for _ in range(num_layers)
        ])
        # Pooler: takes [CLS] token and projects it
        self.pooler = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )

    def forward(self, token_ids, segment_ids):
        x = self.embeddings(token_ids, segment_ids)
        for block in self.blocks:
            x = block(x)

        # x[:, 0] = hidden state of [CLS] token (position 0)
        cls_output = self.pooler(x[:, 0])
        return x, cls_output  # full sequence + pooled [CLS]


# Our tiny BERT
NUM_LAYERS = 2
NUM_HEADS = 4
FF_SIZE = HIDDEN_SIZE * 4

bert = BertModel(VOCAB_SIZE, HIDDEN_SIZE, NUM_LAYERS, NUM_HEADS, FF_SIZE, MAX_SEQ_LEN)
param_count = sum(p.numel() for p in bert.parameters())

sequence_out, pooled_out = bert(dummy_tokens, dummy_segments)
print(f"  Model parameters: {param_count:,}")
print(f"  Sequence output:  {sequence_out.shape}  (hidden state for every token)")
print(f"  Pooled output:    {pooled_out.shape}  ([CLS] token for classification)")
print(f"\n  Real BERT-base: 110,000,000 params")
print(f"  Our tiny BERT:  {param_count:,} params")


# ============================================================
# Part 5: MLM Head — Predict Masked Tokens
# ============================================================
print("\n" + "=" * 60)
print("PART 5: Masked Language Modeling Head")
print("=" * 60)

class MLMHead(nn.Module):
    """Predict the original token from its hidden state."""

    def __init__(self, hidden_size, vocab_size):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.decoder = nn.Linear(hidden_size, vocab_size)

    def forward(self, hidden_states):
        x = F.gelu(self.dense(hidden_states))
        x = self.layer_norm(x)
        return self.decoder(x)  # logits over vocabulary


class BertForMLM(nn.Module):
    """BERT with MLM head for pre-training."""

    def __init__(self, vocab_size, hidden_size, num_layers, num_heads, ff_size, max_seq_len):
        super().__init__()
        self.bert = BertModel(vocab_size, hidden_size, num_layers, num_heads, ff_size, max_seq_len)
        self.mlm_head = MLMHead(hidden_size, vocab_size)

    def forward(self, token_ids, segment_ids, masked_positions=None):
        sequence_out, pooled_out = self.bert(token_ids, segment_ids)

        if masked_positions is not None:
            # Only predict at masked positions (efficient)
            masked_hidden = sequence_out[
                torch.arange(token_ids.size(0)).unsqueeze(1),
                masked_positions,
            ]
            logits = self.mlm_head(masked_hidden)
        else:
            logits = self.mlm_head(sequence_out)

        return logits, pooled_out


print("  BertForMLM created: BERT + MLM prediction head")


# ============================================================
# Part 6: Masking Strategy (80/10/10 Rule)
# ============================================================
print("\n" + "=" * 60)
print("PART 6: Masking Strategy — The 80/10/10 Rule")
print("=" * 60)

MASK_TOKEN = 4   # [MASK] token ID
CLS_TOKEN = 1    # [CLS] token ID
SEP_TOKEN = 2    # [SEP] token ID
PAD_TOKEN = 0    # [PAD] token ID
SPECIAL_TOKENS = {MASK_TOKEN, CLS_TOKEN, SEP_TOKEN, PAD_TOKEN}

def apply_mlm_masking(token_ids, mask_prob=0.15):
    """
    Apply BERT's masking strategy:
    - Select 15% of tokens (not special tokens)
    - Of those: 80% become [MASK], 10% become random token, 10% stay same
    """
    masked_ids = token_ids.clone()
    labels = torch.full_like(token_ids, -100)  # -100 = ignore in loss
    mask_positions = []

    for i in range(token_ids.size(0)):  # batch
        positions = []
        for j in range(token_ids.size(1)):  # sequence
            if token_ids[i, j].item() in SPECIAL_TOKENS:
                continue
            if random.random() < mask_prob:
                positions.append(j)
                labels[i, j] = token_ids[i, j]  # remember original

                r = random.random()
                if r < 0.8:
                    masked_ids[i, j] = MASK_TOKEN     # 80%: [MASK]
                elif r < 0.9:
                    masked_ids[i, j] = random.randint(5, VOCAB_SIZE - 1)  # 10%: random
                # else: 10% keep original (do nothing)
        mask_positions.append(positions)

    return masked_ids, labels, mask_positions


# Demo
demo_tokens = torch.tensor([[CLS_TOKEN, 15, 28, 42, 55, 63, 77, 88, SEP_TOKEN, PAD_TOKEN]])
print(f"  Original:  {demo_tokens[0].tolist()}")
masked, labels, positions = apply_mlm_masking(demo_tokens, mask_prob=0.5)  # high prob for demo
print(f"  Masked:    {masked[0].tolist()}")
print(f"  Labels:    {labels[0].tolist()}")
print(f"  (4 = [MASK], -100 = not masked, other = original token ID)")


# ============================================================
# Part 7: Training Demo
# ============================================================
print("\n" + "=" * 60)
print("PART 7: Training on Masked Language Modeling")
print("=" * 60)

# Create a tiny vocabulary
words = ["[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]",
         "the", "cat", "sat", "on", "mat", "dog", "ran", "in",
         "park", "big", "small", "red", "blue", "happy", "sun",
         "rain", "bird", "fish", "tree", "house", "car", "book",
         "read", "ate", "slept", "jumped", "over", "under", "near",
         "a", "is", "was", "and", "with", "for", "from", "to"]
word2id = {w: i for i, w in enumerate(words)}
TINY_VOCAB = len(words)

# Create toy training data: simple sentences
sentences = [
    "the cat sat on the mat",
    "the dog ran in the park",
    "a big cat sat on a mat",
    "the small dog ran in a park",
    "the red bird sat on a tree",
    "a happy dog jumped over the cat",
    "the blue car is near the house",
    "the cat slept under the tree",
    "a big bird sat on the house",
    "the small fish is in the park",
]

def encode_sentence(sentence):
    tokens = [CLS_TOKEN] + [word2id.get(w, 3) for w in sentence.split()] + [SEP_TOKEN]
    return tokens

# Pad to same length
encoded = [encode_sentence(s) for s in sentences]
max_len = max(len(s) for s in encoded)
padded = [s + [PAD_TOKEN] * (max_len - len(s)) for s in encoded]
train_data = torch.tensor(padded)

print(f"  Vocabulary size: {TINY_VOCAB}")
print(f"  Training sentences: {len(sentences)}")
print(f"  Sequence length: {max_len}")
print(f"\n  Example: '{sentences[0]}'")
print(f"  Encoded: {padded[0]}")

# Create model and train
model = BertForMLM(TINY_VOCAB, HIDDEN_SIZE, NUM_LAYERS, NUM_HEADS, FF_SIZE, MAX_SEQ_LEN)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

print(f"\n  Training for 50 steps...")
print(f"  {'Step':>6}  {'Loss':>8}")
print(f"  {'-'*20}")

for step in range(50):
    # Random batch
    idx = torch.randint(0, len(train_data), (4,))
    batch = train_data[idx]
    segments = torch.zeros_like(batch)

    # Apply masking
    masked_batch, labels, _ = apply_mlm_masking(batch, mask_prob=0.15)

    # Forward pass: predict ALL positions, use labels to select loss
    logits, _ = model(masked_batch, segments)
    loss = F.cross_entropy(logits.view(-1, TINY_VOCAB), labels.view(-1), ignore_index=-100)

    # Backward and update
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 10 == 0 or step == 49:
        print(f"  {step:6d}  {loss.item():8.4f}")

print(f"\n  Loss decreased — BERT is learning to predict masked words!")


# ============================================================
# Part 8: BERT vs GPT — Side by Side
# ============================================================
print("\n" + "=" * 60)
print("PART 8: BERT vs GPT — The ONE Difference")
print("=" * 60)

print("""
  The ONLY difference between BERT and GPT attention is the MASK.

  Given input: "The cat sat on mat"

  BERT attention (what each token can see):
  =========================================
       The  cat  sat   on  mat
  The [ 1    1    1    1    1 ]  <- sees EVERYTHING
  cat [ 1    1    1    1    1 ]  <- sees EVERYTHING
  sat [ 1    1    1    1    1 ]  <- sees EVERYTHING
  on  [ 1    1    1    1    1 ]  <- sees EVERYTHING
  mat [ 1    1    1    1    1 ]  <- sees EVERYTHING

  GPT attention (causal mask):
  ============================
       The  cat  sat   on  mat
  The [ 1    0    0    0    0 ]  <- sees only itself
  cat [ 1    1    0    0    0 ]  <- sees The, cat
  sat [ 1    1    1    0    0 ]  <- sees The, cat, sat
  on  [ 1    1    1    1    0 ]  <- sees The, cat, sat, on
  mat [ 1    1    1    1    1 ]  <- sees everything (last token)
""")

# Show it in code
print("  In code, the difference is literally ONE line:")
print()
print("  # GPT: mask future tokens")
print("  mask = torch.triu(torch.ones(T, T), diagonal=1).bool()")
print("  scores = scores.masked_fill(mask, float('-inf'))")
print()
print("  # BERT: no mask at all!")
print("  # (just don't add the two lines above)")

# Demonstrate with actual tensors
T = 5
print(f"\n  Actual attention scores for sequence of {T} tokens:")

# Random Q, K for demo
torch.manual_seed(42)
q = torch.randn(1, T, 32)
k = torch.randn(1, T, 32)
scores = (q @ k.transpose(-2, -1)) / math.sqrt(32)

# BERT: no mask
bert_weights = F.softmax(scores, dim=-1)
print(f"\n  BERT weights (token 0 attending to all):")
print(f"  {[f'{x:.3f}' for x in bert_weights[0, 0].tolist()]}")

# GPT: causal mask
causal_mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
gpt_scores = scores.masked_fill(causal_mask.unsqueeze(0), float('-inf'))
gpt_weights = F.softmax(gpt_scores, dim=-1)
print(f"\n  GPT weights (token 0 attending, masked):")
print(f"  {[f'{x:.3f}' for x in gpt_weights[0, 0].tolist()]}")
print(f"  Token 0 puts ALL weight on itself — can't see future tokens!")


print("""

KEY TAKEAWAYS:
=============
1. BERT is an ENCODER — it sees all tokens bidirectionally
2. GPT is a DECODER — it sees only previous tokens (causal mask)
3. The ONLY code difference: whether you apply a causal mask
4. BERT trains with Masked Language Modeling (predict hidden words)
5. BERT uses three embeddings: token + position + segment
6. The [CLS] token's hidden state is used for classification tasks
7. BERT is better at understanding, GPT is better at generating
8. Together they represent the two fundamental transformer paradigms

WHAT'S NEXT:
- Use pre-trained BERT from HuggingFace (Module 04)
- Fine-tune BERT for specific tasks (Module 05)
- Compare with modern alternatives: RoBERTa, DeBERTa (better BERT variants)
""")
