"""
Module 02, Step 01: Training Word Embeddings (Skip-gram)
=========================================================

We train word embeddings from scratch using the skip-gram approach:
  Given a center word, predict its context words.

The key insight: if "cat" and "dog" appear in similar contexts
("the ___ sat on the mat"), their embeddings will become similar.

This is a simplified version of Word2Vec (Mikolov et al., 2013).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import Counter
import random


# ===================================================================
# 1. CORPUS AND VOCABULARY
# ===================================================================

print("=" * 60)
print("TRAINING WORD EMBEDDINGS FROM SCRATCH")
print("=" * 60)

# A small corpus — in practice you'd use millions of sentences
# We repeat similar patterns to give the model enough signal
corpus = """
the king sat on the throne and ruled the kingdom
the queen sat on the throne beside the king
the prince wanted to become the king one day
the princess was the daughter of the king and queen
a man walked down the street with his dog
a woman walked down the road with her cat
the boy played with his dog in the park
the girl played with her cat in the garden
the dog chased the cat around the house
the cat climbed the tree to escape the dog
a man and a woman walked to the store
the king and queen lived in a big castle
the prince and princess played in the garden
the boy and girl went to the park together
the man drove his car down the road
the woman drove her truck to the store
the car and truck were parked on the street
a dog is a loyal animal and a good friend
a cat is an independent animal and a quiet pet
the bird flew over the tree in the park
fish swim in the water near the river
the king wore a golden crown on his head
the queen wore a silver crown on her head
the man ate food at the table in the house
the woman ate food at the table in the kitchen
""".strip()

# Tokenize (simple whitespace split)
words = corpus.lower().split()
print(f"\nCorpus: {len(words)} total words")

# Build vocabulary
word_counts = Counter(words)
# Keep words that appear at least 2 times
vocab = sorted([w for w, c in word_counts.items() if c >= 2])
vocab_size = len(vocab)

word_to_idx = {w: i for i, w in enumerate(vocab)}
idx_to_word = {i: w for w, i in word_to_idx.items()}

print(f"Vocabulary size: {vocab_size}")
print(f"Most common: {word_counts.most_common(10)}")


# ===================================================================
# 2. GENERATE SKIP-GRAM TRAINING PAIRS
# ===================================================================

def generate_skipgram_pairs(words, word_to_idx, window_size=2):
    """
    Skip-gram: for each word, create (center, context) pairs.

    Example with window_size=2:
        "the king sat on the throne"
        For center word "sat" (index 2):
            context words: "the"(0), "king"(1), "on"(3), "the"(4)
            pairs: (sat, the), (sat, king), (sat, on), (sat, the)

    This teaches the model: "sat" often appears near "king", "throne", etc.
    """
    pairs = []
    for i, word in enumerate(words):
        if word not in word_to_idx:
            continue
        center_idx = word_to_idx[word]

        # Look at words within the window
        for j in range(max(0, i - window_size), min(len(words), i + window_size + 1)):
            if i == j:
                continue  # Skip the center word itself
            context_word = words[j]
            if context_word not in word_to_idx:
                continue
            context_idx = word_to_idx[context_word]
            pairs.append((center_idx, context_idx))

    return pairs


window_size = 2
pairs = generate_skipgram_pairs(words, word_to_idx, window_size=window_size)
print(f"\nSkip-gram pairs generated: {len(pairs)} (window={window_size})")

# Show some examples
print(f"\nSample pairs (center → context):")
for i in range(min(10, len(pairs))):
    center, context = pairs[i]
    print(f"  {idx_to_word[center]:10s} → {idx_to_word[context]}")


# ===================================================================
# 3. SKIP-GRAM MODEL
# ===================================================================

class SkipGram(nn.Module):
    """
    Skip-gram model: given center word, predict context word.

    Architecture:
        center_word_idx → embedding lookup → hidden vector
        hidden vector → output projection → logits over vocabulary
        softmax(logits) → probability of each word being the context

    The embedding vectors ARE the word embeddings we want to learn.
    """

    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        # The embedding table — this is what we're training
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)
        # Output projection: map embedding to vocabulary-size logits
        self.output = nn.Linear(embedding_dim, vocab_size)

    def forward(self, center_idx):
        # Look up the center word's embedding
        embedded = self.embeddings(center_idx)  # (batch, embed_dim)
        # Project to vocabulary size
        logits = self.output(embedded)           # (batch, vocab_size)
        return logits

    def get_embedding(self, word_idx):
        """Get the learned embedding for a word."""
        return self.embeddings.weight[word_idx].detach()


# ===================================================================
# 4. TRAINING
# ===================================================================

embedding_dim = 32  # Small for this demo, real models use 128-768
model = SkipGram(vocab_size, embedding_dim)
optimizer = optim.Adam(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

print(f"\n--- Training Skip-gram Model ---")
print(f"Embedding dim: {embedding_dim}")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Convert pairs to tensors
centers = torch.tensor([p[0] for p in pairs], dtype=torch.long)
contexts = torch.tensor([p[1] for p in pairs], dtype=torch.long)

# Training loop
n_epochs = 100
batch_size = 256

print(f"\n{'Epoch':>5} | {'Loss':>8}")
print("-" * 20)

for epoch in range(n_epochs):
    # Shuffle pairs each epoch
    perm = torch.randperm(len(pairs))
    centers_shuffled = centers[perm]
    contexts_shuffled = contexts[perm]

    epoch_loss = 0.0
    n_batches = 0

    for i in range(0, len(pairs), batch_size):
        batch_centers = centers_shuffled[i:i+batch_size]
        batch_contexts = contexts_shuffled[i:i+batch_size]

        # Forward pass: predict context word from center word
        logits = model(batch_centers)
        loss = criterion(logits, batch_contexts)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        n_batches += 1

    if epoch % 10 == 0 or epoch == n_epochs - 1:
        avg_loss = epoch_loss / n_batches
        print(f"{epoch:5d} | {avg_loss:8.4f}")


# ===================================================================
# 5. EXPLORE LEARNED EMBEDDINGS
# ===================================================================

print(f"\n{'=' * 60}")
print("EXPLORING LEARNED EMBEDDINGS")
print("=" * 60)

def find_similar(word, top_k=5):
    """Find the most similar words to the given word using cosine similarity."""
    if word not in word_to_idx:
        print(f"  '{word}' not in vocabulary")
        return []

    word_vec = model.get_embedding(word_to_idx[word])
    similarities = []

    for other_word, other_idx in word_to_idx.items():
        if other_word == word:
            continue
        other_vec = model.get_embedding(other_idx)
        # Cosine similarity
        cos_sim = torch.dot(word_vec, other_vec) / (
            torch.norm(word_vec) * torch.norm(other_vec)
        )
        similarities.append((other_word, cos_sim.item()))

    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]


# Find similar words for key terms
test_words = ["king", "cat", "man", "dog", "car"]
for word in test_words:
    if word in word_to_idx:
        similar = find_similar(word, top_k=5)
        similar_str = ", ".join(f"{w} ({s:+.3f})" for w, s in similar)
        print(f"\n  Most similar to '{word}': {similar_str}")


# ===================================================================
# 6. VECTOR ARITHMETIC
# ===================================================================

print(f"\n{'=' * 60}")
print("VECTOR ARITHMETIC")
print("=" * 60)

def analogy(a, b, c):
    """
    Compute: a - b + c = ?
    Example: king - man + woman = ?  (hopefully ≈ queen)
    """
    if not all(w in word_to_idx for w in [a, b, c]):
        missing = [w for w in [a, b, c] if w not in word_to_idx]
        print(f"  Words not in vocab: {missing}")
        return

    vec_a = model.get_embedding(word_to_idx[a])
    vec_b = model.get_embedding(word_to_idx[b])
    vec_c = model.get_embedding(word_to_idx[c])

    # The famous equation: a - b + c ≈ ?
    target_vec = vec_a - vec_b + vec_c

    # Find closest word to the target vector
    best_word = None
    best_sim = -1
    exclude = {a, b, c}

    for word, idx in word_to_idx.items():
        if word in exclude:
            continue
        word_vec = model.get_embedding(idx)
        cos_sim = torch.dot(target_vec, word_vec) / (
            torch.norm(target_vec) * torch.norm(word_vec)
        )
        if cos_sim.item() > best_sim:
            best_sim = cos_sim.item()
            best_word = word

    print(f"  {a} - {b} + {c} = {best_word} (similarity: {best_sim:.3f})")

# Try some analogies
# Note: with a small corpus, these may not be perfect
print("\nWord analogies (a - b + c = ?):")
analogy("king", "man", "woman")  # Hoping for "queen"
analogy("queen", "woman", "man")  # Hoping for "king"
analogy("dog", "boy", "girl")    # Hoping for "cat"


# ===================================================================
# 7. SIMILARITY MATRIX
# ===================================================================

print(f"\n{'=' * 60}")
print("WORD SIMILARITY MATRIX")
print("=" * 60)

# Show a similarity matrix for selected words
selected = ["king", "queen", "prince", "man", "woman", "dog", "cat", "car"]
selected = [w for w in selected if w in word_to_idx]  # Filter to vocab words

# Compute pairwise similarities
print(f"\n{'':10s}", end="")
for w in selected:
    print(f"{w:>8s}", end="")
print()

for w1 in selected:
    print(f"{w1:10s}", end="")
    vec1 = model.get_embedding(word_to_idx[w1])
    for w2 in selected:
        vec2 = model.get_embedding(word_to_idx[w2])
        sim = torch.dot(vec1, vec2) / (torch.norm(vec1) * torch.norm(vec2))
        print(f"{sim.item():8.3f}", end="")
    print()

print("""
OBSERVATIONS:
============
Look for clusters in the similarity matrix:
- Animals (cat, dog) should be similar to each other
- Royalty (king, queen, prince) should be similar to each other
- Vehicles (car, truck) should be similar to each other

With a small corpus, results are approximate. Real Word2Vec trained on
billions of words produces remarkably precise embeddings.

KEY INSIGHT:
===========
The model was NEVER told that "king" and "queen" are related.
It learned this PURELY from seeing them in similar contexts:
  "the king sat on the throne"
  "the queen sat on the throne"
→ king and queen must be similar (they appear in the same contexts)

This is the distributional hypothesis: meaning comes from context.
All modern language models build on this foundation.

Next: Positional encoding — telling the model WHERE each word is.
""")
