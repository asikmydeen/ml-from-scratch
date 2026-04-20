"""
Module 02, Step 01: Word Embeddings Introduction
==================================================

This script demonstrates:
1. Why one-hot encoding is bad for representing words
2. How dense embeddings solve this problem
3. How nn.Embedding works as a lookup table
4. Cosine similarity for measuring word relatedness

Key insight: Words are not isolated symbols — they have relationships.
Embeddings capture these relationships as geometry in vector space.
"""

import torch
import torch.nn as nn
import numpy as np


# ===================================================================
# 1. THE PROBLEM: One-Hot Encoding
# ===================================================================

print("=" * 60)
print("THE PROBLEM: One-Hot Encoding")
print("=" * 60)

# A small vocabulary for demonstration
vocab = ["cat", "dog", "fish", "bird", "car", "truck", "plane", "king", "queen", "prince"]
word_to_idx = {word: i for i, word in enumerate(vocab)}
vocab_size = len(vocab)

print(f"\nVocabulary: {vocab}")
print(f"Size: {vocab_size}")

# One-hot encoding: each word is a vector with a single 1
print(f"\nOne-hot vectors:")
one_hot_vectors = {}
for word in vocab:
    vec = np.zeros(vocab_size)
    vec[word_to_idx[word]] = 1.0
    one_hot_vectors[word] = vec
    print(f"  {word:6s} → {vec.astype(int)}")

# Problem 1: Every pair of words has zero similarity
print(f"\nCosine similarity between one-hot vectors:")
def cosine_similarity(a, b):
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

pairs = [("cat", "dog"), ("cat", "car"), ("king", "queen"), ("car", "truck")]
for w1, w2 in pairs:
    sim = cosine_similarity(one_hot_vectors[w1], one_hot_vectors[w2])
    print(f"  sim({w1:6s}, {w2:6s}) = {sim:.1f}")

print("\nEvery pair has similarity 0.0 — cat is as 'different' from dog as from car!")
print("One-hot encoding has NO notion of meaning or relatedness.")


# ===================================================================
# 2. THE SOLUTION: Dense Embeddings
# ===================================================================

print(f"\n{'=' * 60}")
print("THE SOLUTION: Dense Embeddings")
print("=" * 60)

# Instead of sparse one-hot vectors, use small dense vectors
# These would normally be LEARNED, but let's hand-craft some to demonstrate

embedding_dim = 4  # Just 4 dimensions for visibility
# We'll design vectors where similar words are close

hand_crafted = {
    # [animal, vehicle, royalty, size]  ← made-up dimensions
    "cat":    np.array([ 0.9, -0.8,  0.0,  0.3]),
    "dog":    np.array([ 0.8, -0.7,  0.0,  0.5]),
    "fish":   np.array([ 0.7, -0.9,  0.0,  0.1]),
    "bird":   np.array([ 0.8, -0.8,  0.0,  0.2]),
    "car":    np.array([-0.8,  0.9,  0.0,  0.4]),
    "truck":  np.array([-0.7,  0.8,  0.0,  0.8]),
    "plane":  np.array([-0.6,  0.7,  0.0,  0.9]),
    "king":   np.array([ 0.0,  0.0,  0.9,  0.8]),
    "queen":  np.array([ 0.0,  0.0,  0.8,  0.7]),
    "prince": np.array([ 0.0,  0.0,  0.7,  0.5]),
}

print(f"\nDense embeddings ({embedding_dim}D vectors):")
for word, vec in hand_crafted.items():
    print(f"  {word:6s} → {vec}")

print(f"\nCosine similarity between dense embeddings:")
for w1, w2 in pairs:
    sim = cosine_similarity(hand_crafted[w1], hand_crafted[w2])
    print(f"  sim({w1:6s}, {w2:6s}) = {sim:+.3f}")

additional_pairs = [("king", "prince"), ("cat", "plane"), ("car", "plane")]
for w1, w2 in additional_pairs:
    sim = cosine_similarity(hand_crafted[w1], hand_crafted[w2])
    print(f"  sim({w1:6s}, {w2:6s}) = {sim:+.3f}")

print("""
Now the vectors capture relationships:
  cat ≈ dog (both animals) → high similarity
  car ≈ truck (both vehicles) → high similarity
  king ≈ queen (both royalty) → high similarity
  cat ≠ car (animal vs vehicle) → low similarity
""")


# ===================================================================
# 3. nn.Embedding: The Lookup Table
# ===================================================================

print("=" * 60)
print("nn.Embedding: PyTorch's Embedding Layer")
print("=" * 60)

# nn.Embedding is just a learnable lookup table
# Shape: (vocab_size, embedding_dim)

embed = nn.Embedding(num_embeddings=vocab_size, embedding_dim=8)

print(f"\nEmbedding table shape: {embed.weight.shape}")
print(f"  {vocab_size} words x {8} dimensions = {vocab_size * 8} parameters")

# Look up a single word
idx = torch.tensor(word_to_idx["cat"])
cat_vector = embed(idx)
print(f"\nLooking up 'cat' (index {idx}):")
print(f"  Vector: {cat_vector.data}")

# Look up a sequence of words
sentence = ["the", "cat", "dog"]  # Pretend these are all in our vocab
# We'll use actual vocab indices
indices = torch.tensor([word_to_idx["cat"], word_to_idx["dog"], word_to_idx["king"]])
vectors = embed(indices)
print(f"\nLooking up ['cat', 'dog', 'king'] (indices {indices.tolist()}):")
print(f"  Output shape: {vectors.shape}  (3 words x 8 dimensions)")
for i, word in enumerate(["cat", "dog", "king"]):
    print(f"  {word}: {vectors[i].data.numpy()[:4]}...")

# How it actually works: equivalent to one-hot @ weight matrix
print(f"\n--- Under the hood ---")
print("nn.Embedding(idx) is equivalent to:")
print("  one_hot(idx) @ embedding_weight_matrix")
print("But MUCH faster — just a row lookup instead of a matrix multiply.")

one_hot = torch.zeros(vocab_size)
one_hot[word_to_idx["cat"]] = 1.0
manual_lookup = one_hot @ embed.weight  # Same result as embed(tensor(0))
embed_lookup = embed(torch.tensor(word_to_idx["cat"]))
print(f"\n  Manual (one-hot @ W): {manual_lookup.data[:4]}...")
print(f"  nn.Embedding:        {embed_lookup.data[:4]}...")
print(f"  Same result: {torch.allclose(manual_lookup, embed_lookup)}")


# ===================================================================
# 4. COSINE SIMILARITY IN PYTORCH
# ===================================================================

print(f"\n{'=' * 60}")
print("COSINE SIMILARITY IN PYTORCH")
print("=" * 60)

# PyTorch provides built-in cosine similarity
cos = nn.CosineSimilarity(dim=0)

# Using our hand-crafted embeddings
a = torch.tensor(hand_crafted["cat"], dtype=torch.float32)
b = torch.tensor(hand_crafted["dog"], dtype=torch.float32)
c = torch.tensor(hand_crafted["car"], dtype=torch.float32)

print(f"\ncos(cat, dog) = {cos(a, b).item():+.3f}  ← both animals, high similarity")
print(f"cos(cat, car) = {cos(a, c).item():+.3f}  ← animal vs vehicle, low similarity")
print(f"cos(dog, car) = {cos(b, c).item():+.3f}  ← animal vs vehicle, low similarity")

# Find most similar word to each word
print(f"\n--- Most Similar Words (hand-crafted embeddings) ---")
word_tensors = {w: torch.tensor(v, dtype=torch.float32) for w, v in hand_crafted.items()}

for target_word in ["cat", "car", "king"]:
    sims = []
    for other_word, other_vec in word_tensors.items():
        if other_word != target_word:
            sim = cos(word_tensors[target_word], other_vec).item()
            sims.append((other_word, sim))
    sims.sort(key=lambda x: x[1], reverse=True)
    top3 = sims[:3]
    print(f"  Most similar to '{target_word}': " +
          ", ".join(f"{w} ({s:+.3f})" for w, s in top3))


# ===================================================================
# 5. BATCH EMBEDDING (How it works in practice)
# ===================================================================

print(f"\n{'=' * 60}")
print("BATCH EMBEDDING (How transformers use it)")
print("=" * 60)

# In practice, we embed entire sequences at once
embed = nn.Embedding(num_embeddings=1000, embedding_dim=64)

# A batch of 4 sequences, each 10 tokens long
# (In a real model, these would be tokenized text)
batch = torch.randint(0, 1000, (4, 10))  # Random token indices
embedded = embed(batch)

print(f"\nInput:  batch of token indices, shape {batch.shape}")
print(f"  (4 sequences, each 10 tokens, values 0-999)")
print(f"\nOutput: batch of embeddings, shape {embedded.shape}")
print(f"  (4 sequences, each 10 tokens, each a 64-dim vector)")
print(f"\nThis is the FIRST operation in every transformer:")
print(f"  tokens → embedding lookup → dense vectors → attention → ...")

print(f"""
{'=' * 60}
SUMMARY
{'=' * 60}

One-hot encoding:
  - Huge vectors (vocab_size dimensions)
  - All words equally different (no similarity)
  - Not learnable

Dense embeddings:
  - Small vectors (64-768 dimensions)
  - Similar words get similar vectors
  - LEARNED during training

nn.Embedding:
  - A matrix of shape (vocab_size, embed_dim)
  - Each row = one word's vector
  - Lookup = row selection (fast!)
  - Gradients flow through it — the vectors are learned

Next: We need to tell the model WHERE in the sequence each word appears.
That's positional encoding (Step 02).
""")
