# Step 01: Word Embeddings

## Prerequisites
- Module 01 complete (especially: tensors, matrix operations, PyTorch basics)
- Basic understanding of what a neural network learns (weights as parameters)

## The Big Idea

Computers work with numbers, not words. To use language in a neural network, we need a way to convert words into numbers. The naive approach -- assigning each word an arbitrary integer (cat=1, dog=2, fish=3) -- is terrible because it implies false relationships (is dog "between" cat and fish?). One-hot encoding fixes that but creates enormous sparse vectors with no concept of similarity.

**Word embeddings** solve this elegantly: each word is represented by a small, dense vector of real numbers (typically 64-768 dimensions). These vectors are **learned** -- the network discovers that "king" and "queen" should have similar vectors, that "cat" and "dog" are close but "cat" and "airplane" are far apart. The meaning of a word is captured by its position in this high-dimensional space.

This is the foundation of all modern NLP. Every transformer, every language model, every chatbot starts by converting words (or tokens) into embedding vectors. Understanding embeddings is understanding how machines "see" language.

## Key Concepts

### 1. The Problem with One-Hot Encoding

With a vocabulary of 50,000 words:

```
"cat"   → [0, 0, ..., 1, ..., 0, 0]   50,000 dimensions, one 1
"dog"   → [0, 0, ..., 0, 1, ..., 0, 0]   50,000 dimensions, one 1
"fish"  → [0, 0, ..., 0, ..., 1, 0, 0]   50,000 dimensions, one 1
```

Problems:
- **Huge**: each word needs a 50,000-element vector
- **Sparse**: 49,999 zeros and one 1
- **No similarity**: dot product of any two one-hot vectors is 0 (orthogonal)
- "cat" is just as different from "dog" as from "quantum_mechanics"

### 2. Dense Embeddings

Instead, represent each word with a small, dense vector:

```
"cat"   → [0.2, -0.4, 0.7, 0.1, ...]    ~128 dimensions
"dog"   → [0.3, -0.3, 0.6, 0.2, ...]    similar to cat!
"fish"  → [0.1, -0.5, 0.4, 0.0, ...]    somewhat similar
"car"   → [-0.8, 0.2, -0.1, 0.9, ...]   very different from animals
```

Properties:
- **Compact**: 128 numbers vs 50,000
- **Dense**: every element is meaningful
- **Similarity**: similar words have similar vectors (close in space)
- **Learned**: the network discovers these representations during training

### 3. The Embedding Table (Lookup Matrix)

An embedding is just a big matrix:

```
Vocabulary size: V = 50,000
Embedding dimension: D = 128

Embedding table E: shape (V, D) = (50,000, 128)

Row 0:    [0.02, -0.14, ...]   → vector for word 0
Row 1:    [0.31, 0.05, ...]    → vector for word 1
Row 2:    [-0.08, 0.72, ...]   → vector for word 2
...
Row 49999: [0.44, -0.22, ...]  → vector for word 49999
```

Looking up a word's embedding is just selecting a row from this matrix. In PyTorch:

```python
embedding = nn.Embedding(num_embeddings=50000, embedding_dim=128)
vector = embedding(torch.tensor(42))  # Get vector for word index 42
```

This is equivalent to one-hot encoding followed by matrix multiply, but much more efficient (just a row lookup).

### 4. Cosine Similarity

To measure how similar two word vectors are, we use cosine similarity:

```
cos_sim(a, b) = (a . b) / (|a| * |b|)
```

| cos_sim | Meaning |
|---|---|
| 1.0 | Identical direction (same meaning) |
| 0.0 | Orthogonal (unrelated) |
| -1.0 | Opposite direction (opposite meaning) |

This is better than Euclidean distance because it ignores vector magnitude and focuses on direction -- the direction captures meaning.

### 5. How Embeddings Are Learned

Embeddings are not hand-coded -- they are learned parameters. The key insight is the **distributional hypothesis**: words that appear in similar contexts have similar meanings.

"The ___ sat on the mat" -- what could fill the blank? Cat, dog, kitten...

Training approaches:
- **Skip-gram (Word2Vec)**: given a word, predict its context words
- **CBOW**: given context words, predict the center word
- **As part of a larger model**: embeddings learned end-to-end (how transformers do it)

### 6. Embedding Dimensions

| Dimension | Typical Use | Example |
|---|---|---|
| 50-100 | Small models, experiments | GloVe-50 |
| 128-256 | Medium models | Many production models |
| 512-768 | Large models | BERT (768), GPT-2 (768) |
| 1024-4096 | Very large models | GPT-3 (12288) |

More dimensions = more capacity to capture nuances, but also more computation. The right size depends on your vocabulary and task complexity.

### 7. Famous Embedding Properties

Trained embeddings capture semantic relationships as vector arithmetic:

```
king - man + woman ≈ queen
paris - france + italy ≈ rome
walked - walk + swim ≈ swam
```

This emerges naturally from training -- nobody programs these relationships. The network discovers them because they help predict context words better.

## Code Walkthrough

**Files:**
- `embeddings_intro.py` -- One-hot vs dense embeddings, cosine similarity, PyTorch nn.Embedding
- `train_embeddings.py` -- Train skip-gram word embeddings on a small corpus, show similar words clustering

### embeddings_intro.py

Creates one-hot vectors and dense embeddings side by side. Demonstrates that one-hot vectors are orthogonal (zero similarity) while dense embeddings capture word relationships. Shows how `nn.Embedding` works as a lookup table. Computes cosine similarity between pairs of words.

### train_embeddings.py

Implements a simplified skip-gram model: given a center word, predict its context words. Trains on a small text corpus. After training, shows that semantically similar words end up with similar vectors -- demonstrating that the network learns meaning from context patterns.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module02_transformers/step01_word_embeddings/
python embeddings_intro.py
python train_embeddings.py
```

## Exercises

### Exercise 1: Similarity Exploration
After training embeddings, find the 5 most similar words to "king", "happy", "run". Do the results make sense?

### Exercise 2: Embedding Dimension
Train embeddings with dim=8, dim=32, dim=128. How does dimension affect the quality of learned similarities?

### Exercise 3: Vector Arithmetic
After training, try: embedding("king") - embedding("man") + embedding("woman"). Find the closest word to the result. (Works best with larger corpora.)

### Exercise 4: Visualization
Use PCA or t-SNE to project the learned embeddings to 2D. Plot them. Do word clusters make sense?

### Exercise 5: Window Size
In skip-gram, change the context window from 2 to 5. How does this affect what the model learns?

## Key Takeaway

Word embeddings convert discrete words into continuous vectors where similar words are nearby in space. They are the input layer of every language model -- before any attention, any transformer block, any generation happens, words must first become vectors. The embedding table is simply a learned matrix where each row represents one word's meaning.
