# Step 02: Positional Encoding

## Prerequisites
- Step 01 (word embeddings -- how words become vectors)
- Basic trigonometry (sin, cos -- you don't need to be an expert)
- Understanding of why sequence order matters

## The Big Idea

Word embeddings give us vectors that capture what a word means, but they say nothing about **where** the word appears. "Dog bites man" and "man bites dog" have the same words with the same embeddings, but completely different meanings. Position matters.

Unlike RNNs (which process words one at a time and naturally know position), transformers process all words **simultaneously** in parallel. This is great for speed but means the model has no inherent sense of order. We must explicitly inject position information into the input.

The original transformer paper ("Attention Is All You Need") used **sinusoidal positional encoding** -- adding a unique pattern of sines and cosines to each position. Modern models like Llama and Gemma use **Rotary Position Embedding (RoPE)**, which encodes position by rotating the embedding vectors. Both approaches solve the same problem: telling the transformer where each token lives in the sequence.

## Key Concepts

### 1. Why Position Matters

```
"The cat sat on the mat"

Without position info, the model sees:
  {the, cat, sat, on, the, mat}  ← an unordered SET of words

It cannot distinguish:
  "The cat sat on the mat" from "The mat sat on the cat"
  "Dog bites man" from "Man bites dog"
```

Transformers process all tokens in parallel (unlike RNNs that go left-to-right). This is why they need explicit position information.

### 2. Sinusoidal Positional Encoding (The Original)

The original transformer adds a position-dependent signal to each embedding using sine and cosine functions at different frequencies:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Where:
- `pos` = position in the sequence (0, 1, 2, ...)
- `i` = dimension index (0, 1, 2, ..., d_model/2)
- `d_model` = embedding dimension

The idea: each dimension oscillates at a different frequency:
- Low dimensions: slow oscillation (change over many positions)
- High dimensions: fast oscillation (change every position)

```
Position:   0    1    2    3    4    5    ...
Dim 0:     0.0  0.84 0.91 0.14 ...         (fast sine wave)
Dim 1:     1.0  0.54 0.42 0.99 ...         (fast cosine wave)
Dim 2:     0.0  0.01 0.02 0.03 ...         (slow sine wave)
Dim 3:     1.0  1.00 1.00 1.00 ...         (very slow cosine wave)
```

This creates a unique "fingerprint" for each position that the model can learn to decode.

### 3. Properties of Sinusoidal Encoding

**Unique positions**: Every position gets a different vector. The combination of sines and cosines at different frequencies ensures uniqueness.

**Relative position**: The encoding allows the model to learn relative distances. For any fixed offset k, PE(pos + k) can be expressed as a linear function of PE(pos). This means the model can learn "word at position X is 3 positions after word at position Y."

**Generalization**: Because it uses continuous functions, the model can potentially handle sequences longer than those seen during training.

**No parameters**: Sinusoidal encoding is computed, not learned. Zero extra parameters.

### 4. Learned Positional Embeddings

An alternative: just learn a separate embedding for each position.

```python
pos_embedding = nn.Embedding(max_seq_len, d_model)
# Position 0 gets one learned vector, position 1 another, etc.
```

BERT and GPT-2 use this approach. It is simpler but:
- Cannot generalize beyond `max_seq_len` (the position table has a fixed size)
- Adds parameters (max_seq_len * d_model)

### 5. RoPE (Rotary Position Embedding)

Used in modern models: Llama, Gemma, Mistral, and most current LLMs.

Instead of **adding** position to embeddings, RoPE **rotates** them. Adjacent dimensions are treated as 2D coordinates, and each position applies a rotation by a different angle:

```
For dimensions (d0, d1):
    rotated_d0 = d0 * cos(theta) - d1 * sin(theta)
    rotated_d1 = d0 * sin(theta) + d1 * cos(theta)

where theta = pos * base_angle
```

Different dimension pairs rotate at different speeds (same multi-frequency idea as sinusoidal encoding).

Key advantage: the dot product between two rotated vectors depends only on their **relative** position, not absolute position. This makes attention naturally position-aware.

```
dot(RoPE(q, pos_m), RoPE(k, pos_n)) depends only on (m - n)
```

### 6. How Position Is Injected

```
Token embeddings:     [0.2, -0.4, 0.7, ...]   ← what the word means
Position signal:    + [0.0,  1.0, 0.01, ...]   ← where it is

Combined input:     = [0.2,  0.6, 0.71, ...]   ← meaning + position
```

For sinusoidal/learned: position is **added** to the token embedding.
For RoPE: position is applied by **rotating** the query and key vectors (inside attention, not at the input).

### 7. Comparing Approaches

| Method | Used By | Parameters | Generalization | Where Applied |
|---|---|---|---|---|
| Sinusoidal | Original Transformer | 0 | Good (continuous) | Input embeddings |
| Learned | BERT, GPT-2 | max_len * d | Poor (fixed table) | Input embeddings |
| RoPE | Llama, Gemma, Mistral | 0 | Excellent | Q/K in attention |
| ALiBi | BLOOM | 0 | Good | Attention bias |

## Code Walkthrough

**File:** `positional_encoding.py`

Implements both sinusoidal encoding and RoPE from scratch. Visualizes the sinusoidal patterns to build intuition. Shows how positions get unique fingerprints and how the multi-frequency structure works. Demonstrates RoPE's rotation mechanism and its key property (relative position in dot products).

## How to Run

```bash
cd ~/learning/ml-from-scratch/module02_transformers/step02_positional_encoding/
python positional_encoding.py
```

## Exercises

### Exercise 1: Visualize Longer Sequences
Generate sinusoidal encodings for sequence length 256. Print the values for positions 0, 64, 128, 192. How do they differ?

### Exercise 2: Similarity vs Distance
Compute the dot product between PE(pos=0) and PE(pos=k) for k = 1, 2, 5, 10, 50. Does similarity decrease with distance?

### Exercise 3: Learned vs Sinusoidal
Replace the sinusoidal encoding with `nn.Embedding(max_len, d_model)`. Train a simple model with both. Does one converge faster?

### Exercise 4: RoPE Properties
Verify that `dot(RoPE(a, pos_m), RoPE(b, pos_n))` gives the same result for any (m, n) pair with the same difference (m - n).

### Exercise 5: Dimension Effect
Try d_model = 16, 64, 256 for sinusoidal encoding. How does the dimension affect the uniqueness of position fingerprints?

## Key Takeaway

Position encoding solves a fundamental problem of parallel processing: since transformers see all tokens simultaneously, position must be explicitly injected. Sinusoidal encoding uses multiple frequencies of sine/cosine to create unique position fingerprints. RoPE rotates vectors so that attention naturally captures relative position. Both are zero-parameter solutions that enable transformers to understand word order.
