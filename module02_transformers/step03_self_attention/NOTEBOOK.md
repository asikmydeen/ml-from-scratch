# Step 03: Self-Attention

## Prerequisites
- Step 01 (word embeddings -- words as vectors)
- Step 02 (positional encoding -- position information)
- Matrix multiplication (Module 01, Step 04)

## The Big Idea

Self-attention is the core mechanism that makes transformers work. It lets every token in a sequence "look at" every other token and decide how much to pay attention to each one. When processing the word "it" in "The cat sat on the mat because it was tired", attention allows the model to figure out that "it" refers to "cat" by attending strongly to that token.

The mechanism works like a **database query**. Each token generates three vectors: a **Query** (what am I looking for?), a **Key** (what do I contain?), and a **Value** (what information do I carry?). Tokens whose Keys match a Query get high attention weights, and their Values are combined to produce the output. This simple compute pattern -- score, weight, aggregate -- is the heart of all modern language models.

Understanding self-attention is the single most important concept for understanding transformers, GPT, BERT, and every large language model. Everything else builds on this.

## Key Concepts

### 1. The Intuition: Database Lookup

Think of attention as a **soft database lookup**:

```
Query:   "Who does 'it' refer to?"
Keys:    Each word advertises what it contains
Values:  Each word carries information

Token    Key (what I am)          Value (my info)
─────    ─────────────────────    ───────────────
The      [article, definite]      [info about "The"]
cat      [noun, animal, subject]  [info about "cat"]
sat      [verb, past-tense]       [info about "sat"]
on       [preposition]            [info about "on"]
the      [article, definite]      [info about "the"]
mat      [noun, object]           [info about "mat"]
because  [conjunction]            [info about "because"]
it       [pronoun, needs-ref]     [info about "it"]      ← This is the Query
was      [verb, past-tense]       [info about "was"]
tired    [adjective, state]       [info about "tired"]
```

The Query for "it" matches the Key for "cat" strongly (both relate to the subject). So the output for "it" is mostly the Value from "cat" -- the model has resolved the reference.

### 2. Query, Key, Value (Q, K, V)

Each token's embedding is projected into three vectors:

```
Input embedding x_i (shape: d_model)

Q_i = x_i @ W_Q    (What am I looking for?)
K_i = x_i @ W_K    (What do I contain?)
V_i = x_i @ W_V    (What information do I carry?)

W_Q, W_K, W_V are learnable weight matrices of shape (d_model, d_k)
```

The Q/K/V terminology comes from information retrieval. Keys and Queries determine relevance; Values carry content.

### 3. Attention Scores (Dot Product Similarity)

To find which tokens are relevant, compute the dot product between the Query and all Keys:

```
score(i, j) = Q_i . K_j

High score → token j is relevant to token i
Low score  → token j is irrelevant to token i
```

For ALL tokens at once (matrix form):

```
Scores = Q @ K^T    shape: (seq_len, seq_len)

         K_0   K_1   K_2   K_3
Q_0  [  2.1   0.3  -0.5   1.2  ]   ← Token 0's attention to all others
Q_1  [  0.4   3.1   0.1  -0.2  ]   ← Token 1's attention to all others
Q_2  [ -0.1   0.5   2.8   0.3  ]
Q_3  [  1.0  -0.3   0.2   2.5  ]
```

### 4. Scaling (Why Divide by sqrt(d_k))

Raw dot products grow with the dimension `d_k`. Large values push softmax into regions where gradients vanish (everything becomes 0 or 1, with no middle ground). Scaling fixes this:

```
Scaled scores = (Q @ K^T) / sqrt(d_k)
```

If `d_k = 64`, we divide by `sqrt(64) = 8`. This keeps the values in a reasonable range for softmax.

### 5. Softmax (Convert Scores to Weights)

Softmax converts scores into probabilities that sum to 1:

```
Attention weights = softmax(Scaled scores)   per row

Before softmax: [ 2.1,  0.3, -0.5,  1.2]
After softmax:  [0.52, 0.09, 0.04, 0.21]  ← sums to ~1.0
```

Now each row tells us how much to attend to each token. High weights = pay attention, low weights = ignore.

### 6. Weighted Sum of Values

The final output is a weighted combination of Value vectors:

```
output_i = sum(attention_weight[i][j] * V_j for all j)
```

In matrix form:

```
Output = Attention_weights @ V    shape: (seq_len, d_v)
```

Token i's output is a mixture of all Value vectors, weighted by how relevant each one is.

### 7. The Complete Formula

```
Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
```

That is the entire self-attention mechanism in one line.

### 8. Causal Masking (For Language Models)

In autoregressive models (GPT, Llama), each token can only attend to **previous** tokens, not future ones. During training on "The cat sat", when predicting "sat", the model should not see "sat" or anything after it.

This is enforced with a **causal mask** -- set future positions to negative infinity before softmax:

```
Scores:               After masking:           After softmax:
[2.1  0.3  -0.5]     [2.1  -inf  -inf]       [1.0   0.0   0.0]
[0.4  3.1   0.1]  →  [0.4   3.1  -inf]   →   [0.06  0.94  0.0]
[0.2  0.5   2.8]     [0.2   0.5   2.8]        [0.04  0.06  0.90]
```

Token 0 can only see itself. Token 1 can see tokens 0-1. Token 2 can see tokens 0-2.

## Code Walkthrough

**File:** `attention_from_scratch.py`

Builds single-head self-attention step by step using NumPy. Shows every intermediate matrix: the Q/K/V projections, the score matrix, the attention weights after softmax, and the final output. Demonstrates the effect of causal masking by showing attention patterns with and without the mask. Includes a PyTorch version for comparison.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module02_transformers/step03_self_attention/
python attention_from_scratch.py
```

## Exercises

### Exercise 1: Attention Pattern Analysis
Run the code and examine the attention weight matrix. Which token attends most to which other token? Does it make intuitive sense?

### Exercise 2: Scaling Effect
Remove the `/ sqrt(d_k)` scaling. What happens to the attention weights? (Hint: they become more extreme -- almost all 0s and one 1.)

### Exercise 3: Different Sequences
Change the input to "The dog chased the cat" and visualize the attention. Does the pattern change?

### Exercise 4: Temperature
Multiply the scores by a "temperature" factor before softmax. Temperature > 1 = softer attention, < 1 = sharper. Experiment with values 0.1, 1.0, 5.0.

### Exercise 5: Implement Cross-Attention
In cross-attention, Q comes from one sequence and K/V from another. Implement this: let the Query come from "I love cats" and K/V from "Cats are wonderful pets". This is how encoder-decoder models work.

## Key Takeaway

Self-attention computes a weighted sum of all tokens' values, where weights are determined by query-key similarity. The formula `softmax(QK^T/sqrt(d_k)) @ V` is the most important equation in modern AI. It lets every token gather information from every other token, enabling the model to understand context, resolve references, and capture long-range dependencies -- all in a single parallelizable operation.
