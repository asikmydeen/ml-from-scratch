# Step 06: Build a Mini GPT

## Prerequisites
- Steps 01-05 of this module (embeddings, position, attention, blocks)
- PyTorch basics (Module 01, Step 06)

## The Big Idea

This is where everything comes together. We are building a **complete GPT-style language model** -- the same architecture behind ChatGPT, just much smaller. All the components from Steps 01-05 connect into a coherent system: token embeddings convert characters to vectors, positional encoding adds position information, transformer blocks process the sequence through attention and feed-forward networks, and an output projection predicts the next token.

The model will be character-level (each character is a token) for simplicity -- no complex tokenization needed. We will train it on Shakespeare's text, and after training, it will generate Shakespeare-like text from scratch. The generated text will not be perfect, but watching the model go from outputting random characters to producing recognizable English words and sentence structures is deeply satisfying.

This is a **real language model** doing **real next-token prediction** -- the same training objective used by GPT-4, Claude, and every modern LLM. The only difference is scale: our model has ~2 million parameters instead of billions.

## Key Concepts

### 1. The Complete Architecture

```
Input characters: "To be or n"

1. Tokenization:        [T, o, ' ', b, e, ' ', o, r, ' ', n]
2. Token IDs:           [52, 79, 1, 66, 69, 1, 79, 82, 1, 78]
3. Token embedding:     (seq_len, d_model)  — what each character means
4. Position encoding:   (seq_len, d_model)  — where each character is
5. Sum:                 (seq_len, d_model)  — combined input

6. Transformer blocks (x N):
   - Masked self-attention (each position sees only past)
   - Feed-forward network
   - Residual connections + LayerNorm

7. Final LayerNorm
8. Output projection:   (seq_len, vocab_size) — logits for next character
9. Softmax → probability distribution over characters
10. Predict: "o" (next character after "n" in "not")
```

### 2. The Training Objective: Next Token Prediction

The model learns by predicting the next character at every position:

```
Input:  "To be or no"
Target: "o be or not"    (shifted by one position)

Position 0: sees "T"         → should predict "o"
Position 1: sees "To"        → should predict " "
Position 2: sees "To "       → should predict "b"
Position 3: sees "To b"      → should predict "e"
...
```

Loss = cross-entropy between predicted probabilities and actual next characters. This is the ONLY training signal. From this simple objective, the model learns spelling, grammar, word boundaries, and even some semantic patterns.

### 3. Text Generation (Inference)

```python
# Start with a prompt
tokens = encode("To be or ")

for _ in range(100):  # Generate 100 characters
    # Forward pass: get logits for next character
    logits = model(tokens)

    # Take the logits for the LAST position
    next_logits = logits[-1]  # (vocab_size,)

    # Apply temperature and sample
    probs = softmax(next_logits / temperature)
    next_token = sample_from(probs)

    # Append and continue
    tokens.append(next_token)
```

### 4. Temperature Sampling

Temperature controls the randomness of generation:

```
Low temperature (0.1):  Very confident, repetitive, "safe" text
Temperature 1.0:        Balanced — creative but coherent
High temperature (2.0): Wild, random, often incoherent
```

Mathematically: `probs = softmax(logits / temperature)`

Temperature scales the logits before softmax. Lower temperature makes the distribution sharper (more deterministic), higher makes it flatter (more random).

### 5. Model Size Calculation

For our mini GPT:

```
Vocabulary:   ~65 characters (a-z, A-Z, punctuation, space, newline)
d_model:      128
n_heads:      4
n_layers:     4
d_ff:         512 (4x)
max_seq_len:  256
```

| Component | Calculation | Parameters |
|---|---|---|
| Token embedding | 65 * 128 | 8,320 |
| Position embedding | 256 * 128 | 32,768 |
| Attention (per block) | 4 * 128^2 | 65,536 |
| FFN (per block) | 2 * 128 * 512 | 131,072 |
| LayerNorm (per block) | 2 * 2 * 128 | 512 |
| All blocks (x4) | 4 * (65,536 + 131,072 + 512) | 788,480 |
| Final LayerNorm | 2 * 128 | 256 |
| Output projection | 128 * 65 | 8,320 |
| **Total** | | **~838K** |

That is a tiny model. GPT-2 Small is 117M (140x larger). But it is enough to learn character-level patterns.

### 6. The Training Loop

```python
for step in range(max_steps):
    # Get a random batch of training sequences
    xb, yb = get_batch('train')

    # Forward pass
    logits = model(xb)                          # (batch, seq_len, vocab_size)
    loss = cross_entropy(logits, yb)             # Compare with shifted targets

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

This is the SAME training loop from Module 01 -- forward, loss, backward, update. The model is bigger, but the algorithm is identical.

### 7. What To Expect

- **Step 0**: Random characters — "kJf 8x!Qm..."
- **Step 1000**: Learns common letters and spaces — "the and..."
- **Step 5000**: Learns word boundaries — "the lord of his"
- **Step 10000+**: Learns sentence structure — "KING: What shall I do?"

The model will not produce coherent Shakespeare, but it will capture character-level patterns surprisingly well.

## Code Walkthrough

**Files:**
- `mini_gpt.py` -- Complete GPT model: embedding, transformer blocks, output head
- `train_shakespeare.py` -- Download tiny-shakespeare, train the model, generate text

### mini_gpt.py

The complete model definition. Combines token embedding, position embedding, N transformer blocks, and an output projection layer. Includes the generation method with temperature sampling.

### train_shakespeare.py

Downloads the tiny-shakespeare dataset (~1MB of Shakespeare text), sets up character-level tokenization, trains the model, and generates samples at intervals so you can watch the model improve.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module02_transformers/step06_build_mini_gpt/
python train_shakespeare.py
```

Training takes 5-15 minutes on CPU, 1-3 minutes on GPU. The script will print generated samples periodically.

## Exercises

### Exercise 1: Temperature Exploration
After training, generate text with temperatures 0.1, 0.5, 1.0, 1.5, 2.0. How does the output quality change?

### Exercise 2: Model Size
Double d_model to 256 (and adjust n_heads/d_ff). Does the model produce better text? How much slower is training?

### Exercise 3: Different Data
Train on a different text file (download any book from Project Gutenberg). How does the model's "voice" change?

### Exercise 4: Training Dynamics
Print the loss every 100 steps and plot it. Where does the loss drop fastest? Does it plateau?

### Exercise 5: Top-k Sampling
Instead of sampling from the full distribution, only sample from the top-k most likely characters (e.g., k=5). How does this affect generation quality?

## Key Takeaway

A GPT is: token embeddings + positional embeddings + N transformer blocks + output projection, trained with next-token prediction. Every component -- embeddings, attention, FFN, residuals, normalization -- serves a specific purpose, and you have built each one from scratch across this module. The architecture is the same whether the model has 800K parameters or 1.8 trillion. Scale changes the capability, but the fundamental structure is identical.
