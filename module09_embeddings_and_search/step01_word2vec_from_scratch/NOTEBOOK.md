# Step 01: Word2Vec from Scratch

## Prerequisites
- Understanding of neural networks and gradient descent (Module 01)
- Basic PyTorch (tensors, autograd, optimizers)
- Familiarity with word embeddings conceptually

## The Big Idea

Word2Vec (Mikolov et al., 2013) was the breakthrough that launched modern NLP embeddings. The core insight is deceptively simple: words that appear in similar contexts have similar meanings. "The cat sat on the mat" and "The dog sat on the rug" -- because "cat" and "dog" appear in similar contexts, their embeddings should be similar.

Word2Vec learns dense vector representations (embeddings) for every word in a vocabulary by training a simple neural network on a text prediction task. There are two architectures: CBOW (Continuous Bag of Words) predicts the center word from context words, and Skip-gram predicts context words from the center word. Skip-gram with negative sampling is the most popular variant.

The famous result: Word2Vec embeddings capture semantic relationships as vector arithmetic. "king - man + woman = queen" works because the direction from "man" to "woman" in embedding space is the same as the direction from "king" to "queen." This property emerges naturally from the training objective, without anyone explicitly encoding gender relationships.

## Key Concepts

### 1. The Distributional Hypothesis

"You shall know a word by the company it keeps." -- J.R. Firth, 1957

Words in similar contexts have similar meanings:
```
"The ___  sat on the mat"    -> cat, dog, child, bird
"I need to ___ the car"     -> wash, fix, park, start
"She ___ to the store"      -> went, drove, walked, ran
```

### 2. Skip-gram Architecture

Given a center word, predict the context words:

```
Context window = 2:
  "The [quick] [brown] FOX [jumps] [over]"
                        ^
                   center word

Training pairs:
  (fox, quick), (fox, brown), (fox, jumps), (fox, over)
```

```
    center word
        │
   ┌────┴────┐
   │Embedding │  (lookup: word -> vector)
   │  Layer   │
   └────┬────┘
        │ [embedding_dim]
   ┌────┴────┐
   │  Output  │  (predict: vector -> context word)
   │  Layer   │
   └────┬────┘
        │ [vocab_size]
     softmax
        │
  P(context | center)
```

### 3. Negative Sampling

Full softmax over entire vocabulary is expensive. Negative sampling approximates it:

Instead of: "Probability of every word being the context word"
Do: "Is this word a real context word (positive) or a random word (negative)?"

For each positive pair (fox, jumps):
- Generate 5-10 negative pairs: (fox, table), (fox, purple), ...
- Train binary classifier: positive = 1, negative = 0

### 4. The Training Objective (Skip-gram + Negative Sampling)

```
Maximize:  log sigmoid(v_context . v_center)           # positive pair
         + sum(log sigmoid(-v_negative . v_center))     # negative pairs

Where:
  v_center   = embedding of center word
  v_context  = embedding of actual context word
  v_negative = embedding of randomly sampled word
```

### 5. Word Analogies

The famous vector arithmetic:
```
king - man + woman = queen
paris - france + japan = tokyo
walked - walk + swim = swam
```

This works because the embeddings encode relational patterns as directions in vector space.

### 6. Hyperparameters

| Parameter | Typical Value | Effect |
|-----------|---------------|--------|
| Embedding dim | 100-300 | Higher = more expressive, slower |
| Window size | 5-10 | Larger = more context, more data |
| Negative samples | 5-15 | More = better negative discrimination |
| Min word count | 5-10 | Filter rare words |
| Learning rate | 0.01-0.025 | Standard optimization parameter |

## Code Walkthrough

**Files:** `word2vec_scratch.py`

Implements Skip-gram with negative sampling from scratch in PyTorch. Trains on a text corpus, demonstrates word analogies, and visualizes embeddings as 2D coordinates.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module09_embeddings_and_search/step01_word2vec_from_scratch
python word2vec_scratch.py
```

## Exercises

1. **Window size experiment**: Train with window sizes 2, 5, and 10. How do the learned relationships change?
2. **Dimension experiment**: Train with dimensions 50, 100, and 300. When do analogies start working?
3. **Analogy test**: Write 10 analogy tests for your trained model. What fraction work correctly?
4. **Negative sampling**: Try 2, 5, and 15 negative samples. How does training speed and quality change?

## Key Takeaway

Word2Vec learns word embeddings by training on the distributional hypothesis: words in similar contexts get similar vectors. Skip-gram with negative sampling is simple to implement but produces embeddings that capture deep semantic relationships, including the famous king-man+woman=queen analogy. While modern models use contextual embeddings (BERT, GPT), Word2Vec laid the foundation and its principles still apply.
