# Step 02: The Tokenizers Library

## Prerequisites
- Module 03, Step 01 (BPE tokenization from scratch)
- Module 04, Step 01 (Hugging Face Hub basics)
- Understanding that models work with numbers, not text

## The Big Idea

Before a language model can process text, it must be converted into numbers. This conversion is called **tokenization**, and it is far more nuanced than just splitting on spaces. The Hugging Face Tokenizers library provides fast, battle-tested tokenizers that handle all the edge cases: subword splitting, special tokens, padding for batches, truncation for long inputs, and more.

Different models use different tokenizers. BERT uses WordPiece, GPT-2 uses BPE, Llama uses SentencePiece -- and they each split text differently. The sentence "I love machine learning" might become 4 tokens with one tokenizer and 6 with another. Understanding these differences is critical because **the tokenizer and model must match** -- you cannot use a BERT tokenizer with a GPT model.

The `tokenizers` library (the Rust-backed fast tokenizer) and the `transformers` tokenizer classes give you a unified interface to work with all of these. This step dives deep into what tokenizers actually do, how to use them effectively, and why details like attention masks and padding strategies matter for real-world applications.

## Key Concepts

### 1. Fast vs Slow Tokenizers

Hugging Face provides two implementations of each tokenizer:

```
Slow Tokenizer (Python)          Fast Tokenizer (Rust)
+---------------------+          +---------------------+
| Pure Python code    |          | Rust backend via    |
| Easy to understand  |          | tokenizers library  |
| Slow for large data |          | 10-100x faster      |
| Full features       |          | Full features +     |
|                     |          | offset mapping      |
+---------------------+          +---------------------+

Usage:
  AutoTokenizer.from_pretrained("bert-base-uncased")
  # Returns fast tokenizer by default (if available)

  AutoTokenizer.from_pretrained("bert-base-uncased", use_fast=False)
  # Forces the slow Python tokenizer
```

The fast tokenizer is the default and what you should use. It also provides **offset mappings** -- character-level positions that let you trace tokens back to the original text (essential for NER and span extraction).

### 2. The Tokenization Pipeline

Tokenization is not a single step. It is a pipeline:

```
Input: "Hello, I'm learning ML!"

Step 1: Normalization
  - Lowercase, strip accents, Unicode normalization
  - "hello, i'm learning ml!"

Step 2: Pre-tokenization
  - Split into "words" (rules vary by tokenizer)
  - ["hello", ",", "i", "'m", "learning", "ml", "!"]

Step 3: Tokenizer Model (BPE/WordPiece/Unigram)
  - Split words into subword tokens
  - ["hello", ",", "i", "'", "m", "learn", "##ing", "ml", "!"]

Step 4: Post-processing
  - Add special tokens ([CLS], [SEP], <s>, </s>, etc.)
  - [101, 7592, 1010, 1045, 1005, 1049, 4083, 2075, 19875, 999, 102]
```

### 3. Special Tokens

Every model has special tokens with specific meanings:

| Token    | BERT          | GPT-2         | Llama/Gemma   | Purpose                      |
|----------|---------------|---------------|---------------|------------------------------|
| BOS      | `[CLS]`       | N/A           | `<bos>`       | Beginning of sequence        |
| EOS      | `[SEP]`       | `<|endoftext|>` | `<eos>`     | End of sequence              |
| PAD      | `[PAD]`       | (none)        | `<pad>`       | Padding for batches          |
| UNK      | `[UNK]`       | (none)        | `<unk>`       | Unknown/out-of-vocabulary    |
| MASK     | `[MASK]`      | N/A           | N/A           | Masked token (BERT-style)    |

### 4. Padding and Truncation

Real-world inputs have different lengths. Models need fixed-size inputs (or at least padded batches):

```
Sentences:                    After padding (max_length=6):
"I love ML"     → [5, 10, 20]         → [5, 10, 20, 0,  0,  0]
"AI is great"   → [3, 7, 15, 25]      → [3, 7,  15, 25, 0,  0]
"Transformers"  → [8, 12, 30, 45, 50] → [8, 12, 30, 45, 50, 0]

Attention mask (1 = real token, 0 = padding):
                                        [1, 1, 1, 0, 0, 0]
                                        [1, 1, 1, 1, 0, 0]
                                        [1, 1, 1, 1, 1, 0]
```

The **attention mask** tells the model which tokens are real and which are padding, so it ignores the padded positions during computation.

### 5. Attention Masks and Token Type IDs

Two additional tensors that accompany token IDs:

```
Input: "[CLS] How are you? [SEP] I am fine. [SEP]"

input_ids:      [101, 2129, 2024, 2017, 1029, 102, 1045, 2572, 2986, 1012, 102]
attention_mask: [  1,    1,    1,    1,    1,   1,    1,    1,    1,    1,   1]
token_type_ids: [  0,    0,    0,    0,    0,   0,    1,    1,    1,    1,   1]
                |<--- Sentence A (0) --->|     |<--- Sentence B (1) --->|

token_type_ids distinguish sentence A from sentence B
(used in BERT for tasks like question answering or NLI)
```

### 6. Batch Encoding

When processing multiple texts at once, the tokenizer handles everything:

```python
tokenizer(
    ["Hello world", "How are you doing today"],
    padding=True,        # Pad shorter sequences to match longest
    truncation=True,     # Cut sequences longer than max_length
    max_length=512,      # Maximum sequence length
    return_tensors="pt"  # Return PyTorch tensors
)
# Returns: {'input_ids': tensor, 'attention_mask': tensor}
```

Padding strategies:
- `padding=True` or `padding="longest"`: pad to longest in batch
- `padding="max_length"`: pad to `max_length`
- `padding=False`: no padding (returns lists of different lengths)

### 7. Comparing Tokenizers Across Models

The same text gets tokenized very differently by different models:

```
Text: "Tokenization is not trivial"

BERT (WordPiece, 30K vocab):
  ["token", "##ization", "is", "not", "trivial"]  →  5 tokens

GPT-2 (BPE, 50K vocab):
  ["Token", "ization", " is", " not", " trivial"]  →  5 tokens

Llama (SentencePiece, 32K vocab):
  ["▁Token", "ization", "▁is", "▁not", "▁trivial"]  →  5 tokens

Gemma (SentencePiece, 256K vocab):
  ["▁Tokenization", "▁is", "▁not", "▁trivial"]  →  4 tokens
```

Larger vocabularies generally mean fewer tokens per text (more efficient), but the embedding table is bigger. This is a classic space-time tradeoff.

## Code Walkthrough

**Files:**
- `tokenizer_deep_dive.py` -- Comprehensive exploration of tokenizers: loading from different models, encoding/decoding, special tokens, vocabulary inspection, padding/truncation, batch encoding, and cross-model comparison

### tokenizer_deep_dive.py
This script walks through everything a tokenizer does, step by step. It loads tokenizers from BERT, GPT-2, and (if available) Gemma, then demonstrates encoding, decoding, vocabulary inspection, padding, truncation, attention masks, token type IDs, and batch encoding. The most instructive part is the cross-model comparison, where you see the same sentence tokenized completely differently by each model.

## How to Run

```bash
cd module04_huggingface_ecosystem/step02_tokenizers_library/
python tokenizer_deep_dive.py
```

## Exercises

1. **Token Counting**: Write a function that counts how many tokens a given model would use for a paragraph of text. Test it on the same paragraph with BERT, GPT-2, and a Llama tokenizer. Which model is most token-efficient?

2. **The Vocab Explorer**: Pick a tokenizer and find: (a) the 10 most common single-character tokens, (b) the longest token in the vocabulary, (c) whether emoji are single tokens or multi-token.

3. **Padding Strategy Impact**: Tokenize a batch of 5 sentences of very different lengths with `padding="longest"` vs `padding="max_length"` (max_length=512). Print the shapes. How much wasted computation does max_length padding cause?

4. **Offset Mapping**: Use a fast tokenizer's `return_offsets_mapping=True` to get character offsets. Write a function that, given a token index, returns the original substring from the input text.

5. **Special Token Surgery**: Load a tokenizer and add a new special token `[THINKING]`. Print the vocab size before and after. Encode a sentence containing `[THINKING]` and verify it gets its own token ID.

## Key Takeaway

Tokenizers are the bridge between human-readable text and the numbers that models understand. The Hugging Face Tokenizers library provides a fast, unified interface to load tokenizers for any model on the Hub. The critical details -- special tokens, padding, truncation, attention masks -- are what separate a working pipeline from a broken one. Always use the tokenizer that matches your model, and always inspect your tokenized output before training.
