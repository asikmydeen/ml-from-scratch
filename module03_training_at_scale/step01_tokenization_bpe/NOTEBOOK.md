# Step 01: Tokenization and Byte-Pair Encoding (BPE)

## Prerequisites
- Module 02 complete (especially: word embeddings, the mini GPT)
- Understanding of why models need numerical input

## The Big Idea

In Module 02, we used character-level tokenization -- each character was a token. This works but is inefficient: the model wastes capacity learning that "t", "h", "e" form the word "the". Real language models use **subword tokenization**, which splits text into pieces between characters and full words. The word "unhappiness" might become ["un", "happi", "ness"] -- meaningful chunks that balance vocabulary size with sequence length.

**Byte-Pair Encoding (BPE)** is the most common algorithm for building these subword vocabularies. It starts with individual characters, finds the most frequently co-occurring pair, merges them into a new token, and repeats. After thousands of merges, common words like "the" become single tokens while rare words are broken into recognized pieces. GPT-2, GPT-3/4, and Llama all use BPE-based tokenizers.

Tokenization is not just a preprocessing detail -- it fundamentally affects model behavior. How text is split determines what the model sees, how long sequences are, what patterns it can learn, and even what languages it handles well. Understanding tokenization is essential for working with any LLM.

## Key Concepts

### 1. The Tokenization Spectrum

```
Character-level:   "Hello"  →  ['H', 'e', 'l', 'l', 'o']
                    5 tokens, vocab ~100

Subword (BPE):     "Hello"  →  ['Hell', 'o']  or  ['Hello']
                    1-2 tokens, vocab ~50,000

Word-level:        "Hello"  →  ['Hello']
                    1 token, vocab ~100,000+
```

| Approach | Vocab Size | Seq Length | Unknown Words | Used By |
|---|---|---|---|---|
| Character | ~100 | Very long | Never | Tiny experiments |
| Subword (BPE) | 30K-100K | Short | Never (decomposes) | GPT, Llama, BERT |
| Word | 100K+ | Short | Yes (OOV problem) | Older NLP systems |

Subword is the sweet spot: manageable vocabulary, short sequences, no unknown words.

### 2. BPE Algorithm: Step by Step

Starting text: "low lower lowest"

**Step 0**: Start with character vocabulary
```
Vocabulary: ['l', 'o', 'w', 'e', 'r', 's', 't', ' ']
Tokens:     l o w   l o w e r   l o w e s t
```

**Step 1**: Find most frequent pair → ('l', 'o') appears 3 times. Merge.
```
Vocabulary: ['l', 'o', 'w', 'e', 'r', 's', 't', ' ', 'lo']
Tokens:     lo w   lo w e r   lo w e s t
```

**Step 2**: Find most frequent pair → ('lo', 'w') appears 3 times. Merge.
```
Vocabulary: [..., 'lo', 'low']
Tokens:     low   low e r   low e s t
```

**Step 3**: ('low', 'e') appears 2 times. Merge.
```
Vocabulary: [..., 'low', 'lowe']
Tokens:     low   lowe r   lowe s t
```

Continue until desired vocabulary size is reached (typically 30K-100K merges).

### 3. Special Tokens

Every tokenizer includes special tokens with specific meanings:

| Token | Purpose | Example |
|---|---|---|
| `[BOS]` / `<s>` | Beginning of sequence | Marks where input starts |
| `[EOS]` / `</s>` | End of sequence | Marks where output should stop |
| `[PAD]` | Padding | Fills shorter sequences in a batch |
| `[UNK]` | Unknown token | For words not in vocabulary (rare with BPE) |
| `[CLS]` | Classification | BERT uses this for sentence-level tasks |
| `[SEP]` | Separator | Separates two input segments |

### 4. Vocabulary Size Tradeoffs

```
Smaller vocab (8K):
  + Smaller embedding table
  + Less memory
  - Longer sequences (more tokens per word)
  - More compute for attention (seq_len^2)

Larger vocab (100K):
  + Shorter sequences
  + Can represent more words as single tokens
  - Larger embedding table
  - Many rare tokens get poor embeddings
```

Common choices:
- GPT-2: 50,257 tokens
- Llama 2: 32,000 tokens
- GPT-4: ~100,000 tokens

### 5. Byte-Level BPE

Modern tokenizers (GPT-2, GPT-4) use **byte-level** BPE:
- Start with 256 byte values (not characters)
- Can tokenize ANY text in ANY language (UTF-8 bytes)
- No unknown tokens ever -- worst case, each byte is its own token
- This is how models handle emojis, code, mathematical notation, etc.

### 6. Tokenization Quirks

Tokenization creates surprising behaviors in LLMs:

```
"ChatGPT" → ["Chat", "G", "PT"]  (3 tokens)
"chatgpt" → ["chat", "g", "pt"]  (3 tokens, different!)
" hello"  → [" hello"]           (1 token — leading space matters)
"hello"   → ["hello"]            (1 token)
"  hello" → ["  ", "hello"]      (2 tokens)
```

The number 380,123 might tokenize as ["380", ",", "123"] -- making arithmetic hard because digits are not separate tokens. Tokenization affects what patterns the model can learn.

### 7. Common Tokenizers

| Tokenizer | Algorithm | Used By |
|---|---|---|
| tiktoken | Byte-level BPE | GPT-3/4, Claude |
| SentencePiece | BPE or Unigram | Llama, T5, mBART |
| HuggingFace tokenizers | BPE, WordPiece, etc. | BERT, many models |
| WordPiece | BPE variant | Original BERT |

## Code Walkthrough

**Files:**
- `bpe_from_scratch.py` -- Implement BPE from scratch: start with characters, find pairs, merge, repeat
- `compare_tokenizers.py` -- Compare our BPE with tiktoken and HuggingFace tokenizers

### bpe_from_scratch.py

Implements the full BPE algorithm step by step. Trains on a sample text, showing the vocabulary growing with each merge. After training, tokenizes new text using the learned merges. Shows how common words become single tokens while rare words are broken into pieces.

### compare_tokenizers.py

Compares our hand-built BPE with real production tokenizers (tiktoken for GPT-4, HuggingFace for BERT/Llama). Shows how the same text gets different token counts and splits depending on the tokenizer. Demonstrates special tokens and vocabulary sizes.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module03_training_at_scale/step01_tokenization_bpe/
python bpe_from_scratch.py
python compare_tokenizers.py
```

Note: `compare_tokenizers.py` requires `pip install tiktoken transformers` (optional -- gracefully skips if not installed).

## Exercises

### Exercise 1: Vocabulary Size
Train BPE with 100, 500, and 2000 merges. How does the average number of tokens per word change? What words become single tokens first?

### Exercise 2: Different Corpora
Train BPE on Python code vs English prose. How do the vocabularies differ? Which common Python tokens (def, class, import) emerge?

### Exercise 3: Multilingual
Train BPE on text that mixes English and another language. How does it handle characters outside ASCII?

### Exercise 4: Token Count Analysis
Tokenize a paragraph with different vocab sizes. Plot tokens-per-character ratio vs vocab size.

### Exercise 5: Tokenization Impact
Take the mini GPT from Module 02. Replace character tokenization with BPE (vocab ~500). Does it train faster? Generate better text?

## Key Takeaway

Tokenization converts text into the discrete units that language models process. BPE builds a vocabulary by iteratively merging the most frequent character pairs, creating subword tokens that balance efficiency and coverage. Every word can be represented -- common words as single tokens, rare words as sequences of known subwords. The tokenizer is not an afterthought; it is a fundamental component that shapes what the model can see and learn.
