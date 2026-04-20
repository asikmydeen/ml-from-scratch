"""
Module 03, Step 01: Byte-Pair Encoding from Scratch
======================================================

BPE is the tokenization algorithm used by GPT-2, GPT-3/4, Llama, and
most modern language models.

The algorithm:
1. Start with a vocabulary of individual characters
2. Find the most frequent adjacent pair
3. Merge that pair into a new token
4. Repeat until desired vocabulary size

This script implements BPE from scratch and shows the vocabulary growing.
"""

from collections import Counter, defaultdict
import re


# ===================================================================
# 1. THE BPE ALGORITHM
# ===================================================================

class BPETokenizer:
    """
    Byte-Pair Encoding tokenizer built from scratch.

    Training: learns merge rules from a corpus
    Encoding: applies merge rules to tokenize new text
    Decoding: converts token IDs back to text
    """

    def __init__(self):
        self.merges = []           # List of (pair, new_token) merge rules
        self.vocab = {}            # token → ID
        self.inverse_vocab = {}    # ID → token

    def train(self, text, num_merges=50, verbose=True):
        """
        Train the BPE tokenizer on a text corpus.

        1. Split text into words (keeping spaces as special characters)
        2. Represent each word as a tuple of characters
        3. Repeatedly find and merge the most frequent pair
        """
        if verbose:
            print("=" * 60)
            print("BPE TRAINING")
            print("=" * 60)
            print(f"\nTraining on {len(text):,} characters")
            print(f"Target: {num_merges} merges\n")

        # Pre-tokenize: split into words, keeping spaces as part of words
        # We add a special end-of-word marker </w> to distinguish word boundaries
        # "the cat" → ["t h e </w>", "c a t </w>"]
        words = text.split()
        word_freqs = Counter(words)

        # Represent each word as a tuple of characters + end marker
        # Store frequency to weight pair counting
        splits = {}
        for word, freq in word_freqs.items():
            chars = tuple(list(word) + ["</w>"])
            splits[chars] = freq

        # Build initial vocabulary (all unique characters + </w>)
        vocab_set = set()
        for chars in splits.keys():
            for ch in chars:
                vocab_set.add(ch)

        if verbose:
            print(f"Initial vocabulary ({len(vocab_set)} characters): {sorted(vocab_set)}")
            print(f"\nWord representations (showing first 5):")
            for i, (chars, freq) in enumerate(list(splits.items())[:5]):
                print(f"  {' '.join(chars)} (freq: {freq})")

        # ---- Merge loop ----
        for merge_idx in range(num_merges):
            # Count all adjacent pairs across all words
            pair_counts = Counter()
            for chars, freq in splits.items():
                for i in range(len(chars) - 1):
                    pair = (chars[i], chars[i + 1])
                    pair_counts[pair] += freq

            if not pair_counts:
                if verbose:
                    print(f"\nNo more pairs to merge at step {merge_idx}")
                break

            # Find the most frequent pair
            best_pair = pair_counts.most_common(1)[0]
            pair, count = best_pair
            new_token = pair[0] + pair[1]  # Merge: ('l', 'o') → 'lo'

            if verbose and merge_idx < 20:
                print(f"\nMerge {merge_idx}: '{pair[0]}' + '{pair[1]}' → '{new_token}' (count: {count})")

            # Record the merge
            self.merges.append((pair, new_token))
            vocab_set.add(new_token)

            # Apply the merge to all words
            new_splits = {}
            for chars, freq in splits.items():
                new_chars = []
                i = 0
                while i < len(chars):
                    # If we see the pair, merge it
                    if i < len(chars) - 1 and chars[i] == pair[0] and chars[i + 1] == pair[1]:
                        new_chars.append(new_token)
                        i += 2
                    else:
                        new_chars.append(chars[i])
                        i += 1
                new_splits[tuple(new_chars)] = freq
            splits = new_splits

            # Show current state of some words
            if verbose and merge_idx < 20:
                shown = 0
                for chars, freq in sorted(splits.items(), key=lambda x: -x[1]):
                    if shown >= 3:
                        break
                    print(f"  '{' '.join(chars)}' (freq: {freq})")
                    shown += 1

        # Build final vocabulary mapping
        # Sort tokens: single chars first, then by length
        all_tokens = sorted(vocab_set, key=lambda t: (len(t), t))
        self.vocab = {token: idx for idx, token in enumerate(all_tokens)}
        self.inverse_vocab = {idx: token for token, idx in self.vocab.items()}

        if verbose:
            print(f"\n--- Training complete ---")
            print(f"Vocabulary size: {len(self.vocab)} tokens")
            print(f"Merges learned: {len(self.merges)}")
            # Show some multi-character tokens
            multi_tokens = [t for t in all_tokens if len(t) > 1 and t != '</w>']
            print(f"Multi-character tokens: {multi_tokens[:30]}")

        return self

    def encode(self, text):
        """
        Encode text using learned merge rules.

        1. Split text into characters
        2. Apply merge rules in order (same order as training)
        3. Return token IDs
        """
        words = text.split()
        all_tokens = []

        for word in words:
            # Start with individual characters
            chars = list(word) + ["</w>"]

            # Apply merges in order
            for (pair, new_token) in self.merges:
                new_chars = []
                i = 0
                while i < len(chars):
                    if i < len(chars) - 1 and chars[i] == pair[0] and chars[i + 1] == pair[1]:
                        new_chars.append(new_token)
                        i += 2
                    else:
                        new_chars.append(chars[i])
                        i += 1
                chars = new_chars

            all_tokens.extend(chars)

        # Convert to IDs
        token_ids = []
        for token in all_tokens:
            if token in self.vocab:
                token_ids.append(self.vocab[token])
            else:
                # Fallback: unknown character, encode char by char
                for ch in token:
                    if ch in self.vocab:
                        token_ids.append(self.vocab[ch])

        return token_ids, all_tokens

    def decode(self, token_ids):
        """Convert token IDs back to text."""
        tokens = [self.inverse_vocab.get(idx, "?") for idx in token_ids]
        text = "".join(tokens)
        text = text.replace("</w>", " ")
        return text.strip()


# ===================================================================
# DEMO: Train BPE and tokenize text
# ===================================================================

if __name__ == "__main__":
    # Training corpus
    corpus = """
    the cat sat on the mat
    the dog sat on the log
    the cat and the dog played in the park
    the big cat chased the small dog around the house
    the dog and cat are good friends
    natural language processing uses tokenization
    tokenization splits text into tokens
    byte pair encoding is a tokenization algorithm
    the algorithm merges the most frequent pairs
    machine learning models need numerical input
    transformers use subword tokenization
    the transformer architecture processes tokens in parallel
    attention mechanisms allow tokens to communicate
    the model learns to predict the next token
    language models generate text token by token
    """ * 5  # Repeat for more training data

    # Train
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, num_merges=60, verbose=True)

    # ===================================================================
    # Test encoding
    # ===================================================================

    print(f"\n{'=' * 60}")
    print("ENCODING EXAMPLES")
    print("=" * 60)

    test_texts = [
        "the cat sat",
        "tokenization is important",
        "the transformer model",
        "machine learning is great",
        "supercalifragilistic",  # Rare word — will be heavily decomposed
    ]

    for text in test_texts:
        ids, tokens = tokenizer.encode(text)
        print(f"\n  Text:   '{text}'")
        print(f"  Tokens: {tokens}")
        print(f"  IDs:    {ids}")
        print(f"  Count:  {len(tokens)} tokens ({len(text)} chars)")
        decoded = tokenizer.decode(ids)
        print(f"  Decode: '{decoded}'")

    # ===================================================================
    # Analysis
    # ===================================================================

    print(f"\n{'=' * 60}")
    print("ANALYSIS")
    print("=" * 60)

    # Show vocabulary
    multi_char_tokens = [(t, i) for t, i in tokenizer.vocab.items()
                         if len(t) > 1 and t != '</w>']
    multi_char_tokens.sort(key=lambda x: -len(x[0]))

    print(f"\nLongest tokens learned:")
    for token, idx in multi_char_tokens[:15]:
        print(f"  '{token}' (ID: {idx}, length: {len(token)} chars)")

    # Compression ratio
    test = "the cat sat on the mat and the dog sat on the log"
    ids, tokens = tokenizer.encode(test)
    ratio = len(test) / len(tokens)
    print(f"\nCompression ratio on test text:")
    print(f"  Characters: {len(test)}")
    print(f"  Tokens:     {len(tokens)}")
    print(f"  Ratio:      {ratio:.1f} chars per token")
    print(f"  (Real BPE with 50K merges gets ~4 chars per token)")

    print(f"""
{'=' * 60}
HOW BPE WORKS — SUMMARY
{'=' * 60}

Training:
  1. Start with character vocabulary
  2. Count all adjacent pairs in the corpus
  3. Merge the most frequent pair into a new token
  4. Repeat {len(tokenizer.merges)} times

Result:
  - Common words become single tokens: "the" → ["the</w>"]
  - Rare words decompose into known pieces: "untokenizable" → ["un", "token", "izable"]
  - No unknown tokens — worst case, characters are tokens

Encoding new text:
  1. Split into characters
  2. Apply learned merges in order
  3. Map tokens to IDs

This is the foundation of GPT-2/3/4, Llama, and most modern LLMs.
Next: Compare with production tokenizers (tiktoken, HuggingFace).
""")
