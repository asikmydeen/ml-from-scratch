"""
Module 03, Step 01: Comparing Tokenizers
==========================================

Compare our BPE with production tokenizers:
- tiktoken (GPT-3/4)
- HuggingFace tokenizers (BERT, Llama)

Shows how the same text gets different token counts and splits
depending on the tokenizer.

Optional dependencies: pip install tiktoken transformers
(Script gracefully handles missing packages)
"""

import sys


# ===================================================================
# 1. TEST TEXTS
# ===================================================================

print("=" * 60)
print("TOKENIZER COMPARISON")
print("=" * 60)

test_texts = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is transforming artificial intelligence.",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
    "The number 380,123 is hard for models to handle.",
    "OpenAI's GPT-4 uses tiktoken for tokenization.",
    "   Multiple   spaces   matter   for   tokenizers",
    "emoji test: Hello! How are you?",
    "supercalifragilisticexpialidocious",
    "a" * 50,  # Repeated characters
]


# ===================================================================
# 2. tiktoken (GPT-3/4)
# ===================================================================

print(f"\n{'=' * 60}")
print("tiktoken (GPT-4 tokenizer)")
print("=" * 60)

try:
    import tiktoken

    # GPT-4 uses cl100k_base encoding
    enc = tiktoken.get_encoding("cl100k_base")
    print(f"Encoding: cl100k_base (GPT-4)")
    print(f"Vocabulary size: ~100,000 tokens\n")

    for text in test_texts:
        tokens = enc.encode(text)
        decoded_tokens = [enc.decode([t]) for t in tokens]
        display_text = text[:60] + "..." if len(text) > 60 else text
        print(f"  Text:   '{display_text}'")
        print(f"  Tokens: {len(tokens)} — {decoded_tokens[:10]}{'...' if len(decoded_tokens) > 10 else ''}")
        print(f"  IDs:    {tokens[:10]}{'...' if len(tokens) > 10 else ''}")
        print()

    # Interesting tokenization facts
    print("--- Tokenization Quirks ---")
    quirks = [
        (" hello", "Leading space = different token"),
        ("hello", "No leading space"),
        ("Hello", "Capitalized"),
        ("HELLO", "All caps"),
        ("hello.", "With period"),
        ("hello!", "With exclamation"),
        ("1+1=2", "Simple math"),
        ("1 + 1 = 2", "Math with spaces"),
    ]
    for text, note in quirks:
        tokens = enc.encode(text)
        decoded = [enc.decode([t]) for t in tokens]
        print(f"  '{text}' → {decoded} ({len(tokens)} tokens) — {note}")

except ImportError:
    print("tiktoken not installed. Install with: pip install tiktoken")
    print("Skipping tiktoken comparison.")


# ===================================================================
# 3. HuggingFace Tokenizers
# ===================================================================

print(f"\n{'=' * 60}")
print("HuggingFace Tokenizers")
print("=" * 60)

try:
    from transformers import AutoTokenizer

    # Compare multiple tokenizers
    tokenizer_names = [
        ("bert-base-uncased", "BERT (WordPiece, 30K vocab)"),
        ("gpt2", "GPT-2 (BPE, 50K vocab)"),
    ]

    # Try to load Llama tokenizer (may fail without auth)
    try:
        test_tok = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")
        tokenizer_names.append(("meta-llama/Llama-2-7b-hf", "Llama 2 (SentencePiece, 32K vocab)"))
    except Exception:
        pass

    for tok_name, description in tokenizer_names:
        try:
            tokenizer = AutoTokenizer.from_pretrained(tok_name)
            print(f"\n--- {description} ---")
            print(f"  Vocabulary size: {tokenizer.vocab_size:,}")

            # Special tokens
            special = {
                'BOS': getattr(tokenizer, 'bos_token', None),
                'EOS': getattr(tokenizer, 'eos_token', None),
                'PAD': getattr(tokenizer, 'pad_token', None),
                'UNK': getattr(tokenizer, 'unk_token', None),
                'CLS': getattr(tokenizer, 'cls_token', None),
                'SEP': getattr(tokenizer, 'sep_token', None),
            }
            special_str = ", ".join(f"{k}={v}" for k, v in special.items() if v)
            print(f"  Special tokens: {special_str}")

            # Tokenize test texts
            for text in test_texts[:5]:
                encoded = tokenizer.encode(text)
                tokens = tokenizer.convert_ids_to_tokens(encoded)
                display_text = text[:50] + "..." if len(text) > 50 else text
                print(f"\n  Text:   '{display_text}'")
                print(f"  Tokens: {len(tokens)} — {tokens[:12]}{'...' if len(tokens) > 12 else ''}")

        except Exception as e:
            print(f"  Could not load {tok_name}: {e}")

except ImportError:
    print("transformers not installed. Install with: pip install transformers")
    print("Skipping HuggingFace comparison.")


# ===================================================================
# 4. COMPARISON TABLE
# ===================================================================

print(f"\n{'=' * 60}")
print("TOKEN COUNT COMPARISON")
print("=" * 60)

# Compare token counts across available tokenizers
tokenizers_available = {}

try:
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    tokenizers_available["GPT-4 (tiktoken)"] = lambda text: len(enc.encode(text))
except ImportError:
    pass

try:
    from transformers import AutoTokenizer
    gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
    tokenizers_available["GPT-2 (HF)"] = lambda text: len(gpt2_tok.encode(text))
    bert_tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    tokenizers_available["BERT (HF)"] = lambda text: len(bert_tok.encode(text))
except ImportError:
    pass

# Always include character count as baseline
tokenizers_available["Characters"] = lambda text: len(text)

if len(tokenizers_available) > 1:
    # Print header
    header = f"{'Text':>35}"
    for name in tokenizers_available:
        header += f" | {name:>15}"
    print(f"\n{header}")
    print("-" * len(header))

    for text in test_texts[:8]:
        display = text[:32] + "..." if len(text) > 32 else text
        row = f"{display:>35}"
        for name, count_fn in tokenizers_available.items():
            try:
                count = count_fn(text)
                row += f" | {count:>15}"
            except Exception:
                row += f" | {'error':>15}"
        print(row)
else:
    print("\nInstall tiktoken and/or transformers for comparison.")
    print("  pip install tiktoken transformers")


# ===================================================================
# 5. SUMMARY
# ===================================================================

print(f"""
{'=' * 60}
TOKENIZER SUMMARY
{'=' * 60}

Algorithm comparison:
  BPE (Byte-Pair Encoding):
    - Iteratively merges most frequent pairs
    - Used by: GPT-2, GPT-3/4, Llama, most modern LLMs
    - Implementations: tiktoken, SentencePiece

  WordPiece:
    - Similar to BPE but uses likelihood-based merging
    - Used by: BERT, DistilBERT
    - Implementation: HuggingFace tokenizers

  Unigram (SentencePiece):
    - Starts with large vocab, prunes least useful tokens
    - Used by: T5, mBART, XLNet
    - Implementation: SentencePiece

Key takeaways:
  1. Tokenization is NOT an afterthought — it fundamentally shapes
     what the model can learn
  2. Different tokenizers produce different token counts for the same text
  3. Subword tokenization (BPE) is the industry standard
  4. Special tokens serve specific roles (BOS, EOS, PAD, etc.)
  5. Vocabulary size is a tradeoff: too small = long sequences,
     too large = sparse embeddings

Next: Optimizers — how to train faster and better.
""")
