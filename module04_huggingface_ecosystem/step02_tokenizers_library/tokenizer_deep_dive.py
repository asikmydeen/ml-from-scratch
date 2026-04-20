"""
Module 04, Step 02: Tokenizer Deep Dive
========================================

This script explores everything tokenizers do:
  1. Loading tokenizers from different models
  2. Encoding text to token IDs (and back)
  3. Special tokens and their roles
  4. Vocabulary inspection
  5. Padding, truncation, and attention masks
  6. Batch encoding
  7. Comparing tokenizers across models

Run this and read the output carefully -- tokenization details
are the #1 source of subtle bugs in NLP pipelines.
"""

from transformers import AutoTokenizer
import torch

# =====================================================================
# PART 1: Loading tokenizers from different models
# =====================================================================

print("=" * 70)
print("PART 1: Loading Tokenizers from Different Models")
print("=" * 70)

# Each model has its own tokenizer. They MUST match.
tokenizer_names = {
    "BERT":  "bert-base-uncased",
    "GPT-2": "gpt2",
    "DistilBERT": "distilbert/distilbert-base-uncased",
}

# Try to add Gemma tokenizer (requires HF access)
try:
    _test = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    tokenizer_names["Gemma-2B"] = "google/gemma-2-2b"
except Exception:
    print("(Gemma tokenizer not available -- skipping. Need HF login for gated models.)")

tokenizers = {}
for label, name in tokenizer_names.items():
    tok = AutoTokenizer.from_pretrained(name)
    tokenizers[label] = tok

    # Check if it's a fast tokenizer
    is_fast = tok.is_fast
    print(f"\n{label} ({name}):")
    print(f"  Fast tokenizer: {is_fast}")
    print(f"  Vocab size: {tok.vocab_size:,}")
    print(f"  Model max length: {tok.model_max_length:,}")
    print(f"  Tokenizer class: {type(tok).__name__}")

# =====================================================================
# PART 2: Encoding and Decoding
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 2: Encoding and Decoding")
print("=" * 70)

text = "Hello, I'm learning about tokenizers!"

for label, tok in tokenizers.items():
    print(f"\n--- {label} ---")
    print(f"  Input: '{text}'")

    # tokenize() returns human-readable tokens (subwords)
    tokens = tok.tokenize(text)
    print(f"  Tokens: {tokens}")

    # encode() returns token IDs (numbers the model actually sees)
    ids = tok.encode(text)
    print(f"  Token IDs: {ids}")
    print(f"  Num tokens: {len(ids)}")

    # decode() converts IDs back to text
    decoded = tok.decode(ids)
    print(f"  Decoded: '{decoded}'")

    # decode() with skip_special_tokens removes [CLS], [SEP], etc.
    decoded_clean = tok.decode(ids, skip_special_tokens=True)
    print(f"  Decoded (clean): '{decoded_clean}'")

# =====================================================================
# PART 3: Special Tokens
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 3: Special Tokens")
print("=" * 70)

for label, tok in tokenizers.items():
    print(f"\n--- {label} ---")
    print(f"  All special tokens: {tok.all_special_tokens}")
    print(f"  Special token IDs:  {tok.all_special_ids}")
    print(f"  BOS token: {tok.bos_token} (ID: {tok.bos_token_id})")
    print(f"  EOS token: {tok.eos_token} (ID: {tok.eos_token_id})")
    print(f"  PAD token: {tok.pad_token} (ID: {tok.pad_token_id})")
    print(f"  UNK token: {tok.unk_token} (ID: {tok.unk_token_id})")

    # BERT-specific
    if hasattr(tok, 'mask_token') and tok.mask_token:
        print(f"  MASK token: {tok.mask_token} (ID: {tok.mask_token_id})")

# =====================================================================
# PART 4: Vocabulary Inspection
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 4: Vocabulary Inspection")
print("=" * 70)

# Let's look at BERT's vocabulary in detail
bert_tok = tokenizers["BERT"]
vocab = bert_tok.get_vocab()

print(f"\nBERT vocabulary size: {len(vocab):,}")

# Show some vocabulary entries
print(f"\n--- First 20 tokens (by ID) ---")
id_to_token = {v: k for k, v in vocab.items()}
for i in range(20):
    print(f"  ID {i:5d} -> '{id_to_token.get(i, 'N/A')}'")

# Find interesting tokens
print(f"\n--- Tokens starting with '##' (WordPiece continuations) ---")
continuations = [t for t in vocab if t.startswith("##")]
print(f"  Total continuation tokens: {len(continuations):,}")
print(f"  Examples: {continuations[:15]}")

# Check if specific words are in the vocabulary
test_words = ["hello", "transformer", "tokenization", "supercalifragilistic", "pytorch"]
print(f"\n--- Are these words single tokens in BERT? ---")
for word in test_words:
    tokens = bert_tok.tokenize(word)
    is_single = len(tokens) == 1
    print(f"  '{word}' -> {tokens} ({'single token' if is_single else f'{len(tokens)} subwords'})")

# =====================================================================
# PART 5: Padding and Truncation
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 5: Padding and Truncation")
print("=" * 70)

tok = tokenizers["BERT"]

sentences = [
    "Short.",
    "This is a medium-length sentence about NLP.",
    "This is a longer sentence that contains more words and should demonstrate how padding works with sentences of different lengths.",
]

# --- No padding ---
print("\n--- No Padding (raw) ---")
for sent in sentences:
    ids = tok.encode(sent)
    print(f"  [{len(ids):2d} tokens] '{sent[:40]}...' -> {ids[:8]}...")

# --- Padding to longest ---
print("\n--- Padding to Longest in Batch ---")
encoded = tok(sentences, padding="longest", return_tensors="pt")
print(f"  input_ids shape: {encoded['input_ids'].shape}")
print(f"  attention_mask shape: {encoded['attention_mask'].shape}")

for i, sent in enumerate(sentences):
    ids = encoded['input_ids'][i].tolist()
    mask = encoded['attention_mask'][i].tolist()
    real_len = sum(mask)
    print(f"\n  Sentence {i+1}: '{sent[:40]}...'")
    print(f"    IDs:  {ids[:10]}... (total: {len(ids)})")
    print(f"    Mask: {mask[:10]}... (real tokens: {real_len}, padding: {len(mask) - real_len})")

# --- Truncation ---
print("\n--- Truncation (max_length=10) ---")
long_text = "This is a very long sentence that definitely has more than ten tokens and needs to be truncated."
encoded = tok(long_text, truncation=True, max_length=10, return_tensors="pt")
print(f"  Original text: '{long_text}'")
print(f"  Token IDs: {encoded['input_ids'][0].tolist()}")
print(f"  Decoded: '{tok.decode(encoded['input_ids'][0])}'")
print(f"  (Notice: truncated to {len(encoded['input_ids'][0])} tokens)")

# =====================================================================
# PART 6: Attention Mask and Token Type IDs
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 6: Attention Masks and Token Type IDs")
print("=" * 70)

# For BERT-style models, sentence pairs use token_type_ids
question = "What is machine learning?"
context = "Machine learning is a subset of AI that enables systems to learn from data."

encoded = tok(
    question, context,  # Two arguments = sentence pair
    padding="max_length",
    max_length=30,
    truncation=True,
    return_tensors="pt"
)

print(f"\nSentence pair encoding:")
print(f"  Question: '{question}'")
print(f"  Context:  '{context}'")
print(f"\n  input_ids:      {encoded['input_ids'][0].tolist()}")
print(f"  attention_mask: {encoded['attention_mask'][0].tolist()}")
print(f"  token_type_ids: {encoded['token_type_ids'][0].tolist()}")

# Decode and show the boundary
all_tokens = tok.convert_ids_to_tokens(encoded['input_ids'][0].tolist())
type_ids = encoded['token_type_ids'][0].tolist()

print(f"\n  Token-by-token breakdown:")
print(f"  {'Token':15s} {'ID':>6s} {'Type':>5s} {'Mask':>5s}")
print(f"  {'-'*15} {'-'*6} {'-'*5} {'-'*5}")
for j, (token, type_id, mask) in enumerate(zip(
    all_tokens,
    type_ids,
    encoded['attention_mask'][0].tolist()
)):
    if mask == 0 and j > 0 and encoded['attention_mask'][0][j-1] == 1:
        print(f"  {'--- PADDING STARTS ---':^35}")
    label = "Sent A" if type_id == 0 else "Sent B"
    if mask == 0:
        label = "PAD"
    print(f"  {token:15s} {encoded['input_ids'][0][j]:6d} {type_id:5d} {mask:5d}  ({label})")

# =====================================================================
# PART 7: Batch Encoding
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 7: Batch Encoding")
print("=" * 70)

batch = [
    "The cat sat on the mat.",
    "I love natural language processing!",
    "Transformers have revolutionized NLP and computer vision.",
    "Short.",
]

# Encode the entire batch at once
encoded = tok(
    batch,
    padding=True,          # Pad to longest in batch
    truncation=True,       # Truncate if too long
    max_length=20,         # Max 20 tokens
    return_tensors="pt",   # Return PyTorch tensors
    return_length=True,    # Also return length of each sequence
)

print(f"\nBatch of {len(batch)} sentences:")
print(f"  input_ids shape:      {encoded['input_ids'].shape}")
print(f"  attention_mask shape: {encoded['attention_mask'].shape}")

for i, sent in enumerate(batch):
    real_tokens = encoded['attention_mask'][i].sum().item()
    total = encoded['input_ids'].shape[1]
    print(f"\n  [{i}] '{sent}'")
    print(f"      Real tokens: {real_tokens}, Padding: {total - real_tokens}")
    print(f"      IDs: {encoded['input_ids'][i].tolist()}")

# =====================================================================
# PART 8: Cross-Model Comparison
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 8: Cross-Model Tokenization Comparison")
print("=" * 70)

test_texts = [
    "Hello world!",
    "Machine learning is fascinating.",
    "The quick brown fox jumps over the lazy dog.",
    "I can't believe it's not butter!",
    "COVID-19 vaccine development in 2024.",
    "def fibonacci(n): return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)",
    "日本語のテスト",  # Japanese text
    "Hello 👋 World 🌍!",  # Emoji
]

for text in test_texts:
    print(f"\n  Text: '{text}'")
    for label, tok in tokenizers.items():
        tokens = tok.tokenize(text)
        n_tokens = len(tokens)
        print(f"    {label:12s}: {n_tokens:2d} tokens -> {tokens[:8]}{'...' if len(tokens) > 8 else ''}")

# =====================================================================
# PART 9: Offset Mapping (Fast Tokenizer Feature)
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 9: Offset Mapping (tracing tokens back to original text)")
print("=" * 70)

# Offset mapping is only available with fast tokenizers
fast_tok = tokenizers["BERT"]
if fast_tok.is_fast:
    text = "Hugging Face Transformers library is awesome!"
    encoded = fast_tok(text, return_offsets_mapping=True)

    print(f"\n  Text: '{text}'")
    print(f"\n  {'Token':15s} {'ID':>6s} {'Start':>6s} {'End':>6s} {'Original':15s}")
    print(f"  {'-'*15} {'-'*6} {'-'*6} {'-'*6} {'-'*15}")

    tokens = fast_tok.convert_ids_to_tokens(encoded['input_ids'])
    for token, offset, token_id in zip(tokens, encoded['offset_mapping'], encoded['input_ids']):
        start, end = offset
        original = text[start:end] if start != end else "(special)"
        print(f"  {token:15s} {token_id:6d} {start:6d} {end:6d} '{original}'")

    print(f"\n  Offset mapping lets you trace any token back to the original text!")
    print(f"  This is essential for NER (Named Entity Recognition) and span extraction.")
else:
    print("  Fast tokenizer not available. Offset mapping requires the Rust-backed tokenizer.")

# =====================================================================
# PART 10: Adding Special Tokens
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 10: Adding Custom Special Tokens")
print("=" * 70)

# Sometimes you need custom tokens (for special formatting, control codes, etc.)
# Important: after adding tokens, you must resize the model's embedding layer!

from copy import deepcopy
custom_tok = deepcopy(tokenizers["BERT"])

print(f"\n  Vocab size before: {len(custom_tok):,}")

# Add custom special tokens
new_tokens = ["[THINKING]", "[/THINKING]", "[CODE]", "[/CODE]"]
num_added = custom_tok.add_special_tokens({"additional_special_tokens": new_tokens})
print(f"  Added {num_added} new special tokens: {new_tokens}")
print(f"  Vocab size after: {len(custom_tok):,}")

# Test encoding with new tokens
test = "Let me think... [THINKING] The answer is 42 [/THINKING] The answer is 42."
tokens = custom_tok.tokenize(test)
ids = custom_tok.encode(test)
print(f"\n  Text: '{test}'")
print(f"  Tokens: {tokens}")
print(f"  IDs: {ids}")
print(f"\n  Note: [THINKING] got ID {custom_tok.convert_tokens_to_ids('[THINKING]')}")
print(f"  Note: [/THINKING] got ID {custom_tok.convert_tokens_to_ids('[/THINKING]')}")

print("\n\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print("""
Key takeaways:
  1. Always use the tokenizer that MATCHES your model
  2. Fast tokenizers (Rust-backed) are 10-100x faster and support offset mapping
  3. Padding + attention masks let you process batches of different-length inputs
  4. Token type IDs distinguish sentence pairs (for QA, NLI, etc.)
  5. Different models tokenize the same text very differently
  6. Truncation prevents errors from inputs exceeding the model's max length
  7. You can add custom special tokens (but must resize model embeddings)
""")
