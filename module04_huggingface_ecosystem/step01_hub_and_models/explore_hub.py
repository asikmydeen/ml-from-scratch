"""
Module 04, Step 01: Exploring the Hugging Face Hub
===================================================

This script shows you how to programmatically browse the Hugging Face Hub,
download a small model, inspect its architecture, and count parameters.

Think of this as learning to navigate a library's catalog before you
start checking out books.
"""

from huggingface_hub import HfApi, list_models
from transformers import AutoModel, AutoConfig, AutoTokenizer
import torch

# =====================================================================
# PART 1: Browsing models on the Hub
# =====================================================================

print("=" * 70)
print("PART 1: Browsing the Hugging Face Hub")
print("=" * 70)

# The HfApi object is your programmatic interface to the Hub
api = HfApi()

# --- List top models for text-generation ---
print("\n--- Top 5 Text-Generation Models (by downloads) ---")
models = list(api.list_models(
    task="text-generation",
    sort="downloads",
    direction=-1,   # Descending (most downloads first)
    limit=5
))

for i, model in enumerate(models, 1):
    print(f"\n  {i}. {model.id}")
    print(f"     Downloads: {model.downloads:,}")
    print(f"     Likes: {model.likes:,}")
    print(f"     Tags: {model.tags[:5] if model.tags else 'N/A'}")

# --- List top models for text-classification ---
print("\n\n--- Top 5 Text-Classification Models (by downloads) ---")
models = list(api.list_models(
    task="text-classification",
    sort="downloads",
    direction=-1,
    limit=5
))

for i, model in enumerate(models, 1):
    print(f"\n  {i}. {model.id}")
    print(f"     Downloads: {model.downloads:,}")
    print(f"     Likes: {model.likes:,}")

# --- List top models for question-answering ---
print("\n\n--- Top 5 Question-Answering Models (by downloads) ---")
models = list(api.list_models(
    task="question-answering",
    sort="downloads",
    direction=-1,
    limit=5
))

for i, model in enumerate(models, 1):
    print(f"\n  {i}. {model.id}")
    print(f"     Downloads: {model.downloads:,}")

# =====================================================================
# PART 2: Inspecting a model's configuration (WITHOUT downloading weights)
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 2: Inspecting Model Configurations (lightweight -- no weights)")
print("=" * 70)

# AutoConfig downloads only the config.json file (tiny, ~1KB)
# This tells us the model's architecture without downloading the weights

model_names = [
    "distilbert/distilbert-base-uncased",
    "google/gemma-2-2b",
    "bert-base-uncased",
]

for name in model_names:
    print(f"\n--- Config for: {name} ---")
    try:
        config = AutoConfig.from_pretrained(name)

        # Print the key architectural details
        print(f"  Model type:         {config.model_type}")
        print(f"  Hidden size:        {getattr(config, 'hidden_size', 'N/A')}")
        print(f"  Num layers:         {getattr(config, 'num_hidden_layers', 'N/A')}")
        print(f"  Num attention heads: {getattr(config, 'num_attention_heads', 'N/A')}")
        print(f"  Vocab size:         {getattr(config, 'vocab_size', 'N/A')}")
        print(f"  Max position emb:   {getattr(config, 'max_position_embeddings', 'N/A')}")

        # Calculate estimated parameter count from config
        hidden = getattr(config, 'hidden_size', 0)
        layers = getattr(config, 'num_hidden_layers', 0)
        vocab = getattr(config, 'vocab_size', 0)
        intermediate = getattr(config, 'intermediate_size', hidden * 4)

        # Rough estimate: embedding + transformer layers
        # Each transformer layer ~ 12 * hidden^2 (attention + FFN)
        # Embedding ~ vocab * hidden
        est_params = vocab * hidden + layers * 12 * hidden * hidden
        print(f"  Estimated params:   ~{est_params / 1e6:.0f}M (rough estimate)")

    except Exception as e:
        print(f"  Could not load config: {e}")

# =====================================================================
# PART 3: Downloading and inspecting a small model (DistilBERT)
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 3: Downloading DistilBERT and Counting Parameters")
print("=" * 70)

# DistilBERT is perfect for learning:
# - Only 66M parameters (tiny by modern standards)
# - Downloads quickly (~250MB)
# - Still useful for many NLP tasks

model_name = "distilbert/distilbert-base-uncased"
print(f"\nDownloading {model_name}...")
print("(First download takes a moment; cached afterwards)\n")

# Load the model -- this downloads weights if not cached
model = AutoModel.from_pretrained(model_name)

# --- Count parameters ---
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Model: {model_name}")
print(f"  Total parameters:     {total_params:>12,}")
print(f"  Trainable parameters: {trainable_params:>12,}")
print(f"  Memory (fp32):        {total_params * 4 / 1e9:.2f} GB")
print(f"  Memory (fp16):        {total_params * 2 / 1e9:.2f} GB")

# --- Inspect model layers ---
print(f"\n--- Model Architecture ---")
print(f"  Type: {model.config.model_type}")
print(f"  Layers: {model.config.num_hidden_layers}")
print(f"  Hidden size: {model.config.hidden_size}")
print(f"  Attention heads: {model.config.num_attention_heads}")

# --- Parameter breakdown by layer group ---
print(f"\n--- Parameter Breakdown ---")
param_groups = {}
for name, param in model.named_parameters():
    # Group by the first two parts of the parameter name
    parts = name.split(".")
    group = ".".join(parts[:2]) if len(parts) > 1 else parts[0]
    if group not in param_groups:
        param_groups[group] = 0
    param_groups[group] += param.numel()

for group, count in sorted(param_groups.items(), key=lambda x: -x[1]):
    pct = count / total_params * 100
    print(f"  {group:40s}  {count:>12,} params  ({pct:5.1f}%)")

# =====================================================================
# PART 4: Loading the tokenizer and checking vocabulary
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 4: Model Tokenizer and Vocabulary")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(model_name)

print(f"\nTokenizer for {model_name}:")
print(f"  Vocabulary size: {tokenizer.vocab_size:,}")
print(f"  Model max length: {tokenizer.model_max_length:,}")
print(f"  Special tokens: {tokenizer.all_special_tokens}")
print(f"  Padding token: {tokenizer.pad_token}")
print(f"  Unknown token: {tokenizer.unk_token}")

# Show some example tokenizations
test_sentences = [
    "Hello world!",
    "Machine learning is fascinating.",
    "The Hugging Face Hub has 800,000+ models.",
]

print(f"\n--- Example Tokenizations ---")
for sentence in test_sentences:
    tokens = tokenizer.tokenize(sentence)
    ids = tokenizer.encode(sentence)
    print(f"\n  Text:   '{sentence}'")
    print(f"  Tokens: {tokens}")
    print(f"  IDs:    {ids}")

# =====================================================================
# PART 5: Model card info via the API
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 5: Model Card Information")
print("=" * 70)

model_info = api.model_info("distilbert/distilbert-base-uncased")
print(f"\nModel: {model_info.id}")
print(f"  Author: {model_info.author}")
print(f"  Last modified: {model_info.last_modified}")
print(f"  Downloads (last month): {model_info.downloads:,}")
print(f"  Likes: {model_info.likes:,}")
print(f"  Library: {model_info.library_name}")
print(f"  Tags: {model_info.tags[:10]}")
print(f"  Pipeline tag: {model_info.pipeline_tag}")

# Check model files
print(f"\n--- Model Files ---")
siblings = model_info.siblings
if siblings:
    for f in siblings[:10]:
        print(f"  {f.rfilename:40s}  ({f.size / 1e6:.1f} MB)" if f.size else f"  {f.rfilename}")

print("\n" + "=" * 70)
print("DONE! You've explored the Hub, inspected configs, and loaded a model.")
print("=" * 70)
