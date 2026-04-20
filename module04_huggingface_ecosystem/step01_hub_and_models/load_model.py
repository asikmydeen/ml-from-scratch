"""
Module 04, Step 01: Loading a Text-Generation Model
====================================================

This script demonstrates the complete pipeline for text generation:
  1. Download a model from the Hub
  2. Tokenize a prompt (text -> numbers)
  3. Feed tokens through the model
  4. Decode the output (numbers -> text)

We use a small model (Gemma 2B) so it fits comfortably on a single GPU.
If Gemma is not available, we fall back to GPT-2 (much smaller but same concept).
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import time

# =====================================================================
# PART 1: Choose and load a model
# =====================================================================

print("=" * 70)
print("Loading a Text-Generation Model")
print("=" * 70)

# We try Gemma 2B first (good quality, 2 billion params, fits on GPU)
# If unavailable (requires HF login), we fall back to GPT-2 (124M params)
MODEL_CHOICES = [
    ("google/gemma-2-2b", "Gemma 2B -- Google's efficient small model"),
    ("gpt2", "GPT-2 -- OpenAI's classic 124M param model"),
]

model = None
tokenizer = None
model_name = None

for name, description in MODEL_CHOICES:
    try:
        print(f"\nTrying to load: {name}")
        print(f"  ({description})")

        # Determine device and dtype
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        print(f"  Device: {device}")
        print(f"  Dtype: {dtype}")

        # Load tokenizer first (fast, small download)
        tokenizer = AutoTokenizer.from_pretrained(name)

        # Load model -- AutoModelForCausalLM is for text-generation
        # "Causal LM" means it predicts the next token given previous tokens
        start_time = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            name,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
        )
        load_time = time.time() - start_time

        model_name = name
        print(f"  Loaded successfully in {load_time:.1f}s!")
        break

    except Exception as e:
        print(f"  Failed: {e}")
        print(f"  Trying next model...")
        continue

if model is None:
    print("\nERROR: Could not load any model. Check your internet connection.")
    print("You may need to: pip install transformers torch")
    exit(1)

# =====================================================================
# PART 2: Inspect what we loaded
# =====================================================================

print("\n" + "=" * 70)
print("PART 2: Model Details")
print("=" * 70)

total_params = sum(p.numel() for p in model.parameters())
print(f"\n  Model: {model_name}")
print(f"  Parameters: {total_params:,} ({total_params / 1e9:.2f}B)")
print(f"  Vocabulary size: {tokenizer.vocab_size:,}")
print(f"  Model type: {model.config.model_type}")
print(f"  Hidden size: {model.config.hidden_size}")
print(f"  Num layers: {model.config.num_hidden_layers}")

# Check memory usage on GPU
if torch.cuda.is_available():
    mem_allocated = torch.cuda.memory_allocated() / 1e9
    mem_reserved = torch.cuda.memory_reserved() / 1e9
    print(f"  GPU memory allocated: {mem_allocated:.2f} GB")
    print(f"  GPU memory reserved: {mem_reserved:.2f} GB")

# =====================================================================
# PART 3: The Full Generation Pipeline (step by step)
# =====================================================================

print("\n" + "=" * 70)
print("PART 3: Text Generation Pipeline (Step by Step)")
print("=" * 70)

prompt = "The most important thing about machine learning is"

# --- Step 1: Tokenize (text -> token IDs) ---
print(f"\n--- Step 1: Tokenization ---")
print(f"  Input text: '{prompt}'")

inputs = tokenizer(prompt, return_tensors="pt")

# Move to the same device as the model
device = next(model.parameters()).device
inputs = {k: v.to(device) for k, v in inputs.items()}

token_ids = inputs["input_ids"][0].tolist()
tokens = tokenizer.convert_ids_to_tokens(token_ids)

print(f"  Token IDs: {token_ids}")
print(f"  Tokens:    {tokens}")
print(f"  Number of tokens: {len(token_ids)}")

# --- Step 2: Generate (model predicts next tokens) ---
print(f"\n--- Step 2: Generation ---")
print(f"  Generating 50 new tokens...")

start_time = time.time()
with torch.no_grad():  # No gradient computation needed for inference
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,       # Generate at most 50 new tokens
        do_sample=True,          # Use sampling (not greedy)
        temperature=0.7,         # Controls randomness (lower = more focused)
        top_p=0.9,               # Nucleus sampling (consider top 90% probability mass)
        repetition_penalty=1.1,  # Slight penalty for repeating tokens
    )
gen_time = time.time() - start_time

# --- Step 3: Decode (token IDs -> text) ---
print(f"\n--- Step 3: Decoding ---")

# The output includes the input tokens + generated tokens
generated_ids = outputs[0].tolist()
generated_tokens = tokenizer.convert_ids_to_tokens(generated_ids)

print(f"  Total tokens (input + generated): {len(generated_ids)}")
print(f"  New tokens generated: {len(generated_ids) - len(token_ids)}")
print(f"  Generation time: {gen_time:.2f}s")
print(f"  Speed: {(len(generated_ids) - len(token_ids)) / gen_time:.1f} tokens/sec")

# Decode to human-readable text
full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(f"\n--- Final Output ---")
print(f"  {full_text}")

# =====================================================================
# PART 4: Multiple prompts
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 4: Trying Multiple Prompts")
print("=" * 70)

prompts = [
    "Artificial intelligence will change the world because",
    "The difference between a neural network and a human brain is",
    "In the year 2030, computers will be able to",
    "The best advice for someone learning machine learning is to",
]

# Set pad token if not set (some models don't have one by default)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

for prompt in prompts:
    print(f"\nPrompt: '{prompt}'")

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=60,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Output: {text}")
    print("-" * 50)

# =====================================================================
# PART 5: Greedy vs Sampling comparison
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 5: Greedy vs Sampling (same prompt, different strategies)")
print("=" * 70)

prompt = "Once upon a time in a land far away"
inputs = tokenizer(prompt, return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}

# Greedy decoding -- always picks the most probable next token
print(f"\nPrompt: '{prompt}'")
print(f"\n--- Greedy Decoding (deterministic) ---")
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=40,
        do_sample=False,  # Greedy -- always pick top-1 token
    )
print(f"  {tokenizer.decode(outputs[0], skip_special_tokens=True)}")

# Sampling with different temperatures
for temp in [0.3, 0.7, 1.0, 1.5]:
    print(f"\n--- Sampling (temperature={temp}) ---")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=40,
            do_sample=True,
            temperature=temp,
            top_p=0.95,
        )
    print(f"  {tokenizer.decode(outputs[0], skip_special_tokens=True)}")

print("\n" + "=" * 70)
print("DONE! You've loaded a model and generated text with different strategies.")
print("\nKey observations:")
print("  - Greedy decoding is deterministic (same output every time)")
print("  - Low temperature (0.3) = focused, repetitive")
print("  - Medium temperature (0.7) = good balance of quality and variety")
print("  - High temperature (1.5) = creative but potentially incoherent")
print("=" * 70)
