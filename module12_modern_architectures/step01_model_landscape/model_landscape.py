"""
Module 12, Step 01: The 2024-2026 Model Landscape
====================================================

Compare model families by loading their configurations from HuggingFace.
For each model: parameter count, hidden size, layers, heads, vocab size,
context length, and architecture type.

Requirements: transformers
"""

from transformers import AutoConfig
import time

# ─────────────────────────────────────────────────────────────────────
# Models to compare (using their HuggingFace config IDs)
# These are model configs — we only download the config JSON, not weights
# ─────────────────────────────────────────────────────────────────────

MODELS = {
    # Meta Llama family
    "Llama-3.2-1B": "meta-llama/Llama-3.2-1B",
    "Llama-3.2-3B": "meta-llama/Llama-3.2-3B",
    "Llama-3.1-8B": "meta-llama/Llama-3.1-8B",

    # Mistral
    "Mistral-7B-v0.3": "mistralai/Mistral-7B-v0.3",

    # Microsoft Phi
    "Phi-3.5-mini (3.8B)": "microsoft/Phi-3.5-mini-instruct",

    # Google Gemma
    "Gemma-2-2B": "google/gemma-2-2b",
    "Gemma-2-9B": "google/gemma-2-9b",

    # Alibaba Qwen
    "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B",
    "Qwen2.5-7B": "Qwen/Qwen2.5-7B",

    # Smaller / efficient models
    "SmolLM2-1.7B": "HuggingFaceTB/SmolLM2-1.7B",
}

print("=" * 90)
print("THE 2024-2026 MODEL LANDSCAPE: Architecture Comparison")
print("=" * 90)
print("\nLoading model configurations from HuggingFace...")
print("(Only downloading config.json, not model weights)\n")

# ─────────────────────────────────────────────────────────────────────
# Load configs and extract architecture details
# ─────────────────────────────────────────────────────────────────────

model_data = []

for display_name, model_id in MODELS.items():
    try:
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)

        # Extract common fields (different models use different names)
        hidden_size = getattr(config, 'hidden_size', getattr(config, 'n_embd', 0))
        num_layers = getattr(config, 'num_hidden_layers', getattr(config, 'n_layer', 0))
        num_heads = getattr(config, 'num_attention_heads', getattr(config, 'n_head', 0))
        num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
        intermediate = getattr(config, 'intermediate_size', getattr(config, 'n_inner', 0))
        vocab_size = getattr(config, 'vocab_size', 0)
        max_position = getattr(config, 'max_position_embeddings',
                              getattr(config, 'n_positions', 0))
        model_type = getattr(config, 'model_type', 'unknown')

        # Estimate parameter count
        # Approximate: embedding + transformer layers + output
        embed_params = vocab_size * hidden_size  # token embeddings
        # Each layer: self-attn (4 * h^2 for Q/K/V/O) + FFN (2 * h * intermediate) + norms
        attn_params = 4 * hidden_size * hidden_size  # approximate (ignoring GQA savings)
        ffn_params = 2 * hidden_size * intermediate   # up + down projections
        # Some models use gated FFN with 3 projections
        if hasattr(config, 'hidden_act') and 'silu' in str(getattr(config, 'hidden_act', '')):
            ffn_params = 3 * hidden_size * intermediate  # gated FFN
        layer_params = attn_params + ffn_params
        total_params = embed_params + num_layers * layer_params + embed_params  # +output layer

        # Determine attention type
        if num_kv_heads == 1:
            attn_type = "MQA"
        elif num_kv_heads < num_heads:
            attn_type = f"GQA({num_kv_heads})"
        else:
            attn_type = "MHA"

        data = {
            "name": display_name,
            "model_type": model_type,
            "hidden": hidden_size,
            "layers": num_layers,
            "heads": num_heads,
            "kv_heads": num_kv_heads,
            "attn_type": attn_type,
            "intermediate": intermediate,
            "vocab": vocab_size,
            "context": max_position,
            "est_params_B": total_params / 1e9,
        }

        model_data.append(data)
        print(f"  Loaded: {display_name} ({model_type})")

    except Exception as e:
        print(f"  Failed: {display_name} — {str(e)[:60]}")

print()


# ─────────────────────────────────────────────────────────────────────
# Print comparison tables
# ─────────────────────────────────────────────────────────────────────

# Table 1: Size and Architecture
print("=" * 90)
print("TABLE 1: Model Size and Architecture")
print("=" * 90)
header = f"{'Model':<22} {'Type':<12} {'Params':>8} {'Hidden':>7} {'Layers':>7} {'Heads':>6} {'Attn':>10}"
print(header)
print("-" * 90)

for d in sorted(model_data, key=lambda x: x['est_params_B']):
    print(f"{d['name']:<22} {d['model_type']:<12} {d['est_params_B']:>7.1f}B {d['hidden']:>7} {d['layers']:>7} {d['heads']:>6} {d['attn_type']:>10}")

# Table 2: Context and Vocabulary
print(f"\n{'=' * 90}")
print("TABLE 2: Context Length and Vocabulary")
print("=" * 90)
header = f"{'Model':<22} {'Vocab':>8} {'Context':>10} {'FFN Size':>10} {'KV Heads':>9}"
print(header)
print("-" * 90)

for d in sorted(model_data, key=lambda x: x['est_params_B']):
    ctx_str = f"{d['context']:,}" if d['context'] else "N/A"
    print(f"{d['name']:<22} {d['vocab']:>8,} {ctx_str:>10} {d['intermediate']:>10,} {d['kv_heads']:>9}")


# ─────────────────────────────────────────────────────────────────────
# Analysis: Architecture Trends
# ─────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 90}")
print("ANALYSIS: Architecture Trends Across Model Families")
print("=" * 90)

# Attention type distribution
attn_types = {}
for d in model_data:
    at = "GQA" if "GQA" in d['attn_type'] else d['attn_type']
    attn_types[at] = attn_types.get(at, 0) + 1

print(f"\n  Attention Type Distribution:")
for at, count in sorted(attn_types.items(), key=lambda x: -x[1]):
    bar = "#" * (count * 5)
    print(f"    {at:<8} {count:>2} models  {bar}")

# Vocabulary size ranges
vocabs = [d['vocab'] for d in model_data]
print(f"\n  Vocabulary Size Range:")
print(f"    Min: {min(vocabs):>10,} ({[d['name'] for d in model_data if d['vocab'] == min(vocabs)][0]})")
print(f"    Max: {max(vocabs):>10,} ({[d['name'] for d in model_data if d['vocab'] == max(vocabs)][0]})")
print(f"    Avg: {sum(vocabs)/len(vocabs):>10,.0f}")

# Context length ranges
contexts = [d['context'] for d in model_data if d['context'] > 0]
if contexts:
    print(f"\n  Context Length Range:")
    print(f"    Min: {min(contexts):>10,} tokens")
    print(f"    Max: {max(contexts):>10,} tokens")

# Hidden size vs params
print(f"\n  Hidden Size vs Parameter Count:")
for d in sorted(model_data, key=lambda x: x['est_params_B']):
    ratio = d['hidden'] / (d['est_params_B'] * 1e9) * 1e6
    bar = "#" * int(d['est_params_B'] * 5)
    print(f"    {d['name']:<22} h={d['hidden']:<5} params={d['est_params_B']:.1f}B  {bar}")

# Efficiency analysis: params per layer
print(f"\n  Efficiency: Parameters per Layer")
for d in sorted(model_data, key=lambda x: x['est_params_B']):
    params_per_layer = (d['est_params_B'] * 1e9) / d['layers'] / 1e6
    print(f"    {d['name']:<22} {params_per_layer:>8.1f}M params/layer")


# ─────────────────────────────────────────────────────────────────────
# Recommendations
# ─────────────────────────────────────────────────────────────────────

print(f"""

{'=' * 90}
MODEL SELECTION GUIDE
{'=' * 90}

USE CASE                          RECOMMENDED MODELS              REASON
─────────────────────────────────────────────────────────────────────────────
Mobile / Edge (< 4GB)             Phi-3-mini, Gemma-2-2B          Small, capable
Laptop inference (8-16GB)         Llama-3.1-8B, Mistral-7B        Good quality/size
Server inference (24-48GB)        Qwen2.5-7B, Gemma-2-9B          Strong reasoning
Maximum quality (80GB+)           Llama-3.1-70B, Qwen-72B         Near-frontier
API (no hardware)                 GPT-4o, Claude 3.5, Gemini      Frontier quality

KEY TRENDS (2024-2026):
  1. GQA is now standard (fewer KV heads = faster inference)
  2. RoPE dominates positional encoding (enables context extension)
  3. Vocabulary sizes are growing (32K -> 128K -> 256K)
  4. Context lengths expanding rapidly (4K -> 128K -> 1M+)
  5. Small models (1-3B) are increasingly viable for production
  6. MoE enables larger capacity without proportional compute cost

HOW TO EVALUATE A NEW MODEL:
  1. Check the model card for benchmarks (MMLU, HumanEval, GSM8K)
  2. Compare to models of similar size (not frontier models)
  3. Test on YOUR specific task (benchmarks != your use case)
  4. Measure latency and throughput on your hardware
  5. Check the license (commercial use? modifications allowed?)

NEXT STEP: In step02, we'll dive deep into Mixture-of-Experts —
the architecture trick that lets models be large without being slow.
""")
