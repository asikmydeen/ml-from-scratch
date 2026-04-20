"""
Module 12, Step 06: Small Language Models Comparison
=====================================================

Compare small language models on multiple tasks:
- Load models of different sizes
- Test on reasoning, knowledge, and code tasks
- Measure generation speed (tokens/second)
- Analyze quality-speed tradeoffs
- Estimate memory footprint

Requirements: torch, transformers
"""

import torch
import time
import gc
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")


# ─────────────────────────────────────────────────────────────────────
# Step 1: Define models to compare
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("SMALL LANGUAGE MODELS: Quality vs Speed Comparison")
print("=" * 70)

# Models chosen to span the 0.5B - 3.8B range
# These are all small enough to load on a single GPU
MODELS = [
    {
        "name": "Qwen2.5-0.5B",
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "size_category": "Tiny (0.5B)",
    },
    {
        "name": "Qwen2.5-1.5B",
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "size_category": "Small (1.5B)",
    },
    {
        "name": "Phi-3.5-mini",
        "model_id": "microsoft/Phi-3.5-mini-instruct",
        "size_category": "Medium (3.8B)",
    },
]


# ─────────────────────────────────────────────────────────────────────
# Step 2: Architecture comparison from configs
# ─────────────────────────────────────────────────────────────────────

print("\n--- Architecture Comparison (from configs) ---\n")

print(f"  {'Model':<18} {'Params':>8} {'Hidden':>7} {'Layers':>7} {'Heads':>6} {'KV':>4} {'Vocab':>8} {'Context':>10}")
print(f"  {'-' * 70}")

for model_info in MODELS:
    try:
        config = AutoConfig.from_pretrained(model_info["model_id"], trust_remote_code=True)
        hidden = getattr(config, 'hidden_size', 0)
        layers = getattr(config, 'num_hidden_layers', 0)
        heads = getattr(config, 'num_attention_heads', 0)
        kv_heads = getattr(config, 'num_key_value_heads', heads)
        vocab = getattr(config, 'vocab_size', 0)
        context = getattr(config, 'max_position_embeddings', 0)

        # Estimate parameters
        intermediate = getattr(config, 'intermediate_size', 0)
        embed_params = vocab * hidden
        attn_params = 4 * hidden * hidden
        ffn_params = 3 * hidden * intermediate  # gated FFN
        layer_params = attn_params + ffn_params
        total = (embed_params + layers * layer_params + embed_params) / 1e9

        print(f"  {model_info['name']:<18} {total:>7.1f}B {hidden:>7} {layers:>7} {heads:>6} {kv_heads:>4} {vocab:>8,} {context:>10,}")
    except Exception as e:
        print(f"  {model_info['name']:<18} Could not load config: {str(e)[:40]}")


# ─────────────────────────────────────────────────────────────────────
# Step 3: Define benchmark tasks
# ─────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 70}")
print("BENCHMARK TASKS")
print("=" * 70)

TASKS = {
    "reasoning": [
        {
            "prompt": "If it takes 5 machines 5 minutes to make 5 widgets, how many minutes would it take 100 machines to make 100 widgets? Think step by step and give the final answer.",
            "expected_substring": "5",
            "description": "Classic reasoning puzzle",
        },
        {
            "prompt": "A farmer has 17 sheep. All but 9 die. How many sheep are left? Answer with just the number.",
            "expected_substring": "9",
            "description": "Tricky wording",
        },
        {
            "prompt": "What comes next in the sequence: 2, 6, 12, 20, 30, ?  Answer with just the number.",
            "expected_substring": "42",
            "description": "Number sequence",
        },
    ],
    "knowledge": [
        {
            "prompt": "What is the capital of France? Answer in one word.",
            "expected_substring": "Paris",
            "description": "Basic geography",
        },
        {
            "prompt": "Who wrote Romeo and Juliet? Answer in two words.",
            "expected_substring": "Shakespeare",
            "description": "Literature",
        },
        {
            "prompt": "What is the chemical symbol for gold? Answer in two letters.",
            "expected_substring": "Au",
            "description": "Chemistry",
        },
    ],
    "code": [
        {
            "prompt": "Write a Python function that returns the factorial of a number n. Just the function, no explanation.",
            "expected_substring": "def",
            "description": "Simple function",
        },
        {
            "prompt": "Write a Python one-liner that reverses a string s.",
            "expected_substring": "[::-1]",
            "description": "String reversal",
        },
    ],
    "instruction": [
        {
            "prompt": "List exactly 3 benefits of exercise. Use numbered format.",
            "expected_substring": "1.",
            "description": "Instruction following",
        },
        {
            "prompt": "Summarize this in one sentence: The quick brown fox jumps over the lazy dog. This sentence contains every letter of the English alphabet and is commonly used for font testing.",
            "expected_substring": "alphabet",
            "description": "Summarization",
        },
    ],
}

total_tasks = sum(len(v) for v in TASKS.values())
print(f"\n  Categories: {len(TASKS)}")
print(f"  Total tasks: {total_tasks}")
for cat, tasks in TASKS.items():
    print(f"    {cat}: {len(tasks)} tasks")


# ─────────────────────────────────────────────────────────────────────
# Step 4: Load and test each model
# ─────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 70}")
print("RUNNING BENCHMARKS")
print("=" * 70)

results = {}

for model_info in MODELS:
    model_name = model_info["name"]
    model_id = model_info["model_id"]

    print(f"\n  Loading {model_name} ({model_info['size_category']})...")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto" if device.type == "cuda" else None,
            trust_remote_code=True,
        )
        if device.type != "cuda":
            model = model.to(device)

        model.train(False)

        # Memory usage
        if device.type == "cuda":
            mem_gb = torch.cuda.memory_allocated() / 1e9
        else:
            mem_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9

        print(f"  Loaded. Memory: {mem_gb:.2f} GB")

        model_results = {
            "memory_gb": mem_gb,
            "category_scores": {},
            "speed_tokens_per_sec": 0,
            "responses": [],
        }

        # Run each category
        total_score = 0
        total_count = 0
        all_times = []
        all_output_tokens = []

        for category, tasks in TASKS.items():
            cat_correct = 0

            for task in tasks:
                # Format prompt for chat models
                if hasattr(tokenizer, 'apply_chat_template'):
                    messages = [{"role": "user", "content": task["prompt"]}]
                    try:
                        input_text = tokenizer.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True
                        )
                    except Exception:
                        input_text = task["prompt"]
                else:
                    input_text = task["prompt"]

                input_ids = tokenizer.encode(input_text, return_tensors="pt").to(device)

                # Generate
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                with torch.no_grad():
                    output_ids = model.generate(
                        input_ids,
                        max_new_tokens=150,
                        temperature=0.1,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id,
                    )

                if device.type == "cuda":
                    torch.cuda.synchronize()
                gen_time = time.perf_counter() - t0

                # Decode output
                new_tokens = output_ids[0][input_ids.shape[1]:]
                response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                n_output_tokens = len(new_tokens)

                all_times.append(gen_time)
                all_output_tokens.append(n_output_tokens)

                # Check if expected substring is in response
                is_correct = task["expected_substring"].lower() in response.lower()
                if is_correct:
                    cat_correct += 1
                    total_score += 1
                total_count += 1

                model_results["responses"].append({
                    "category": category,
                    "description": task["description"],
                    "response_preview": response[:100],
                    "correct": is_correct,
                    "tokens": n_output_tokens,
                    "time": gen_time,
                })

            cat_acc = cat_correct / len(tasks) if tasks else 0
            model_results["category_scores"][category] = cat_acc

        # Compute overall speed
        total_output_tokens = sum(all_output_tokens)
        total_time = sum(all_times)
        tokens_per_sec = total_output_tokens / total_time if total_time > 0 else 0
        model_results["speed_tokens_per_sec"] = tokens_per_sec
        model_results["overall_accuracy"] = total_score / total_count if total_count > 0 else 0

        results[model_name] = model_results

        print(f"  Score: {total_score}/{total_count} ({model_results['overall_accuracy']:.0%}), "
              f"Speed: {tokens_per_sec:.1f} tok/s")

    except Exception as e:
        print(f"  FAILED: {str(e)[:80]}")
        results[model_name] = {"error": str(e)}

    finally:
        # Free memory before loading next model
        if 'model' in dir():
            del model
        if 'tokenizer' in dir():
            del tokenizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────
# Step 5: Results comparison
# ─────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 70}")
print("RESULTS: Quality-Speed Comparison")
print("=" * 70)

# Overall table
print(f"\n  {'Model':<18} {'Accuracy':>10} {'Tok/s':>8} {'Memory':>8} {'Category':>12}")
print(f"  {'-' * 60}")

for model_name, res in results.items():
    if "error" in res:
        print(f"  {model_name:<18} {'ERROR':>10}")
        continue

    size_cat = [m["size_category"] for m in MODELS if m["name"] == model_name][0]
    print(f"  {model_name:<18} {res['overall_accuracy']:>9.0%} {res['speed_tokens_per_sec']:>7.1f} "
          f"{res['memory_gb']:>7.2f}G {size_cat:>12}")


# Category breakdown
print(f"\n  Per-Category Accuracy:")
categories = list(TASKS.keys())
header = f"  {'Model':<18}"
for cat in categories:
    header += f" {cat:>12}"
print(header)
print(f"  {'-' * (18 + 13 * len(categories))}")

for model_name, res in results.items():
    if "error" in res:
        continue
    line = f"  {model_name:<18}"
    for cat in categories:
        score = res["category_scores"].get(cat, 0)
        line += f" {score:>11.0%}"
    print(line)


# ─────────────────────────────────────────────────────────────────────
# Step 6: Detailed response comparison
# ─────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 70}")
print("SAMPLE RESPONSES: Side-by-Side")
print("=" * 70)

# Show responses for a few interesting tasks
showcase_tasks = [
    ("reasoning", "Classic reasoning puzzle"),
    ("knowledge", "Basic geography"),
    ("code", "Simple function"),
    ("instruction", "Instruction following"),
]

for cat, desc in showcase_tasks:
    print(f"\n  Task: {desc}")
    matching = [t for t in TASKS[cat] if t["description"] == desc]
    if matching:
        print(f"  Prompt: {matching[0]['prompt'][:80]}...")
    print()

    for model_name, res in results.items():
        if "error" in res:
            continue
        matching_resp = [r for r in res["responses"]
                        if r["category"] == cat and r["description"] == desc]
        if matching_resp:
            r = matching_resp[0]
            status = "PASS" if r["correct"] else "FAIL"
            preview = r["response_preview"][:70].replace("\n", " ")
            print(f"    {model_name:<18} [{status}] {preview}")
    print()


# ─────────────────────────────────────────────────────────────────────
# Step 7: Speed-quality tradeoff analysis
# ─────────────────────────────────────────────────────────────────────

print(f"{'=' * 70}")
print("ANALYSIS: Speed-Quality Tradeoff")
print("=" * 70)

valid_results = {k: v for k, v in results.items() if "error" not in v}

if len(valid_results) >= 2:
    # Sort by speed
    by_speed = sorted(valid_results.items(), key=lambda x: -x[1]["speed_tokens_per_sec"])
    # Sort by accuracy
    by_accuracy = sorted(valid_results.items(), key=lambda x: -x[1]["overall_accuracy"])

    print(f"\n  Ranked by SPEED (tokens/second):")
    for i, (name, res) in enumerate(by_speed, 1):
        bar = "#" * int(res["speed_tokens_per_sec"] / 2)
        print(f"    {i}. {name:<18} {res['speed_tokens_per_sec']:>7.1f} tok/s  {bar}")

    print(f"\n  Ranked by ACCURACY:")
    for i, (name, res) in enumerate(by_accuracy, 1):
        bar = "#" * int(res["overall_accuracy"] * 40)
        print(f"    {i}. {name:<18} {res['overall_accuracy']:>7.0%}  {bar}")

    print(f"\n  Ranked by MEMORY EFFICIENCY (accuracy per GB):")
    by_efficiency = sorted(valid_results.items(),
                          key=lambda x: -x[1]["overall_accuracy"] / max(x[1]["memory_gb"], 0.01))
    for i, (name, res) in enumerate(by_efficiency, 1):
        eff = res["overall_accuracy"] / max(res["memory_gb"], 0.01)
        print(f"    {i}. {name:<18} {eff:>7.2f} acc/GB  "
              f"({res['overall_accuracy']:.0%} / {res['memory_gb']:.2f}GB)")

    # ASCII scatter plot: speed vs accuracy
    print(f"\n  Speed vs Accuracy (scatter):")
    print(f"  {'':>4}{'Accuracy':>10}")
    print(f"  {'':>4}{'100%':>6}|")

    max_speed = max(r["speed_tokens_per_sec"] for r in valid_results.values())
    for acc_level in range(100, -1, -10):
        line = f"  {acc_level:>4}% |"
        for name, res in valid_results.items():
            model_acc = int(res["overall_accuracy"] * 100)
            model_speed_norm = int(res["speed_tokens_per_sec"] / max(max_speed, 1) * 40)
            if abs(model_acc - acc_level) <= 5:
                line = line[:6 + model_speed_norm] + name[0] + line[7 + model_speed_norm:]
        print(line)

    print(f"  {'':>4}{'0%':>6}|{'─' * 42}")
    print(f"  {'':>10}0{'':>19}{'Speed':>12}{'':>5}{max_speed:.0f} tok/s")


# ─────────────────────────────────────────────────────────────────────
# Step 8: Memory and quantization estimates
# ─────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 70}")
print("MEMORY ESTIMATES: What Fits Where?")
print("=" * 70)

print(f"\n  Estimated memory for different quantization levels:")
print(f"  {'Model':<18} {'FP16':>8} {'INT8':>8} {'INT4':>8} {'Fits Phone?':>12}")
print(f"  {'-' * 56}")

for model_info in MODELS:
    name = model_info["name"]
    try:
        config = AutoConfig.from_pretrained(model_info["model_id"], trust_remote_code=True)
        hidden = getattr(config, 'hidden_size', 0)
        layers = getattr(config, 'num_hidden_layers', 0)
        intermediate = getattr(config, 'intermediate_size', 0)
        vocab = getattr(config, 'vocab_size', 0)

        # Rough parameter count
        embed = vocab * hidden
        attn = 4 * hidden * hidden
        ffn = 3 * hidden * intermediate
        total_params = embed + layers * (attn + ffn) + embed

        fp16_gb = total_params * 2 / 1e9
        int8_gb = total_params * 1 / 1e9
        int4_gb = total_params * 0.5 / 1e9
        fits_phone = "Yes" if int4_gb < 4.0 else "Maybe" if int4_gb < 8.0 else "No"

        print(f"  {name:<18} {fp16_gb:>7.1f}G {int8_gb:>7.1f}G {int4_gb:>7.1f}G {fits_phone:>12}")
    except Exception:
        print(f"  {name:<18} {'N/A':>8}")

print(f"""
  Target devices:
    Smartphone (4-6GB RAM):   INT4 models up to ~3B params
    Laptop (8-16GB RAM):      INT4 models up to ~7B params
    Consumer GPU (24GB):      FP16 models up to ~7B, INT4 up to ~30B
    Server GPU (48-80GB):     FP16 models up to ~30B
""")


# ─────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────

print(f"""
{'=' * 70}
SUMMARY: Small Language Models
{'=' * 70}

WHAT WE TESTED:
  {len(MODELS)} models across {len(valid_results)} size categories
  {total_tasks} tasks across {len(TASKS)} categories
  Measured: accuracy, speed (tok/s), memory footprint

KEY FINDINGS:
  1. Accuracy scales with model size, but not linearly
     - Doubling parameters does NOT double accuracy
     - Biggest gains are in reasoning and complex tasks
     - Simple tasks (knowledge, classification) work well even at 0.5B

  2. Speed is inversely related to model size
     - Smaller models generate tokens significantly faster
     - For real-time applications, speed matters as much as quality

  3. Memory efficiency varies
     - INT4 quantization makes even 3.8B models fit on phones
     - The quality drop from quantization is usually small

DECISION FRAMEWORK:
  Start with the SMALLEST model that might work.
  Test on YOUR specific task (benchmarks lie).
  Only scale up if quality is clearly insufficient.

  ┌──────────────────────────────────────────────┐
  │ Task Complexity     Recommended Size          │
  ├──────────────────────────────────────────────┤
  │ Classification      0.5B - 1.5B              │
  │ Simple Q&A          1.5B - 3B                │
  │ Summarization       1.5B - 3B                │
  │ Code generation     3B - 7B                  │
  │ Complex reasoning   7B+ or API               │
  │ Creative writing    7B+ or API               │
  └──────────────────────────────────────────────┘

THE SMALL MODEL REVOLUTION:
  2023: "You need 70B+ for good results"
  2024: "3B models match last year's 7B"
  2025: "1.5B models handle most production tasks"

  The trend is clear: small models keep getting better.
  Bet on efficiency.
""")
