"""
Module 05, Step 02: Preparing Data for Supervised Fine-Tuning
=============================================================

This script demonstrates how to prepare instruction-response data
for SFT training:
  1. Load a raw instruction dataset
  2. Format with chat templates
  3. Handle edge cases
  4. Save in the right format

Data quality is THE most important factor in SFT.
"""

from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
import json
import os
import tempfile

# =====================================================================
# PART 1: Understanding SFT Data Formats
# =====================================================================

print("=" * 70)
print("PART 1: SFT Data Formats")
print("=" * 70)

# The three common instruction data formats:

# Format 1: Alpaca-style (instruction / input / output)
alpaca_example = {
    "instruction": "Summarize the following text in one sentence.",
    "input": "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed.",
    "output": "Machine learning is an AI approach where systems automatically learn from data rather than following explicit rules."
}

# Format 2: Conversation-style (messages list)
conversation_example = {
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."},
    ]
}

# Format 3: Simple prompt-completion
simple_example = {
    "prompt": "Translate 'Hello' to French.",
    "completion": "Bonjour"
}

print("\nFormat 1 - Alpaca-style:")
print(f"  instruction: {alpaca_example['instruction']}")
print(f"  input: {alpaca_example['input'][:60]}...")
print(f"  output: {alpaca_example['output'][:60]}...")

print(f"\nFormat 2 - Conversation-style:")
for msg in conversation_example["messages"]:
    print(f"  [{msg['role']}]: {msg['content']}")

print(f"\nFormat 3 - Prompt-Completion:")
print(f"  prompt: {simple_example['prompt']}")
print(f"  completion: {simple_example['completion']}")

# =====================================================================
# PART 2: Creating a Custom Instruction Dataset
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 2: Creating a Custom Instruction Dataset")
print("=" * 70)

# Let's create a small instruction dataset for demonstration
raw_data = [
    {
        "instruction": "Explain what a neural network is in simple terms.",
        "input": "",
        "output": "A neural network is a computer program inspired by the human brain. It consists of layers of connected nodes (neurons) that process information. Data flows through these layers, and the network learns patterns by adjusting the strength of connections between nodes. This allows it to make predictions or decisions based on new data it hasn't seen before."
    },
    {
        "instruction": "Convert the following temperature from Celsius to Fahrenheit.",
        "input": "37 degrees Celsius",
        "output": "37 degrees Celsius is equal to 98.6 degrees Fahrenheit. The formula is: F = (C x 9/5) + 32 = (37 x 9/5) + 32 = 66.6 + 32 = 98.6 F."
    },
    {
        "instruction": "Write a Python function that checks if a number is prime.",
        "input": "",
        "output": "```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```\nThis function checks divisibility up to the square root of n, which is efficient because if n has a factor larger than its square root, it must also have one smaller."
    },
    {
        "instruction": "Classify the sentiment of the following review.",
        "input": "The food was absolutely delicious and the service was impeccable. I would highly recommend this restaurant to anyone looking for a wonderful dining experience.",
        "output": "Positive. The review uses strongly positive language ('absolutely delicious', 'impeccable', 'highly recommend', 'wonderful') and expresses satisfaction with both the food and service."
    },
    {
        "instruction": "What are the three laws of thermodynamics?",
        "input": "",
        "output": "The three laws of thermodynamics are:\n\n1. First Law (Conservation of Energy): Energy cannot be created or destroyed, only transformed from one form to another. The total energy of an isolated system remains constant.\n\n2. Second Law (Entropy): In any natural process, the total entropy of an isolated system always increases over time. Heat flows naturally from hot to cold objects, not the reverse.\n\n3. Third Law (Absolute Zero): As temperature approaches absolute zero (0 Kelvin / -273.15 C), the entropy of a perfect crystal approaches zero. It is impossible to reach absolute zero in a finite number of steps."
    },
    {
        "instruction": "Summarize this text in bullet points.",
        "input": "Python is a high-level programming language known for its simplicity and readability. It was created by Guido van Rossum and first released in 1991. Python supports multiple programming paradigms including procedural, object-oriented, and functional programming. It has a large standard library and a vibrant ecosystem of third-party packages.",
        "output": "- Python is a high-level language focused on simplicity and readability\n- Created by Guido van Rossum, released in 1991\n- Supports procedural, object-oriented, and functional paradigms\n- Has extensive standard library and third-party package ecosystem"
    },
    {
        "instruction": "Fix the grammatical errors in this sentence.",
        "input": "Me and him went to the store yesterday and buyed some grocerys.",
        "output": "He and I went to the store yesterday and bought some groceries.\n\nCorrections made:\n- 'Me and him' -> 'He and I' (subject pronouns)\n- 'buyed' -> 'bought' (correct past tense of 'buy')\n- 'grocerys' -> 'groceries' (correct spelling)"
    },
    {
        "instruction": "Explain the difference between a list and a tuple in Python.",
        "input": "",
        "output": "Lists and tuples are both sequence types in Python, but they differ in key ways:\n\n- Mutability: Lists are mutable (can be changed after creation), while tuples are immutable (cannot be changed).\n- Syntax: Lists use square brackets [1, 2, 3], tuples use parentheses (1, 2, 3).\n- Performance: Tuples are slightly faster and use less memory than lists.\n- Use cases: Lists for collections that change, tuples for fixed collections (like coordinates or database records)."
    },
]

print(f"Created {len(raw_data)} instruction examples")
for i, item in enumerate(raw_data):
    has_input = "yes" if item["input"] else "no"
    print(f"  [{i}] instruction='{item['instruction'][:50]}...' has_input={has_input}")

# =====================================================================
# PART 3: Formatting with Chat Templates
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 3: Formatting with Chat Templates")
print("=" * 70)

# Method 1: Alpaca format (simple, widely used)
def format_alpaca(example):
    """Format an example in Alpaca style."""
    if example["input"]:
        text = (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Input:\n{example['input']}\n\n"
            f"### Response:\n{example['output']}"
        )
    else:
        text = (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Response:\n{example['output']}"
        )
    return text

# Method 2: ChatML format (structured, used by many modern models)
def format_chatml(example):
    """Format an example in ChatML style."""
    user_content = example["instruction"]
    if example["input"]:
        user_content += f"\n\n{example['input']}"

    text = (
        f"<|im_start|>system\n"
        f"You are a helpful, accurate, and concise assistant.<|im_end|>\n"
        f"<|im_start|>user\n"
        f"{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n"
        f"{example['output']}<|im_end|>"
    )
    return text

# Method 3: Using HuggingFace tokenizer's chat template
def format_with_tokenizer(example, tokenizer):
    """Format using the tokenizer's built-in chat template."""
    user_content = example["instruction"]
    if example["input"]:
        user_content += f"\n\n{example['input']}"

    messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": example["output"]},
    ]

    # apply_chat_template returns the formatted string
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        return text
    except Exception:
        # Fallback if tokenizer doesn't have a chat template
        return format_alpaca(example)

# Show all three formats for the same example
example = raw_data[0]
print(f"\n--- Alpaca Format ---")
print(format_alpaca(example)[:300])

print(f"\n--- ChatML Format ---")
print(format_chatml(example)[:300])

# Try tokenizer-based format
print(f"\n--- Tokenizer Chat Template ---")
try:
    tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    formatted = format_with_tokenizer(example, tok)
    print(formatted[:300])
except Exception:
    tok = AutoTokenizer.from_pretrained("gpt2")
    print("(Gemma tokenizer not available, using Alpaca format as fallback)")
    print(format_alpaca(example)[:300])

# =====================================================================
# PART 4: Creating the Final Dataset
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 4: Creating and Saving the Final Dataset")
print("=" * 70)

# Format all examples
formatted_data = []
for item in raw_data:
    formatted_data.append({
        "text": format_alpaca(item),
        "instruction": item["instruction"],
        "input": item["input"],
        "output": item["output"],
    })

# Create a HuggingFace Dataset
sft_dataset = Dataset.from_list(formatted_data)
print(f"\nCreated dataset: {sft_dataset}")
print(f"Columns: {sft_dataset.column_names}")

# Show the formatted text
print(f"\n--- Example formatted text ---")
print(sft_dataset[0]["text"][:400])
print("...")

# Save to disk
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sft_data")
os.makedirs(output_dir, exist_ok=True)

# Save as JSONL (most common format for SFT)
jsonl_path = os.path.join(output_dir, "sft_train.jsonl")
with open(jsonl_path, "w") as f:
    for item in formatted_data:
        f.write(json.dumps(item) + "\n")
print(f"\nSaved to: {jsonl_path}")

# Also save as a HuggingFace dataset
sft_dataset.save_to_disk(os.path.join(output_dir, "sft_dataset"))
print(f"Saved HF dataset to: {output_dir}/sft_dataset")

# =====================================================================
# PART 5: Loading a Real SFT Dataset from the Hub
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 5: Loading a Real SFT Dataset (Alpaca)")
print("=" * 70)

# Load the Alpaca dataset (52K instruction examples)
print("\nLoading tatsu-lab/alpaca dataset...")
try:
    alpaca = load_dataset("tatsu-lab/alpaca", split="train")
    print(f"  Total examples: {len(alpaca):,}")
    print(f"  Columns: {alpaca.column_names}")

    # Show some examples
    print(f"\n--- First 3 examples ---")
    for i in range(3):
        ex = alpaca[i]
        print(f"\n  [{i}] Instruction: {ex['instruction'][:80]}...")
        if ex.get("input"):
            print(f"      Input: {ex['input'][:60]}...")
        print(f"      Output: {ex['output'][:80]}...")

    # Statistics
    has_input = sum(1 for ex in alpaca if ex.get("input", "").strip())
    no_input = len(alpaca) - has_input
    print(f"\n  Examples with input context: {has_input:,}")
    print(f"  Examples without input: {no_input:,}")

    # Format a few examples
    print(f"\n--- Formatted Alpaca example ---")
    formatted = format_alpaca(alpaca[0])
    print(formatted[:300])

except Exception as e:
    print(f"  Could not load Alpaca dataset: {e}")
    print("  This might require accepting the dataset terms on HuggingFace.")

# =====================================================================
# PART 6: Tokenization Statistics
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 6: Tokenization Statistics for SFT")
print("=" * 70)

# Understanding token counts is important for setting max_seq_length
tokenizer = AutoTokenizer.from_pretrained("gpt2")

print(f"\nToken length distribution of our custom dataset:")
lengths = []
for item in formatted_data:
    tokens = tokenizer.encode(item["text"])
    lengths.append(len(tokens))

print(f"  Min tokens: {min(lengths)}")
print(f"  Max tokens: {max(lengths)}")
print(f"  Mean tokens: {sum(lengths) / len(lengths):.0f}")
print(f"  Median tokens: {sorted(lengths)[len(lengths)//2]}")

# Show histogram
print(f"\n  Token length distribution:")
buckets = [0, 50, 100, 150, 200, 300, 500, 1000]
for i in range(len(buckets) - 1):
    count = sum(1 for l in lengths if buckets[i] <= l < buckets[i + 1])
    bar = "#" * (count * 5)
    print(f"  {buckets[i]:4d}-{buckets[i+1]:4d}: {count:3d} {bar}")

print(f"""
Setting max_seq_length:
  - Too short: truncates data, losing information
  - Too long: wastes GPU memory on padding
  - Good rule: set to 95th percentile of your token lengths
  - For our data: max_seq_length = {max(lengths) + 50} would be safe
""")

print("=" * 70)
print("DONE! Data is prepared for SFT training.")
print(f"  JSONL file: {jsonl_path}")
print(f"  HF dataset: {output_dir}/sft_dataset")
print("=" * 70)
