"""
Module 10, Step 02: Few-Shot Learning Demo
===========================================

Demonstrates few-shot learning for 3 tasks:
1. Sentiment Classification (Positive / Negative / Neutral)
2. Entity Extraction (Name, Date, Amount from text)
3. Format Conversion (unstructured text -> markdown table)

For each task, we test with 0, 1, 3, and 5 examples and measure accuracy.
This shows concretely how adding examples improves performance.

Requirements: transformers, torch
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import time
import json
import re

# ─────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────

MODEL_NAME = "microsoft/Phi-3.5-mini-instruct"
print(f"Loading model: {MODEL_NAME}")
start = time.time()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=100,
    do_sample=False,          # temperature=0 for deterministic outputs
    return_full_text=False,
)

print(f"Model loaded in {time.time() - start:.1f}s\n")


def generate(messages, max_tokens=100):
    """Generate a response from chat messages."""
    result = generator(messages, max_new_tokens=max_tokens)
    return result[0]["generated_text"].strip()


# ─────────────────────────────────────────────────────────────────────
# TASK 1: SENTIMENT CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("TASK 1: SENTIMENT CLASSIFICATION")
print("=" * 70)
print("\nGoal: Classify text as Positive, Negative, or Neutral")
print("We'll test with 0, 1, 3, and 5 examples.\n")

# Our example bank (used for few-shot demonstrations)
SENTIMENT_EXAMPLES = [
    ("This product exceeded all my expectations! Absolutely love it.", "Positive"),
    ("Terrible quality, broke after one day. Complete waste of money.", "Negative"),
    ("It arrived on time and works as described. Nothing special.", "Neutral"),
    ("Best purchase I've made this year, highly recommend to everyone!", "Positive"),
    ("Disappointing experience. Customer service was unhelpful and rude.", "Negative"),
]

# Test set with known correct answers
SENTIMENT_TEST = [
    ("The software is intuitive and the team is very responsive to feedback.", "Positive"),
    ("I regret buying this. The instructions are confusing and parts were missing.", "Negative"),
    ("It does what it says. Average quality for the price.", "Neutral"),
    ("Amazing quality and fast shipping! Will definitely buy again.", "Positive"),
    ("The product stopped working after a week. Very frustrated.", "Negative"),
    ("Received the item. It's functional.", "Neutral"),
    ("Not bad, but I expected better for the price point.", "Neutral"),
    ("This changed my daily workflow completely. Can't imagine going back!", "Positive"),
]


def build_sentiment_prompt(test_text, num_examples=0):
    """Build a sentiment classification prompt with N examples."""
    instruction = (
        "Classify the sentiment of the following text as exactly one of: "
        "Positive, Negative, or Neutral.\n"
        "Respond with ONLY the label, nothing else.\n"
    )

    # Add examples
    if num_examples > 0:
        instruction += "\nExamples:\n"
        for text, label in SENTIMENT_EXAMPLES[:num_examples]:
            instruction += f'Text: "{text}"\nSentiment: {label}\n\n'

    instruction += f'Text: "{test_text}"\nSentiment:'

    return [{"role": "user", "content": instruction}]


def extract_sentiment(response):
    """Extract the sentiment label from the model's response."""
    response_lower = response.lower().strip()
    # Look for the label in the first line
    first_line = response_lower.split("\n")[0].strip()
    if "positive" in first_line:
        return "Positive"
    elif "negative" in first_line:
        return "Negative"
    elif "neutral" in first_line:
        return "Neutral"
    # Fallback: check entire response
    if "positive" in response_lower:
        return "Positive"
    elif "negative" in response_lower:
        return "Negative"
    elif "neutral" in response_lower:
        return "Neutral"
    return "Unknown"


# Run sentiment classification with different numbers of examples
print(f"{'Test Text (truncated)':<50} {'True':>8} {'0-shot':>8} {'1-shot':>8} {'3-shot':>8} {'5-shot':>8}")
print("-" * 100)

shot_accuracies = {0: 0, 1: 0, 3: 0, 5: 0}

for test_text, true_label in SENTIMENT_TEST:
    row = f"{test_text[:48]:<50} {true_label:>8}"

    for n_shots in [0, 1, 3, 5]:
        messages = build_sentiment_prompt(test_text, num_examples=n_shots)
        response = generate(messages, max_tokens=10)
        predicted = extract_sentiment(response)
        correct = predicted == true_label
        if correct:
            shot_accuracies[n_shots] += 1
        marker = "+" if correct else "X"
        row += f" {predicted:>6}{marker:>2}"

    print(row)

# Print accuracy summary
total = len(SENTIMENT_TEST)
print(f"\n{'Accuracy Summary':}")
print(f"  Zero-shot (0 examples): {shot_accuracies[0]}/{total} = {shot_accuracies[0]/total*100:.0f}%")
print(f"  One-shot  (1 example):  {shot_accuracies[1]}/{total} = {shot_accuracies[1]/total*100:.0f}%")
print(f"  Few-shot  (3 examples): {shot_accuracies[3]}/{total} = {shot_accuracies[3]/total*100:.0f}%")
print(f"  Few-shot  (5 examples): {shot_accuracies[5]}/{total} = {shot_accuracies[5]/total*100:.0f}%")


# ─────────────────────────────────────────────────────────────────────
# TASK 2: ENTITY EXTRACTION
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("TASK 2: ENTITY EXTRACTION")
print("=" * 70)
print("\nGoal: Extract Name, Date, and Amount from transaction descriptions")
print("We'll test with 0, 1, 3, and 5 examples.\n")

EXTRACTION_EXAMPLES = [
    (
        "John Smith paid $450.00 on March 15, 2024 for consulting services.",
        '{"name": "John Smith", "amount": "$450.00", "date": "March 15, 2024"}'
    ),
    (
        "Payment of $1,200 received from Alice Johnson on 2024-01-20.",
        '{"name": "Alice Johnson", "amount": "$1,200", "date": "2024-01-20"}'
    ),
    (
        "On July 3rd, 2023, Bob Lee transferred $89.99 to the account.",
        '{"name": "Bob Lee", "amount": "$89.99", "date": "July 3rd, 2023"}'
    ),
    (
        "Maria Garcia submitted an expense of $2,500 dated December 1, 2023.",
        '{"name": "Maria Garcia", "amount": "$2,500", "date": "December 1, 2023"}'
    ),
    (
        "Invoice from David Chen for $175.50, issued on 2024-03-08.",
        '{"name": "David Chen", "amount": "$175.50", "date": "2024-03-08"}'
    ),
]

EXTRACTION_TEST = [
    (
        "Sarah Wilson made a payment of $320.00 on February 28, 2024.",
        {"name": "Sarah Wilson", "amount": "$320.00", "date": "February 28, 2024"}
    ),
    (
        "On 2024-04-15, James Brown was charged $99.99 for subscription renewal.",
        {"name": "James Brown", "amount": "$99.99", "date": "2024-04-15"}
    ),
    (
        "Receipt: $1,450 paid by Emma Davis, dated November 12, 2023.",
        {"name": "Emma Davis", "amount": "$1,450", "date": "November 12, 2023"}
    ),
    (
        "Michael Park transferred $67.25 to the vendor on June 5th, 2024.",
        {"name": "Michael Park", "amount": "$67.25", "date": "June 5th, 2024"}
    ),
]


def build_extraction_prompt(test_text, num_examples=0):
    """Build an entity extraction prompt with N examples."""
    instruction = (
        "Extract the name, amount, and date from the text below.\n"
        'Return ONLY valid JSON with keys: "name", "amount", "date".\n'
    )

    if num_examples > 0:
        instruction += "\nExamples:\n"
        for text, output in EXTRACTION_EXAMPLES[:num_examples]:
            instruction += f"Text: {text}\nOutput: {output}\n\n"

    instruction += f"Text: {test_text}\nOutput:"

    return [{"role": "user", "content": instruction}]


def parse_extraction(response, expected):
    """Check how many of the 3 fields the model got right."""
    # Try to parse JSON from the response
    correct = 0
    try:
        # Find JSON in the response
        json_match = re.search(r'\{[^}]+\}', response)
        if json_match:
            parsed = json.loads(json_match.group())
        else:
            parsed = json.loads(response.split("\n")[0])

        for key in ["name", "amount", "date"]:
            if key in parsed and expected[key].lower() in parsed[key].lower():
                correct += 1
    except (json.JSONDecodeError, KeyError, AttributeError):
        # If we can't parse JSON, check if fields appear in text
        for key in ["name", "amount", "date"]:
            if expected[key].lower() in response.lower():
                correct += 1

    return correct  # out of 3


print(f"{'Test Text (truncated)':<55} {'0-shot':>8} {'1-shot':>8} {'3-shot':>8} {'5-shot':>8}")
print("-" * 90)

extraction_scores = {0: 0, 1: 0, 3: 0, 5: 0}
total_fields = len(EXTRACTION_TEST) * 3  # 3 fields per test

for test_text, expected in EXTRACTION_TEST:
    row = f"{test_text[:53]:<55}"

    for n_shots in [0, 1, 3, 5]:
        messages = build_extraction_prompt(test_text, num_examples=n_shots)
        response = generate(messages, max_tokens=80)
        fields_correct = parse_extraction(response, expected)
        extraction_scores[n_shots] += fields_correct
        row += f"  {fields_correct}/3   "

    print(row)

print(f"\nField-level Accuracy:")
for n in [0, 1, 3, 5]:
    print(f"  {n}-shot: {extraction_scores[n]}/{total_fields} fields = {extraction_scores[n]/total_fields*100:.0f}%")


# ─────────────────────────────────────────────────────────────────────
# TASK 3: FORMAT CONVERSION
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("TASK 3: FORMAT CONVERSION (Text -> Markdown Table)")
print("=" * 70)
print("\nGoal: Convert unstructured text descriptions into markdown tables")
print("We'll test with 0, 1, 3, and 5 examples.\n")

FORMAT_EXAMPLES = [
    (
        "The red shoes cost $49.99 and are available in sizes 7-12. They ship in 2 days.",
        "| Item | Price | Sizes | Shipping |\n|------|-------|-------|----------|\n| Red shoes | $49.99 | 7-12 | 2 days |"
    ),
    (
        "Blue jacket priced at $129.00, sizes S/M/L/XL available, ships within 5 business days.",
        "| Item | Price | Sizes | Shipping |\n|------|-------|-------|----------|\n| Blue jacket | $129.00 | S/M/L/XL | 5 business days |"
    ),
    (
        "Green hat for $24.95, one size fits all, same-day shipping available.",
        "| Item | Price | Sizes | Shipping |\n|------|-------|-------|----------|\n| Green hat | $24.95 | One size | Same-day |"
    ),
    (
        "White sneakers at $89.50, sizes 6-13 including half sizes, 3-day delivery.",
        "| Item | Price | Sizes | Shipping |\n|------|-------|-------|----------|\n| White sneakers | $89.50 | 6-13 (half sizes) | 3 days |"
    ),
    (
        "Black belt for $35.00, sizes 30-42 waist, ships in 1 week.",
        "| Item | Price | Sizes | Shipping |\n|------|-------|-------|----------|\n| Black belt | $35.00 | 30-42 waist | 1 week |"
    ),
]

FORMAT_TEST = [
    (
        "Purple scarf priced at $19.99, one size, ships next day.",
        {"item": "purple scarf", "price": "$19.99", "shipping": "next day"}
    ),
    (
        "Orange backpack for $65.00, sizes small and large, delivery in 4 days.",
        {"item": "orange backpack", "price": "$65.00", "shipping": "4 days"}
    ),
    (
        "Silver watch at $299.99, adjustable band fits all wrists, 2-day shipping.",
        {"item": "silver watch", "price": "$299.99", "shipping": "2"}
    ),
]


def build_format_prompt(test_text, num_examples=0):
    """Build a format conversion prompt with N examples."""
    instruction = (
        "Convert the product description into a markdown table with columns: "
        "Item, Price, Sizes, Shipping.\n"
        "Return ONLY the markdown table.\n"
    )

    if num_examples > 0:
        instruction += "\nExamples:\n"
        for text, table in FORMAT_EXAMPLES[:num_examples]:
            instruction += f"Input: {text}\nOutput:\n{table}\n\n"

    instruction += f"Input: {test_text}\nOutput:"

    return [{"role": "user", "content": instruction}]


def check_format(response, expected):
    """Check if the response contains a markdown table with correct data."""
    score = 0
    response_lower = response.lower()

    # Check for table structure (has | characters)
    if "|" in response:
        score += 1  # Has table structure

    # Check for key data fields
    for key, value in expected.items():
        if value.lower() in response_lower:
            score += 1

    return score  # out of 4 (structure + 3 fields)


print("Testing format conversion quality...\n")

format_scores = {0: 0, 1: 0, 3: 0, 5: 0}
total_format_points = len(FORMAT_TEST) * 4

for test_text, expected in FORMAT_TEST:
    print(f"Input: {test_text[:60]}...")

    for n_shots in [0, 1, 3, 5]:
        messages = build_format_prompt(test_text, num_examples=n_shots)
        response = generate(messages, max_tokens=150)
        points = check_format(response, expected)
        format_scores[n_shots] += points

        if n_shots == 5:  # Print the 5-shot response as an example
            print(f"  5-shot output: {response[:100]}...")
    print()

print(f"Format Quality Scores:")
for n in [0, 1, 3, 5]:
    print(f"  {n}-shot: {format_scores[n]}/{total_format_points} points = {format_scores[n]/total_format_points*100:.0f}%")


# ─────────────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("OVERALL SUMMARY: Few-Shot Learning Across 3 Tasks")
print("=" * 70)

print(f"""
{'Task':<25} {'0-shot':>10} {'1-shot':>10} {'3-shot':>10} {'5-shot':>10}
{'-'*65}
{'Sentiment Classification':<25} {shot_accuracies[0]/len(SENTIMENT_TEST)*100:>9.0f}% {shot_accuracies[1]/len(SENTIMENT_TEST)*100:>9.0f}% {shot_accuracies[3]/len(SENTIMENT_TEST)*100:>9.0f}% {shot_accuracies[5]/len(SENTIMENT_TEST)*100:>9.0f}%
{'Entity Extraction':<25} {extraction_scores[0]/total_fields*100:>9.0f}% {extraction_scores[1]/total_fields*100:>9.0f}% {extraction_scores[3]/total_fields*100:>9.0f}% {extraction_scores[5]/total_fields*100:>9.0f}%
{'Format Conversion':<25} {format_scores[0]/total_format_points*100:>9.0f}% {format_scores[1]/total_format_points*100:>9.0f}% {format_scores[3]/total_format_points*100:>9.0f}% {format_scores[5]/total_format_points*100:>9.0f}%

KEY OBSERVATIONS:
=================
1. Zero-shot works for simple, well-known tasks but struggles with
   specific formats and edge cases.

2. One-shot establishes the pattern but may not cover enough variety
   for the model to generalize well.

3. Three-shot is often the sweet spot — enough diversity to define
   the task without consuming too many tokens.

4. Five-shot gives diminishing returns for simple tasks but helps
   with complex extraction and formatting tasks.

5. Example QUALITY matters more than quantity. Well-chosen diverse
   examples with edge cases > many similar examples.

NEXT STEP: In step03, we'll learn Chain-of-Thought prompting —
asking the model to show its reasoning step-by-step.
""")
