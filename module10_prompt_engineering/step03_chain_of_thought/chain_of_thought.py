"""
Module 10, Step 03: Chain-of-Thought Prompting
================================================

Compare direct answering vs Chain-of-Thought on math/logic problems.
Implements:
1. Direct prompting (just ask for the answer)
2. Zero-shot CoT ("Let's think step by step")
3. Few-shot CoT (provide reasoning examples)
4. Self-consistency (generate 5 answers, majority vote)

Shows accuracy improvement from reasoning and prints full traces.

Requirements: transformers, torch
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import time
import re
from collections import Counter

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

print(f"Model loaded in {time.time() - start:.1f}s\n")


def generate(messages, max_tokens=300, temperature=0.0, do_sample=False):
    """Generate a response from chat messages."""
    gen = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        return_full_text=False,
    )
    result = gen(messages, max_new_tokens=max_tokens)
    return result[0]["generated_text"].strip()


def extract_number(text):
    """Extract the final numerical answer from model output."""
    # Look for "the answer is X" pattern
    match = re.search(r"(?:the answer is|answer:|final answer:?|result:?|=)\s*\$?([\d,]+\.?\d*)", text.lower())
    if match:
        return float(match.group(1).replace(",", ""))

    # Look for the last number in the text
    numbers = re.findall(r'\b(\d+\.?\d*)\b', text)
    if numbers:
        return float(numbers[-1])

    return None


# ─────────────────────────────────────────────────────────────────────
# Problem Set: Math and Logic Problems with Known Answers
# ─────────────────────────────────────────────────────────────────────

PROBLEMS = [
    {
        "question": "A bakery makes 12 loaves of bread per hour. How many loaves do they make in 8 hours?",
        "answer": 96,
        "type": "simple arithmetic"
    },
    {
        "question": "A store has 45 apples. It receives 3 boxes with 18 apples each. Then 27 apples are sold. How many apples remain?",
        "answer": 72,
        "type": "multi-step arithmetic"
    },
    {
        "question": "If a train travels at 60 mph for 2.5 hours, then at 80 mph for 1.5 hours, what is the total distance traveled?",
        "answer": 270,
        "type": "multi-step with decimals"
    },
    {
        "question": "A school has 5 classrooms. Each classroom has 4 rows of desks with 6 desks per row. If 15 desks are removed for repairs, how many desks remain?",
        "answer": 105,
        "type": "nested multiplication + subtraction"
    },
    {
        "question": "Sarah has $200. She buys 3 books at $15 each and 2 notebooks at $8 each. She then receives $50 as a gift. How much money does she have now?",
        "answer": 189,
        "type": "multiple operations"
    },
    {
        "question": "A farmer plants 8 rows of corn with 12 stalks per row. Each stalk produces 3 ears of corn. If he sells half of all the corn, how many ears does he keep?",
        "answer": 144,
        "type": "chain of multiplication + division"
    },
    {
        "question": "A recipe needs 2.5 cups of flour. If you want to make 3 batches but only have 6 cups, how many more cups do you need?",
        "answer": 1.5,
        "type": "decimal arithmetic"
    },
    {
        "question": "In a tournament, 16 teams play single-elimination (loser is out). How many total games are needed to determine a winner?",
        "answer": 15,
        "type": "logical reasoning"
    },
]

# ─────────────────────────────────────────────────────────────────────
# METHOD 1: DIRECT PROMPTING (Baseline)
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("METHOD 1: DIRECT PROMPTING (Baseline)")
print("=" * 70)
print("Just ask for the answer with no reasoning.\n")

direct_correct = 0

for i, prob in enumerate(PROBLEMS):
    messages = [
        {"role": "user", "content": (
            f"{prob['question']}\n\n"
            "Give only the numerical answer. Do not explain."
        )}
    ]

    response = generate(messages, max_tokens=50)
    extracted = extract_number(response)
    correct = extracted is not None and abs(extracted - prob["answer"]) < 0.1
    if correct:
        direct_correct += 1

    status = "CORRECT" if correct else "WRONG"
    print(f"  Q{i+1} [{prob['type']}]")
    print(f"    Expected: {prob['answer']}, Got: {extracted}, Response: '{response[:80]}'")
    print(f"    -> {status}")
    print()

print(f"Direct accuracy: {direct_correct}/{len(PROBLEMS)} = {direct_correct/len(PROBLEMS)*100:.0f}%")


# ─────────────────────────────────────────────────────────────────────
# METHOD 2: ZERO-SHOT CHAIN-OF-THOUGHT
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("METHOD 2: ZERO-SHOT CHAIN-OF-THOUGHT")
print("=" * 70)
print('Simply add "Let\'s think step by step" to the prompt.\n')

zs_cot_correct = 0

for i, prob in enumerate(PROBLEMS):
    messages = [
        {"role": "user", "content": (
            f"{prob['question']}\n\n"
            "Let's think step by step, then give the final numerical answer."
        )}
    ]

    response = generate(messages, max_tokens=300)
    extracted = extract_number(response)
    correct = extracted is not None and abs(extracted - prob["answer"]) < 0.1
    if correct:
        zs_cot_correct += 1

    status = "CORRECT" if correct else "WRONG"
    print(f"  Q{i+1} [{prob['type']}]")
    # Show the reasoning trace (truncated)
    reasoning_lines = response.strip().split("\n")
    for line in reasoning_lines[:6]:
        print(f"    {line.strip()}")
    if len(reasoning_lines) > 6:
        print(f"    ... ({len(reasoning_lines) - 6} more lines)")
    print(f"    Expected: {prob['answer']}, Extracted: {extracted} -> {status}")
    print()

print(f"Zero-shot CoT accuracy: {zs_cot_correct}/{len(PROBLEMS)} = {zs_cot_correct/len(PROBLEMS)*100:.0f}%")


# ─────────────────────────────────────────────────────────────────────
# METHOD 3: FEW-SHOT CHAIN-OF-THOUGHT
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("METHOD 3: FEW-SHOT CHAIN-OF-THOUGHT")
print("=" * 70)
print("Provide 2 worked examples showing the reasoning process.\n")

# Few-shot examples with reasoning
COT_EXAMPLES = """Here are some examples of how to solve math problems step by step:

Example 1:
Q: A store has 30 oranges. It receives 2 boxes with 15 oranges each. Then 20 oranges are sold. How many remain?
A: Step 1: Start with 30 oranges.
   Step 2: Received 2 boxes x 15 oranges = 30 oranges.
   Step 3: Total oranges = 30 + 30 = 60.
   Step 4: Sold 20 oranges.
   Step 5: Remaining = 60 - 20 = 40 oranges.
   The answer is 40.

Example 2:
Q: Mike earns $15 per hour. He works 6 hours on Monday and 8 hours on Tuesday. He spends $50 on groceries. How much money does he have left?
A: Step 1: Monday earnings = $15 x 6 = $90.
   Step 2: Tuesday earnings = $15 x 8 = $120.
   Step 3: Total earnings = $90 + $120 = $210.
   Step 4: After groceries = $210 - $50 = $160.
   The answer is 160.

Now solve this problem the same way:
"""

fs_cot_correct = 0

for i, prob in enumerate(PROBLEMS):
    messages = [
        {"role": "user", "content": (
            COT_EXAMPLES +
            f"Q: {prob['question']}\nA:"
        )}
    ]

    response = generate(messages, max_tokens=300)
    extracted = extract_number(response)
    correct = extracted is not None and abs(extracted - prob["answer"]) < 0.1
    if correct:
        fs_cot_correct += 1

    status = "CORRECT" if correct else "WRONG"
    print(f"  Q{i+1} [{prob['type']}]")
    reasoning_lines = response.strip().split("\n")
    for line in reasoning_lines[:6]:
        print(f"    {line.strip()}")
    if len(reasoning_lines) > 6:
        print(f"    ... ({len(reasoning_lines) - 6} more lines)")
    print(f"    Expected: {prob['answer']}, Extracted: {extracted} -> {status}")
    print()

print(f"Few-shot CoT accuracy: {fs_cot_correct}/{len(PROBLEMS)} = {fs_cot_correct/len(PROBLEMS)*100:.0f}%")


# ─────────────────────────────────────────────────────────────────────
# METHOD 4: SELF-CONSISTENCY (Multiple Paths + Majority Vote)
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("METHOD 4: SELF-CONSISTENCY (5 reasoning paths, majority vote)")
print("=" * 70)
print("Generate 5 independent reasoning chains and take the majority answer.\n")

NUM_PATHS = 5
sc_correct = 0

for i, prob in enumerate(PROBLEMS):
    answers = []
    reasoning_samples = []

    for path in range(NUM_PATHS):
        messages = [
            {"role": "user", "content": (
                f"{prob['question']}\n\n"
                "Let's work through this step by step, then state the final answer."
            )}
        ]

        # Use temperature > 0 for diversity in reasoning paths
        response = generate(messages, max_tokens=300, temperature=0.7, do_sample=True)
        extracted = extract_number(response)
        answers.append(extracted)
        reasoning_samples.append(response[:100])

    # Majority vote (filter out None values)
    valid_answers = [a for a in answers if a is not None]
    if valid_answers:
        # Round to avoid floating point issues in counting
        rounded = [round(a, 1) for a in valid_answers]
        counter = Counter(rounded)
        majority_answer = counter.most_common(1)[0][0]
        vote_count = counter.most_common(1)[0][1]
    else:
        majority_answer = None
        vote_count = 0

    correct = majority_answer is not None and abs(majority_answer - prob["answer"]) < 0.1
    if correct:
        sc_correct += 1

    status = "CORRECT" if correct else "WRONG"
    print(f"  Q{i+1} [{prob['type']}]")
    print(f"    Individual answers: {[round(a, 1) if a else 'N/A' for a in answers]}")
    print(f"    Majority vote: {majority_answer} (confidence: {vote_count}/{NUM_PATHS})")
    print(f"    Expected: {prob['answer']} -> {status}")
    print()

print(f"Self-consistency accuracy: {sc_correct}/{len(PROBLEMS)} = {sc_correct/len(PROBLEMS)*100:.0f}%")


# ─────────────────────────────────────────────────────────────────────
# FINAL COMPARISON
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("COMPARISON: All Methods")
print("=" * 70)

n = len(PROBLEMS)
methods = [
    ("Direct (no reasoning)", direct_correct),
    ("Zero-shot CoT", zs_cot_correct),
    ("Few-shot CoT", fs_cot_correct),
    ("Self-Consistency (5 paths)", sc_correct),
]

print(f"\n{'Method':<35} {'Correct':>8} {'Accuracy':>10}")
print("-" * 55)
for name, score in methods:
    bar = "#" * int(score / n * 20)
    print(f"{name:<35} {score:>4}/{n:<3} {score/n*100:>8.0f}%  {bar}")

print(f"""
KEY OBSERVATIONS:
=================
1. DIRECT PROMPTING often fails on multi-step problems because
   the model must jump directly to the answer with no scratch space.

2. ZERO-SHOT COT ("Let's think step by step") provides immediate
   improvement by giving the model space to reason. Each step
   becomes context for the next.

3. FEW-SHOT COT adds example reasoning patterns. The model mimics
   the structured step format, reducing format-related errors.

4. SELF-CONSISTENCY catches random errors by generating multiple
   reasoning paths. Even if 1-2 paths have arithmetic mistakes,
   the majority vote finds the correct answer.

WHEN TO USE EACH:
  - Simple task? Direct prompting is fine.
  - Math/logic? Zero-shot CoT for quick improvement.
  - Need format control? Few-shot CoT with reasoning examples.
  - Need reliability? Self-consistency at 5-7 paths.

COST vs ACCURACY TRADEOFF:
  Direct:      1x tokens,  lowest accuracy
  Zero-shot:   3-5x tokens, good accuracy
  Few-shot:    5-8x tokens, better accuracy
  Self-consist: 15-40x tokens, best accuracy

NEXT STEP: In step04, we'll learn how to get structured outputs
(valid JSON, tables) from language models.
""")
