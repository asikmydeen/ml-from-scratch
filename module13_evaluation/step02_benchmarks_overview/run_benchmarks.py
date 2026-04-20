"""
Running LLM Benchmarks — MMLU and GSM8K
=========================================

This script demonstrates:
1. How to format benchmark prompts correctly
2. Running MMLU (multiple choice knowledge) questions
3. Running GSM8K (grade school math) questions
4. Scoring model responses
5. Zero-shot vs few-shot evaluation

We use a small model (GPT-2) for demonstration. Results will be modest
since GPT-2 is a 124M parameter model from 2019. The point is to
understand the PROCESS of benchmarking, not to achieve high scores.
"""

import torch
import re
import time
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================
# Configuration
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ============================================================
# MMLU Questions — Curated subset across subjects
# ============================================================
# Format: (subject, question, choices, correct_answer_index)
MMLU_QUESTIONS = [
    # High School Physics
    ("high_school_physics",
     "A ball is thrown vertically upward. At the highest point, its acceleration is",
     ["zero", "directed upward", "directed downward at 9.8 m/s^2", "changing direction"],
     2),

    # Computer Science
    ("computer_science",
     "Which of the following data structures has O(1) average-case time complexity for insertion?",
     ["Binary Search Tree", "Hash Table", "Sorted Array", "Linked List (at end without tail pointer)"],
     1),

    # Biology
    ("biology",
     "Which organelle is responsible for producing ATP in eukaryotic cells?",
     ["Nucleus", "Ribosome", "Mitochondria", "Golgi apparatus"],
     2),

    # World History
    ("world_history",
     "The French Revolution began in which year?",
     ["1776", "1789", "1804", "1815"],
     1),

    # Mathematics
    ("mathematics",
     "What is the derivative of x^3?",
     ["x^2", "3x", "3x^2", "x^3/3"],
     2),

    # Chemistry
    ("chemistry",
     "What is the chemical symbol for gold?",
     ["Go", "Gd", "Au", "Ag"],
     2),

    # Geography
    ("geography",
     "Which river is the longest in the world?",
     ["Amazon", "Nile", "Mississippi", "Yangtze"],
     1),

    # Literature
    ("literature",
     "Who wrote 'Romeo and Juliet'?",
     ["Charles Dickens", "William Shakespeare", "Jane Austen", "Mark Twain"],
     1),

    # Economics
    ("economics",
     "When a government spends more than it collects in taxes, the difference is called a",
     ["trade deficit", "budget surplus", "budget deficit", "national debt"],
     2),

    # Psychology
    ("psychology",
     "Classical conditioning was first described by",
     ["B.F. Skinner", "Sigmund Freud", "Ivan Pavlov", "Carl Rogers"],
     2),

    # Astronomy
    ("astronomy",
     "Which planet in our solar system has the most moons?",
     ["Jupiter", "Saturn", "Uranus", "Neptune"],
     1),

    # Philosophy
    ("philosophy",
     "'I think, therefore I am' was stated by",
     ["Aristotle", "Plato", "Descartes", "Kant"],
     2),

    # US History
    ("us_history",
     "The Emancipation Proclamation was issued by President",
     ["George Washington", "Thomas Jefferson", "Abraham Lincoln", "Theodore Roosevelt"],
     2),

    # Logic
    ("logic",
     "If all cats are animals, and all animals are living things, then",
     ["all living things are cats", "all cats are living things",
      "some animals are not living things", "no cats are living things"],
     1),

    # Nutrition
    ("nutrition",
     "Vitamin C is also known as",
     ["retinol", "thiamine", "ascorbic acid", "tocopherol"],
     2),

    # Music
    ("music",
     "How many keys does a standard piano have?",
     ["76", "82", "88", "92"],
     2),

    # Computer Science
    ("computer_science",
     "What does CPU stand for?",
     ["Central Processing Unit", "Computer Personal Unit",
      "Central Program Utility", "Core Processing Unit"],
     0),

    # Physics
    ("physics",
     "The speed of light in a vacuum is approximately",
     ["3 x 10^6 m/s", "3 x 10^8 m/s", "3 x 10^10 m/s", "3 x 10^12 m/s"],
     1),

    # Anatomy
    ("anatomy",
     "The largest organ in the human body is the",
     ["liver", "brain", "skin", "lungs"],
     2),

    # Statistics
    ("statistics",
     "The median of the set {1, 3, 5, 7, 9} is",
     ["3", "5", "7", "25"],
     1),
]

# ============================================================
# GSM8K Questions — Grade school math
# ============================================================
# Format: (question, answer_number)
GSM8K_QUESTIONS = [
    ("Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?",
     18),

    ("A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
     3),

    ("Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in repairs. This increased the value of the house by 150%. How much profit did he make?",
     70000),

    ("James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year?",
     624),

    ("Every day, Wendi feeds each of her 6 cats half a can of wet food and a quarter can of dry food. How many cans of food does she need in a week for all her cats?",
     31.5),  # We'll accept 31 or 31.5 or 32

    ("A pet store has 6 dogs, 4 cats, and 10 birds. The store owner wants to put the same number of each type in each cage. What is the greatest number of cages she can use?",
     2),

    ("Tim's cat had 6 kittens. He gave away 3. He kept the rest. How many kittens does Tim have now?",
     3),

    ("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
     6),

    ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
     5),

    ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
     39),

    ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
     9),

    ("There were nine computers in the server room. Five more computers were installed each day, from Monday to Thursday. How many computers are now in the server room?",
     29),

    ("Michael had 58 golf balls. On Tuesday, he lost 23 golf balls. On Wednesday, he lost 2 more. How many golf balls did he have at the end of Wednesday?",
     33),

    ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
     8),

    ("A farmer has 17 sheep, and all but 9 run away. How many are left?",
     9),

    ("If a train travels 60 miles per hour, how far will it travel in 2.5 hours?",
     150),

    ("A bakery makes 120 cookies per day. If they sell 75% of them, how many cookies are left unsold?",
     30),

    ("Tom has 3 times as many marbles as Jerry. Jerry has 12 marbles. How many marbles does Tom have?",
     36),

    ("A rectangle has a length of 8 cm and a width of 5 cm. What is its area in square centimeters?",
     40),

    ("If you buy 4 notebooks at $2.50 each and a pen for $1.50, how much do you spend in total?",
     11.5),  # Accept 11.5 or 11.50 or 12
]


# ============================================================
# Few-shot examples for prompting
# ============================================================
MMLU_FEW_SHOT = """The following are multiple choice questions (with answers) about various subjects.

Question: What is the capital of France?
A. London
B. Paris
C. Berlin
D. Madrid
Answer: B

Question: Water freezes at what temperature in Celsius?
A. 100
B. 50
C. 0
D. -10
Answer: C

"""

GSM8K_FEW_SHOT = """Solve the following math problems step by step.

Question: Roger has 5 tennis balls. He buys 2 more cans of tennis balls. Each can has 3 tennis balls. How many tennis balls does he have now?
Answer: Roger started with 5 balls. 2 cans of 3 tennis balls each is 2 * 3 = 6 tennis balls. 5 + 6 = 11. The answer is 11.

Question: Lisa has 7 apples. She gives 2 to her friend and buys 5 more. How many apples does she have?
Answer: Lisa started with 7 apples. She gave away 2, so 7 - 2 = 5. Then she bought 5 more, so 5 + 5 = 10. The answer is 10.

"""


def load_model(model_name: str = "gpt2"):
    """Load model and tokenizer."""
    print(f"\nLoading {model_name}...")
    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map=DEVICE,
    )
    model.requires_grad_(False)

    elapsed = time.time() - start
    print(f"  Loaded in {elapsed:.1f}s")
    return model, tokenizer


def run_mmlu_evaluation(model, tokenizer, questions: list, few_shot: bool = True):
    """
    Run MMLU-style multiple choice evaluation.

    For each question, we compute the log-probability of each answer choice
    and pick the one with the highest probability. This is the standard
    evaluation method for multiple choice benchmarks.
    """
    print(f"\n{'='*60}")
    print(f"  MMLU Evaluation ({'few-shot' if few_shot else 'zero-shot'})")
    print(f"{'='*60}")

    correct = 0
    total = len(questions)
    choice_labels = ["A", "B", "C", "D"]

    for i, (subject, question, choices, correct_idx) in enumerate(questions):
        # Build the prompt
        prompt = ""
        if few_shot:
            prompt += MMLU_FEW_SHOT

        prompt += f"Question: {question}\n"
        for j, choice in enumerate(choices):
            prompt += f"{choice_labels[j]}. {choice}\n"
        prompt += "Answer:"

        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        # Get logits for the next token
        with torch.no_grad():
            outputs = model(**inputs)
            # Get logits for the last position (the answer position)
            next_token_logits = outputs.logits[0, -1, :]

        # Score each answer choice (A, B, C, D)
        choice_scores = []
        for label in choice_labels:
            # Get token ID for the label
            token_id = tokenizer.encode(f" {label}", add_special_tokens=False)
            if token_id:
                score = next_token_logits[token_id[-1]].item()
            else:
                score = float("-inf")
            choice_scores.append(score)

        # Pick the highest scoring answer
        predicted_idx = choice_scores.index(max(choice_scores))
        is_correct = predicted_idx == correct_idx

        if is_correct:
            correct += 1

        # Print result
        status = "CORRECT" if is_correct else "WRONG"
        print(f"  [{i+1:2d}/{total}] ({subject}) "
              f"Predicted: {choice_labels[predicted_idx]}, "
              f"Correct: {choice_labels[correct_idx]} "
              f"[{status}]")

    accuracy = correct / total * 100
    print(f"\n  MMLU Accuracy: {correct}/{total} = {accuracy:.1f}%")
    print(f"  (Random baseline: 25.0%)")
    return accuracy


def run_gsm8k_evaluation(model, tokenizer, questions: list, few_shot: bool = True):
    """
    Run GSM8K-style math evaluation.

    For each question, we generate a response and extract the final number.
    This tests the model's ability to perform multi-step arithmetic.
    """
    print(f"\n{'='*60}")
    print(f"  GSM8K Evaluation ({'few-shot' if few_shot else 'zero-shot'})")
    print(f"{'='*60}")

    correct = 0
    total = len(questions)

    for i, (question, expected_answer) in enumerate(questions):
        # Build the prompt
        prompt = ""
        if few_shot:
            prompt += GSM8K_FEW_SHOT

        prompt += f"Question: {question}\nAnswer:"

        # Tokenize and generate
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False,  # Greedy decoding for reproducibility
                temperature=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode the generated text (only new tokens)
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Extract the final number from the response
        # Look for patterns like "The answer is X" or just the last number
        predicted_answer = extract_number(response)

        # Check if correct (with some tolerance for floats)
        is_correct = False
        if predicted_answer is not None:
            if abs(predicted_answer - expected_answer) < 0.5:
                is_correct = True

        if is_correct:
            correct += 1

        status = "CORRECT" if is_correct else "WRONG"
        # Truncate response for display
        short_response = response.strip()[:80].replace("\n", " ")
        print(f"  [{i+1:2d}/{total}] Expected: {expected_answer}, "
              f"Got: {predicted_answer} [{status}]")
        print(f"         Response: {short_response}...")

    accuracy = correct / total * 100
    print(f"\n  GSM8K Accuracy: {correct}/{total} = {accuracy:.1f}%")
    print(f"  (Note: GPT-2 was not trained for math — low scores expected)")
    return accuracy


def extract_number(text: str):
    """
    Extract the final number from a model's response.

    Looks for patterns like:
    - "The answer is 42"
    - "= 42"
    - Just the last number in the text
    """
    # Try "the answer is X" pattern first
    match = re.search(r"[Tt]he answer is\s*\$?(-?[\d,]+\.?\d*)", text)
    if match:
        return float(match.group(1).replace(",", ""))

    # Try "= X" pattern
    match = re.search(r"=\s*\$?(-?[\d,]+\.?\d*)", text)
    if match:
        return float(match.group(1).replace(",", ""))

    # Fall back to last number in text
    numbers = re.findall(r"-?[\d,]+\.?\d*", text)
    if numbers:
        try:
            return float(numbers[-1].replace(",", ""))
        except ValueError:
            return None

    return None


def demonstrate_prompt_formatting():
    """Show how different prompt formats affect benchmark scores."""
    print("\n" + "=" * 60)
    print("  PROMPT FORMAT MATTERS — Same Question, Different Results")
    print("=" * 60)

    print("""
  The SAME benchmark question can get different scores depending on
  how you format the prompt. This is a known issue in LLM evaluation.

  Format 1 (standard):
    Question: What is the capital of France?
    A. London  B. Paris  C. Berlin  D. Madrid
    Answer: B

  Format 2 (different):
    Q: What is the capital of France?
    (a) London (b) Paris (c) Berlin (d) Madrid
    The correct answer is: (b)

  Format 3 (natural):
    What is the capital of France?
    Options: London, Paris, Berlin, Madrid
    Paris

  Each format leads to different token probabilities, which can
  change the model's answer. Standardized evaluation frameworks
  (like LM Eval Harness) fix the format for fair comparison.
    """)


def demonstrate_contamination():
    """Explain and demonstrate the contamination problem."""
    print("\n" + "=" * 60)
    print("  BENCHMARK CONTAMINATION — The Gaming Problem")
    print("=" * 60)

    print("""
  Contamination = benchmark data was in the training set

  How it happens:
  1. Benchmarks are published online (papers, GitHub, etc.)
  2. Web crawl collects them into training data
  3. Model memorizes Q&A pairs instead of learning to reason

  Signs of contamination:
  - Model scores much higher than expected for its size
  - Model can complete benchmark questions verbatim
  - Performance drops on rephrased versions of the same questions

  Detection methods:
  - Check if model can complete question stems (memorization test)
  - Compare performance on original vs rephrased questions
  - Use held-out test sets that were never published

  Why it matters:
  A contaminated score tells you about MEMORIZATION, not CAPABILITY.
  A model that memorized MMLU answers can't necessarily answer
  similar questions it hasn't seen before.

  This is why Chatbot Arena (live human evaluation) is considered
  more reliable than static benchmarks — you can't memorize
  questions that haven't been asked yet.
    """)


# ============================================================
# Main execution
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  RUNNING LLM BENCHMARKS — MMLU and GSM8K")
    print("=" * 60)

    # Educational context
    demonstrate_prompt_formatting()
    demonstrate_contamination()

    # Load model
    model, tokenizer = load_model("gpt2")

    # Run MMLU (both zero-shot and few-shot)
    print("\n" + "=" * 60)
    print("  ZERO-SHOT vs FEW-SHOT COMPARISON")
    print("=" * 60)

    mmlu_zero = run_mmlu_evaluation(model, tokenizer, MMLU_QUESTIONS, few_shot=False)
    mmlu_few = run_mmlu_evaluation(model, tokenizer, MMLU_QUESTIONS, few_shot=True)

    # Run GSM8K
    gsm8k_few = run_gsm8k_evaluation(model, tokenizer, GSM8K_QUESTIONS, few_shot=True)

    # Summary
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(f"""
  Model: GPT-2 (124M parameters, 2019)

  MMLU (Knowledge):
    Zero-shot: {mmlu_zero:.1f}%
    Few-shot:  {mmlu_few:.1f}%
    Random baseline: 25.0%

  GSM8K (Math):
    Few-shot:  {gsm8k_few:.1f}%

  Context:
    - GPT-2 is a small, older model — low scores are expected
    - Modern 70B+ models score 80%+ on MMLU, 90%+ on GSM8K
    - The point is understanding HOW benchmarks work
    - Few-shot examples usually help (gives format context)

  What we learned:
    1. Benchmarks test specific capabilities (knowledge, math, etc.)
    2. Prompt format (zero-shot vs few-shot) matters significantly
    3. Different benchmarks reveal different strengths/weaknesses
    4. Scores are only meaningful in context (model size, training data)
    """)

    # Clean up
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
