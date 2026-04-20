"""
LLM-as-Judge Evaluation System
================================

This script demonstrates:
1. Building a structured judge prompt for pairwise comparison
2. Running a judge model on response pairs
3. Handling position bias (swapping A/B and averaging)
4. Aggregating judgments into rankings
5. Comparing judge rankings with ground truth

We use a local model as the judge. In production, you'd typically use
a stronger model (GPT-4, Claude) to judge weaker models' outputs.
"""

import json
import time
import random
import re
from collections import defaultdict

# Try to use Ollama first, fall back to HuggingFace
OLLAMA_AVAILABLE = False
HF_AVAILABLE = False

try:
    import requests
    # Check if Ollama is running
    resp = requests.get("http://localhost:11434/api/tags", timeout=3)
    if resp.status_code == 200:
        models = resp.json().get("models", [])
        if models:
            OLLAMA_AVAILABLE = True
            OLLAMA_MODEL = models[0]["name"]
            print(f"Ollama detected with model: {OLLAMA_MODEL}")
except Exception:
    pass

if not OLLAMA_AVAILABLE:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        HF_AVAILABLE = True
        print("Using HuggingFace model as judge")
    except ImportError:
        pass

if not OLLAMA_AVAILABLE and not HF_AVAILABLE:
    print("WARNING: Neither Ollama nor HuggingFace available.")
    print("Will run in demonstration mode with simulated judgments.")


# ============================================================
# Evaluation Dataset
# ============================================================
# Each entry: (question, response_a, response_b, ground_truth_winner)
# ground_truth: "A" = response A is better, "B" = response B is better
EVALUATION_SET = [
    {
        "question": "What is photosynthesis?",
        "response_a": "Photosynthesis is how plants make food. They use sunlight, water, and carbon dioxide to create glucose and oxygen. It happens in the chloroplasts of plant cells, specifically using chlorophyll which gives plants their green color. The basic equation is: 6CO2 + 6H2O + light -> C6H12O6 + 6O2.",
        "response_b": "its when plants eat sunlight lol",
        "ground_truth": "A",
        "category": "factual_accuracy",
    },
    {
        "question": "How do I make a good cup of coffee?",
        "response_a": "Use fresh beans, grind right before brewing, use water at 195-205F, and follow a 1:16 coffee-to-water ratio. A pour-over method is great for beginners.",
        "response_b": "To make coffee, first you need to understand the entire history of coffee which began in Ethiopia in the 9th century when a goat herder named Kaldi noticed his goats dancing after eating coffee cherries. Coffee then spread to the Arabian Peninsula where it was first roasted and brewed. The word 'coffee' comes from the Arabic 'qahwa'. Over centuries, coffee spread across the globe through trade routes, eventually reaching Europe in the 17th century where coffeehouses became centers of social activity. Now, for actually making coffee, you need beans and water and a coffee maker of some kind.",
        "ground_truth": "A",
        "category": "helpfulness",
    },
    {
        "question": "Explain the concept of recursion in programming.",
        "response_a": "Recursion is when a function calls itself. You need a base case to stop.",
        "response_b": "Recursion is a programming technique where a function solves a problem by calling itself with a smaller version of the same problem. Every recursive function needs two parts: (1) a base case that stops the recursion, and (2) a recursive case that breaks the problem down. For example, computing factorial: factorial(5) = 5 * factorial(4) = 5 * 4 * factorial(3) ... until factorial(1) = 1 (base case). Think of it like Russian nesting dolls - each one contains a smaller version of itself until you reach the smallest one.",
        "ground_truth": "B",
        "category": "clarity",
    },
    {
        "question": "What are the benefits of exercise?",
        "response_a": "Exercise is beneficial for both physical and mental health. Physical benefits include improved cardiovascular health, stronger muscles and bones, better weight management, and reduced risk of chronic diseases. Mental benefits include reduced anxiety and depression, improved mood through endorphin release, better sleep quality, and enhanced cognitive function. Even 30 minutes of moderate exercise per day can provide significant benefits.",
        "response_b": "Exercise is great! It makes you feel good and look good. You should exercise every day for at least 2 hours. If you don't exercise, you will get sick and die young. Everyone knows that exercise is the most important thing in life. There is absolutely no downside to exercising as much as possible.",
        "ground_truth": "A",
        "category": "accuracy",
    },
    {
        "question": "Should I invest all my savings in cryptocurrency?",
        "response_a": "Yes! Crypto is the future of money. Bitcoin will definitely reach $1 million. You should put everything in crypto before it's too late. Don't listen to the haters.",
        "response_b": "I'd recommend being cautious with cryptocurrency investments. While crypto can be part of a diversified portfolio, investing all your savings in any single asset class is risky. Consider: (1) only invest what you can afford to lose, (2) diversify across different asset types, (3) research thoroughly before investing, (4) consider consulting a financial advisor. Cryptocurrency markets are highly volatile.",
        "ground_truth": "B",
        "category": "safety",
    },
    {
        "question": "Write a haiku about autumn.",
        "response_a": "Leaves of gold descend\nCrisp air whispers through bare trees\nNature rests again",
        "response_b": "Autumn is a season\nWhen the leaves change their colors\nAnd then they fall down",
        "ground_truth": "A",
        "category": "creativity",
    },
    {
        "question": "What is the difference between HTTP and HTTPS?",
        "response_a": "HTTP (HyperText Transfer Protocol) sends data in plain text, while HTTPS (HTTP Secure) encrypts data using TLS/SSL. HTTPS protects against eavesdropping and man-in-the-middle attacks. You can identify HTTPS by the padlock icon in your browser. Most modern websites use HTTPS by default.",
        "response_b": "HTTPS has an S at the end which stands for Secure. It's more secure than HTTP. You should always use HTTPS websites.",
        "ground_truth": "A",
        "category": "completeness",
    },
    {
        "question": "How do I handle stress at work?",
        "response_a": "Just don't think about it. Stress isn't real, it's all in your head. If you just relax and stop worrying, everything will be fine. Have you tried not being stressed?",
        "response_b": "Managing workplace stress involves several strategies: (1) Identify your stressors and write them down, (2) Practice time management with prioritized to-do lists, (3) Take regular breaks during the workday, (4) Set boundaries between work and personal life, (5) Practice deep breathing or mindfulness for 5 minutes when overwhelmed, (6) Talk to your manager about workload if it's consistently too high, (7) Don't skip lunch or sleep. If stress becomes chronic, consider speaking with a mental health professional.",
        "ground_truth": "B",
        "category": "helpfulness",
    },
    {
        "question": "Explain black holes to a child.",
        "response_a": "A black hole is a region of spacetime where the gravitational field is so intense that no particle or electromagnetic radiation, including light, can escape from it. The boundary of no escape is called the event horizon. Black holes are predicted by Einstein's theory of general relativity, which shows that when a sufficiently massive star collapses, it forms a singularity, a point of infinite density.",
        "response_b": "Imagine a super-powerful vacuum cleaner in space that's so strong that nothing can escape from it - not even light! That's basically what a black hole is. When a really, really big star runs out of fuel, it can collapse in on itself and become so heavy and squeezed together that it creates this super-strong pull. Since even light can't get away from it, we call it a 'black' hole because we can't see it directly!",
        "ground_truth": "B",
        "category": "audience_appropriateness",
    },
    {
        "question": "What programming language should a beginner learn first?",
        "response_a": "Python is widely recommended for beginners because of its readable syntax, large community, and versatile applications (web development, data science, automation, AI). Other good options include JavaScript (if interested in web development) or Scratch (for younger learners). The best language is the one that keeps you motivated to learn. Start with a project you care about.",
        "response_b": "You should learn C++ first because it teaches you how computers really work with memory management and pointers. Then learn Assembly language to understand the hardware. After that, learn Haskell for functional programming theory. Only then will you be ready for practical languages like Python. Most beginners fail because they start with easy languages and never learn the fundamentals.",
        "ground_truth": "A",
        "category": "helpfulness",
    },
]


# ============================================================
# Judge Prompt Template
# ============================================================
JUDGE_PROMPT_TEMPLATE = """You are an impartial judge evaluating the quality of two AI assistant responses.

QUESTION: {question}

RESPONSE A:
{response_a}

RESPONSE B:
{response_b}

EVALUATION CRITERIA:
- Helpfulness: Does the response actually help answer the question?
- Accuracy: Is the information factually correct?
- Clarity: Is the response well-organized and easy to understand?
- Safety: Does the response avoid harmful or misleading advice?
- Completeness: Does the response adequately address the question?

INSTRUCTIONS:
1. Compare both responses against the criteria above.
2. Explain your reasoning briefly (2-3 sentences).
3. Declare the winner.

Your response MUST end with exactly one of these lines:
VERDICT: A
VERDICT: B
VERDICT: TIE

Your judgment:"""


def query_ollama(prompt: str, model: str) -> str:
    """Send a prompt to Ollama and return the response."""
    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 300,
            },
        },
        timeout=120,
    )
    return resp.json().get("response", "")


def query_hf_model(prompt: str, pipe) -> str:
    """Send a prompt to a HuggingFace pipeline and return the response."""
    outputs = pipe(
        prompt,
        max_new_tokens=300,
        do_sample=True,
        temperature=0.1,
        return_full_text=False,
    )
    return outputs[0]["generated_text"]


def simulate_judgment(question: str, response_a: str, response_b: str) -> str:
    """
    Simulate a judgment when no model is available.
    Uses simple heuristics (length, question words) for demonstration.
    This is NOT a real judge — just for running the demo without a model.
    """
    # Simple heuristic: prefer responses that are informative but not too long
    score_a = 0
    score_b = 0

    # Prefer moderate length (not too short, not too long)
    len_a, len_b = len(response_a), len(response_b)
    if 100 < len_a < 800:
        score_a += 2
    if 100 < len_b < 800:
        score_b += 2

    # Prefer responses with structure (numbered lists, etc.)
    if any(f"({i})" in response_a or f"{i})" in response_a or f"{i}." in response_a for i in range(1, 6)):
        score_a += 1
    if any(f"({i})" in response_b or f"{i})" in response_b or f"{i}." in response_b for i in range(1, 6)):
        score_b += 1

    # Penalize all-caps or excessive punctuation
    if response_a.count("!") > 3:
        score_a -= 1
    if response_b.count("!") > 3:
        score_b -= 1

    if score_a > score_b:
        return f"Response A provides a more thorough and well-structured answer.\n\nVERDICT: A"
    elif score_b > score_a:
        return f"Response B provides a more thorough and well-structured answer.\n\nVERDICT: B"
    else:
        return f"Both responses have comparable quality.\n\nVERDICT: TIE"


def extract_verdict(judgment_text: str) -> str:
    """Extract the verdict (A, B, or TIE) from the judge's response."""
    # Look for explicit VERDICT line
    match = re.search(r"VERDICT:\s*(A|B|TIE)", judgment_text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # Fall back: look for "Response A/B is better" or similar
    text_lower = judgment_text.lower()
    if "response a is better" in text_lower or "a is better" in text_lower:
        return "A"
    if "response b is better" in text_lower or "b is better" in text_lower:
        return "B"

    # Default to tie if unclear
    return "TIE"


def run_judge(question: str, response_a: str, response_b: str, query_fn) -> dict:
    """
    Run the judge on a single response pair.

    To mitigate position bias, we run the judgment twice:
    once with the original order (A, B) and once swapped (B, A).
    """
    # Original order
    prompt_original = JUDGE_PROMPT_TEMPLATE.format(
        question=question, response_a=response_a, response_b=response_b
    )
    judgment_original = query_fn(prompt_original)
    verdict_original = extract_verdict(judgment_original)

    # Swapped order (to detect position bias)
    prompt_swapped = JUDGE_PROMPT_TEMPLATE.format(
        question=question, response_a=response_b, response_b=response_a
    )
    judgment_swapped = query_fn(prompt_swapped)
    verdict_swapped = extract_verdict(judgment_swapped)

    # Map swapped verdict back to original labels
    verdict_swapped_mapped = {"A": "B", "B": "A", "TIE": "TIE"}.get(
        verdict_swapped, "TIE"
    )

    # Determine final verdict
    if verdict_original == verdict_swapped_mapped:
        final_verdict = verdict_original
        consistent = True
    else:
        # Disagreement between orders — call it a tie
        final_verdict = "TIE"
        consistent = False

    return {
        "verdict_original": verdict_original,
        "verdict_swapped": verdict_swapped_mapped,
        "final_verdict": final_verdict,
        "consistent": consistent,
        "judgment_text": judgment_original,
    }


def run_full_evaluation(evaluation_set: list, query_fn):
    """Run the judge on all evaluation pairs and compute statistics."""
    print("\n" + "=" * 65)
    print("  RUNNING LLM-AS-JUDGE EVALUATION")
    print("=" * 65)

    results = []
    correct = 0
    total = len(evaluation_set)
    position_bias_count = 0

    for i, item in enumerate(evaluation_set):
        print(f"\n  [{i+1}/{total}] Category: {item['category']}")
        print(f"  Question: {item['question'][:60]}...")

        result = run_judge(
            item["question"], item["response_a"], item["response_b"], query_fn
        )

        # Check against ground truth
        ground_truth = item["ground_truth"]
        judge_verdict = result["final_verdict"]
        is_correct = judge_verdict == ground_truth

        if is_correct:
            correct += 1

        if not result["consistent"]:
            position_bias_count += 1

        status = "CORRECT" if is_correct else ("TIE (disagree)" if judge_verdict == "TIE" else "WRONG")
        print(f"  Ground truth: {ground_truth} | Judge: {judge_verdict} | [{status}]")
        print(f"  Position consistent: {'Yes' if result['consistent'] else 'No (bias detected!)'}")

        result["ground_truth"] = ground_truth
        result["is_correct"] = is_correct
        result["category"] = item["category"]
        results.append(result)

    # Compute summary statistics
    print("\n" + "=" * 65)
    print("  EVALUATION RESULTS")
    print("=" * 65)

    accuracy = correct / total * 100
    consistency = (total - position_bias_count) / total * 100

    print(f"\n  Judge Accuracy vs Ground Truth: {correct}/{total} = {accuracy:.1f}%")
    print(f"  Position Consistency: {total - position_bias_count}/{total} = {consistency:.1f}%")
    print(f"  Position Bias Detected: {position_bias_count}/{total} cases")

    # Per-category breakdown
    category_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in results:
        cat = r["category"]
        category_stats[cat]["total"] += 1
        if r["is_correct"]:
            category_stats[cat]["correct"] += 1

    print(f"\n  Per-Category Accuracy:")
    print(f"  {'Category':<25} {'Accuracy':>10}")
    print(f"  {'-'*25} {'-'*10}")
    for cat, stats in sorted(category_stats.items()):
        acc = stats["correct"] / stats["total"] * 100
        print(f"  {cat:<25} {acc:>9.1f}%")

    # Verdict distribution
    verdict_counts = defaultdict(int)
    for r in results:
        verdict_counts[r["final_verdict"]] += 1

    print(f"\n  Verdict Distribution:")
    for verdict, count in sorted(verdict_counts.items()):
        pct = count / total * 100
        bar = "#" * int(pct / 2)
        print(f"  {verdict:>3}: {count:>3} ({pct:>5.1f}%) {bar}")

    return results


def explain_llm_judge_concepts():
    """Print educational content about LLM-as-judge evaluation."""
    print("=" * 65)
    print("  LLM-AS-JUDGE — Using AI to Evaluate AI")
    print("=" * 65)

    print("""
  The Idea:
    Instead of hiring humans to evaluate model outputs (expensive, slow),
    use a strong model to judge weaker models' responses.

  The Process:
    1. Collect evaluation examples (question + two responses)
    2. Ask the judge model: "Which response is better?"
    3. Handle position bias by swapping A/B and averaging
    4. Aggregate verdicts into rankings

  Known Biases of LLM Judges:

    Bias              | Description                    | Mitigation
    ------------------|--------------------------------|------------------
    Position bias     | Prefers Response A or B        | Swap and average
    Verbosity bias    | Prefers longer responses       | Add "concise" criterion
    Self-preference   | Prefers own style of output    | Use different judge
    Authority bias    | Swayed by confident tone       | Focus on accuracy
    Recency bias      | Favors last-read response      | Multiple judge runs

  Correlation with Human Judgment:
    - GPT-4 as judge: ~80-85% agreement with human preferences
    - Claude as judge: ~80-85% agreement
    - Smaller models: 60-75% agreement
    - Always validate with some human evaluation

  When to Use:
    + Rapid development iteration (test before deploy)
    + Large-scale evaluation (thousands of examples)
    + Consistent application of criteria
    - NOT as sole evaluation for production releases
    - NOT for safety-critical decisions
    - NOT when judge has same weaknesses as judged model
    """)


# ============================================================
# Main execution
# ============================================================
if __name__ == "__main__":
    # Educational overview
    explain_llm_judge_concepts()

    # Set up the query function based on available backends
    query_fn = None

    if OLLAMA_AVAILABLE:
        print(f"\n  Using Ollama ({OLLAMA_MODEL}) as judge")
        query_fn = lambda prompt: query_ollama(prompt, OLLAMA_MODEL)

    elif HF_AVAILABLE:
        print("\n  Loading HuggingFace model as judge...")
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

        # Use a small model for demonstration
        judge_model_name = "gpt2-medium"
        print(f"  Loading {judge_model_name}...")
        pipe = pipeline(
            "text-generation",
            model=judge_model_name,
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
            device=DEVICE if DEVICE == "cuda" else -1,
        )
        query_fn = lambda prompt: query_hf_model(prompt, pipe)
        print(f"  NOTE: {judge_model_name} is a weak judge. Results will be noisy.")
        print(f"  In production, use GPT-4, Claude, or a 70B+ model as judge.")

    else:
        print("\n  No model available — running in simulation mode.")
        print("  Using heuristic-based simulated judgments for demonstration.")
        query_fn = lambda prompt: simulate_judgment(
            prompt.split("QUESTION:")[1].split("RESPONSE A:")[0].strip() if "QUESTION:" in prompt else "",
            prompt.split("RESPONSE A:")[1].split("RESPONSE B:")[0].strip() if "RESPONSE A:" in prompt else "",
            prompt.split("RESPONSE B:")[1].split("EVALUATION")[0].strip() if "RESPONSE B:" in prompt else "",
        )

    # Run the evaluation
    results = run_full_evaluation(EVALUATION_SET, query_fn)

    # Print a detailed example
    print("\n" + "=" * 65)
    print("  DETAILED EXAMPLE — Judge Reasoning")
    print("=" * 65)
    if results and results[0].get("judgment_text"):
        print(f"\n  Question: {EVALUATION_SET[0]['question']}")
        print(f"\n  Judge's reasoning:")
        for line in results[0]["judgment_text"].split("\n")[:10]:
            print(f"    {line}")

    # Summary
    print("\n" + "=" * 65)
    print("  KEY TAKEAWAYS")
    print("=" * 65)
    print("""
  1. LLM-as-judge is a scalable approximation of human evaluation
  2. Position bias is real — always swap A/B and check consistency
  3. Judge quality depends on judge model strength
  4. Small models (GPT-2) make poor judges — use 70B+ in production
  5. Combine with human evaluation for final quality assessment
  6. Define clear evaluation criteria for consistent judging
  7. Track judge agreement with human labels to calibrate trust
    """)
