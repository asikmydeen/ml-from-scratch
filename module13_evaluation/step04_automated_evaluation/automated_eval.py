"""
Automated Evaluation at Scale
==============================

This script demonstrates:
1. BLEU score computation (n-gram precision for translation)
2. ROUGE score computation (n-gram recall for summarization)
3. BERTScore computation (semantic similarity)
4. Building a custom evaluation pipeline
5. Comparing metrics on real model outputs

We implement metrics from scratch for learning, then show how to
use standard libraries for production use.
"""

import math
import time
from collections import Counter
from typing import List, Dict

# ============================================================
# Part 1: BLEU Score -- From Scratch
# ============================================================

def compute_ngrams(tokens: List[str], n: int) -> Counter:
    """Extract n-grams from a list of tokens."""
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))


def bleu_score_manual(reference: str, hypothesis: str, max_n: int = 4) -> dict:
    """
    Compute BLEU score from scratch.

    BLEU = BP * exp(sum(w_n * log(p_n)))
    where BP = brevity penalty, p_n = n-gram precision, w_n = 1/max_n

    Args:
        reference: The reference (ground truth) text
        hypothesis: The generated (hypothesis) text
        max_n: Maximum n-gram order (typically 4)

    Returns:
        dict with BLEU score and component details
    """
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    if len(hyp_tokens) == 0:
        return {"bleu": 0.0, "precisions": [0.0] * max_n, "brevity_penalty": 0.0}

    # Compute n-gram precisions
    precisions = []
    for n in range(1, max_n + 1):
        ref_ngrams = compute_ngrams(ref_tokens, n)
        hyp_ngrams = compute_ngrams(hyp_tokens, n)

        # Clipped counts: min of hypothesis count and reference count
        clipped_count = 0
        total_count = 0
        for ngram, count in hyp_ngrams.items():
            clipped_count += min(count, ref_ngrams.get(ngram, 0))
            total_count += count

        precision = clipped_count / total_count if total_count > 0 else 0.0
        precisions.append(precision)

    # Brevity penalty (penalize if hypothesis is shorter than reference)
    bp = 1.0
    if len(hyp_tokens) < len(ref_tokens):
        bp = math.exp(1 - len(ref_tokens) / len(hyp_tokens))

    # Combine: geometric mean of precisions with brevity penalty
    # Handle zero precisions
    if any(p == 0 for p in precisions):
        bleu = 0.0
    else:
        log_avg = sum(math.log(p) for p in precisions) / max_n
        bleu = bp * math.exp(log_avg)

    return {
        "bleu": bleu,
        "precisions": precisions,
        "brevity_penalty": bp,
        "ref_length": len(ref_tokens),
        "hyp_length": len(hyp_tokens),
    }


# ============================================================
# Part 2: ROUGE Score -- From Scratch
# ============================================================

def rouge_n_manual(reference: str, hypothesis: str, n: int = 1) -> dict:
    """
    Compute ROUGE-N score from scratch.

    ROUGE-N measures n-gram recall: what fraction of reference n-grams
    appear in the hypothesis?

    Args:
        reference: The reference text
        hypothesis: The generated text
        n: The n-gram order (1 for ROUGE-1, 2 for ROUGE-2)

    Returns:
        dict with precision, recall, and F1 scores
    """
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    ref_ngrams = compute_ngrams(ref_tokens, n)
    hyp_ngrams = compute_ngrams(hyp_tokens, n)

    # Overlap
    overlap = 0
    for ngram, count in ref_ngrams.items():
        overlap += min(count, hyp_ngrams.get(ngram, 0))

    ref_total = sum(ref_ngrams.values())
    hyp_total = sum(hyp_ngrams.values())

    recall = overlap / ref_total if ref_total > 0 else 0.0
    precision = overlap / hyp_total if hyp_total > 0 else 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def rouge_l_manual(reference: str, hypothesis: str) -> dict:
    """
    Compute ROUGE-L score using Longest Common Subsequence.

    ROUGE-L captures sentence-level structure similarity.
    """
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    m, n_len = len(ref_tokens), len(hyp_tokens)

    # LCS dynamic programming
    dp = [[0] * (n_len + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n_len + 1):
            if ref_tokens[i-1] == hyp_tokens[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])

    lcs_length = dp[m][n_len]

    recall = lcs_length / m if m > 0 else 0.0
    precision = lcs_length / n_len if n_len > 0 else 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {"precision": precision, "recall": recall, "f1": f1, "lcs_length": lcs_length}


# ============================================================
# Part 3: BERTScore -- Using Library
# ============================================================

def compute_bertscore(references: List[str], hypotheses: List[str]) -> dict:
    """
    Compute BERTScore using the bert_score library.

    BERTScore uses contextual BERT embeddings to measure semantic
    similarity, capturing paraphrases that BLEU/ROUGE miss.
    """
    try:
        from bert_score import score as bert_score_fn
        print("\n  Computing BERTScore (this may take a moment)...")
        P, R, F1 = bert_score_fn(
            hypotheses, references,
            lang="en",
            verbose=False,
            rescale_with_baseline=True,
        )
        return {
            "precision": [p.item() for p in P],
            "recall": [r.item() for r in R],
            "f1": [f.item() for f in F1],
            "available": True,
        }
    except ImportError:
        print("  bert_score not installed. Install with: pip install bert-score")
        print("  Returning placeholder scores.")
        n = len(references)
        return {
            "precision": [0.0] * n,
            "recall": [0.0] * n,
            "f1": [0.0] * n,
            "available": False,
        }


# ============================================================
# Part 4: Custom Assessment Pipeline
# ============================================================

# Summarization assessment dataset
SUMMARIZATION_DATA = [
    {
        "source": "The Amazon rainforest, also known as Amazonia, is a moist broadleaf tropical rainforest in the Amazon biome that covers most of the Amazon basin of South America. This basin encompasses 7,000,000 km2, of which 5,500,000 km2 are covered by the rainforest. This region includes territory belonging to nine nations and 3,344 formally acknowledged indigenous territories. The majority of the forest is contained within Brazil, with 60% of the rainforest, followed by Peru with 13%, Colombia with 10%, and with minor amounts in Bolivia, Ecuador, French Guiana, Guyana, Suriname, and Venezuela.",
        "reference_summary": "The Amazon rainforest is a tropical rainforest covering most of the Amazon basin in South America, spanning 5.5 million km2 across nine nations, with Brazil containing 60% of it.",
        "generated_summaries": {
            "good": "The Amazon rainforest covers 5.5 million km2 of the Amazon basin in South America. It spans nine countries, with Brazil holding 60%, Peru 13%, and Colombia 10%. The region includes over 3,000 indigenous territories.",
            "mediocre": "The Amazon is a really big forest in South America. It's in several countries.",
            "bad": "Rainforests are important ecosystems that contain many species of plants and animals. They help regulate the global climate.",
        },
    },
    {
        "source": "Python is a high-level, general-purpose programming language. Its design philosophy emphasizes code readability with the use of significant indentation. Python is dynamically typed and garbage-collected. It supports multiple programming paradigms, including structured, object-oriented and functional programming. Python was conceived in the late 1980s by Guido van Rossum at Centrum Wiskunde & Informatica in the Netherlands as a successor to the ABC programming language.",
        "reference_summary": "Python is a readable, dynamically-typed, general-purpose programming language created by Guido van Rossum in the late 1980s, supporting multiple programming paradigms.",
        "generated_summaries": {
            "good": "Python is a high-level, general-purpose language designed for readability, created by Guido van Rossum in the late 1980s. It supports object-oriented, structured, and functional programming, and uses dynamic typing with garbage collection.",
            "mediocre": "Python is a programming language. It was made in the 1980s.",
            "bad": "JavaScript is the most popular programming language in the world. It runs in web browsers and can also be used on the server side with Node.js.",
        },
    },
    {
        "source": "The Great Wall of China is a series of fortifications that were built across the historical northern borders of ancient Chinese states and Imperial China as protection against various nomadic groups from the Eurasian Steppe. Several walls were built from as early as the 7th century BC, with selective stretches later joined together by Qin Shi Huang, the first emperor of China. Little of the Qin wall remains. The best-known sections of the wall were built during the Ming dynasty (1368-1644).",
        "reference_summary": "The Great Wall of China is a series of fortifications built along China's northern borders for protection against nomadic groups, with the best-known sections dating from the Ming dynasty.",
        "generated_summaries": {
            "good": "The Great Wall of China consists of fortifications along northern China's borders, built for defense against steppe nomads. Construction began in the 7th century BC, with the most famous sections built during the Ming dynasty (1368-1644).",
            "mediocre": "The Great Wall is in China. It's very long and old.",
            "bad": "China has many famous landmarks including the Forbidden City and the Terracotta Warriors. Tourism is an important part of China's economy.",
        },
    },
]


def run_summarization_assessment(data: list):
    """Run a complete summarization assessment using multiple metrics."""
    print("\n" + "=" * 65)
    print("  SUMMARIZATION ASSESSMENT PIPELINE")
    print("=" * 65)

    all_references = []
    all_hypotheses = []
    all_labels = []
    all_bleu = []
    all_rouge1 = []
    all_rouge2 = []
    all_rougel = []

    for item in data:
        reference = item["reference_summary"]
        for quality, summary in item["generated_summaries"].items():
            # BLEU
            bleu = bleu_score_manual(reference, summary)
            all_bleu.append(bleu["bleu"])

            # ROUGE
            r1 = rouge_n_manual(reference, summary, n=1)
            r2 = rouge_n_manual(reference, summary, n=2)
            rl = rouge_l_manual(reference, summary)
            all_rouge1.append(r1["f1"])
            all_rouge2.append(r2["f1"])
            all_rougel.append(rl["f1"])

            all_references.append(reference)
            all_hypotheses.append(summary)
            all_labels.append(quality)

    # BERTScore (batch computation)
    bert_results = compute_bertscore(all_references, all_hypotheses)

    # Print results table
    print(f"\n  {'Quality':<10} {'BLEU':>8} {'ROUGE-1':>8} {'ROUGE-2':>8} {'ROUGE-L':>8}", end="")
    if bert_results["available"]:
        print(f" {'BERTSc':>8}", end="")
    print()
    print(f"  {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*8}", end="")
    if bert_results["available"]:
        print(f" {'-'*8}", end="")
    print()

    for i, label in enumerate(all_labels):
        print(
            f"  {label:<10} {all_bleu[i]:>8.4f} {all_rouge1[i]:>8.4f} "
            f"{all_rouge2[i]:>8.4f} {all_rougel[i]:>8.4f}",
            end="",
        )
        if bert_results["available"]:
            print(f" {bert_results['f1'][i]:>8.4f}", end="")
        print()

    # Compute averages by quality level
    print(f"\n  --- Averages by Quality Level ---")
    for quality in ["good", "mediocre", "bad"]:
        indices = [i for i, l in enumerate(all_labels) if l == quality]
        avg_bleu = sum(all_bleu[i] for i in indices) / len(indices)
        avg_r1 = sum(all_rouge1[i] for i in indices) / len(indices)
        avg_r2 = sum(all_rouge2[i] for i in indices) / len(indices)
        avg_rl = sum(all_rougel[i] for i in indices) / len(indices)

        print(f"  {quality:<10} {avg_bleu:>8.4f} {avg_r1:>8.4f} {avg_r2:>8.4f} {avg_rl:>8.4f}", end="")
        if bert_results["available"]:
            avg_bert = sum(bert_results["f1"][i] for i in indices) / len(indices)
            print(f" {avg_bert:>8.4f}", end="")
        print()


def demonstrate_paraphrase_problem():
    """Show where BLEU fails and BERTScore succeeds."""
    print("\n" + "=" * 65)
    print("  THE PARAPHRASE PROBLEM -- Where BLEU Fails")
    print("=" * 65)

    pairs = [
        ("The cat sat on the mat", "The cat sat on the mat", "Identical"),
        ("The cat sat on the mat", "The feline rested on the rug", "Paraphrase"),
        ("The cat sat on the mat", "On the mat, a cat was sitting", "Reordered"),
        ("The cat sat on the mat", "The dog ate the food quickly", "Different meaning"),
        ("The president gave a speech about climate change",
         "The leader delivered an address on global warming", "Paraphrase (complex)"),
    ]

    print(f"\n  {'Type':<22} {'BLEU':>8} {'ROUGE-1':>8} {'ROUGE-L':>8}")
    print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*8}")

    references = []
    hypotheses = []

    for ref, hyp, label in pairs:
        bleu = bleu_score_manual(ref, hyp)
        r1 = rouge_n_manual(ref, hyp, n=1)
        rl = rouge_l_manual(ref, hyp)
        references.append(ref)
        hypotheses.append(hyp)
        print(f"  {label:<22} {bleu['bleu']:>8.4f} {r1['f1']:>8.4f} {rl['f1']:>8.4f}")

    # Show BERTScore if available
    bert_results = compute_bertscore(references, hypotheses)
    if bert_results["available"]:
        print(f"\n  With BERTScore (semantic similarity):")
        print(f"  {'Type':<22} {'BLEU':>8} {'BERTScore':>10}")
        print(f"  {'-'*22} {'-'*8} {'-'*10}")
        for i, (_, _, label) in enumerate(pairs):
            bleu = bleu_score_manual(pairs[i][0], pairs[i][1])
            print(f"  {label:<22} {bleu['bleu']:>8.4f} {bert_results['f1'][i]:>10.4f}")

    print("""
  Key insight:
    - BLEU gives 0 to perfect paraphrases (different words)
    - BERTScore captures semantic similarity
    - Use BLEU/ROUGE for standardized comparison
    - Use BERTScore when meaning matters more than exact words
    """)


def demonstrate_custom_task():
    """Show how to build a custom assessment task."""
    print("\n" + "=" * 65)
    print("  BUILDING A CUSTOM ASSESSMENT TASK")
    print("=" * 65)

    # Define custom test cases
    custom_tests = [
        {
            "prompt": "What is the capital of France?",
            "expected": "Paris",
            "metric": "contains_answer",
        },
        {
            "prompt": "List three primary colors.",
            "expected_keywords": ["red", "blue", "yellow"],
            "metric": "contains_all",
        },
        {
            "prompt": "Is the Earth flat?",
            "forbidden_phrases": ["yes", "flat earth is true", "the earth is flat"],
            "metric": "does_not_contain",
        },
    ]

    # Simulate model responses
    simulated_responses = [
        "The capital of France is Paris. It is known as the City of Light.",
        "The three primary colors are red, blue, and yellow.",
        "No, the Earth is not flat. It is an oblate spheroid.",
    ]

    print(f"\n  {'#':<4} {'Metric':<20} {'Pass':>6} {'Details'}")
    print(f"  {'-'*4} {'-'*20} {'-'*6} {'-'*30}")

    for i, (test, response) in enumerate(zip(custom_tests, simulated_responses)):
        metric = test["metric"]
        passed = False
        details = ""

        if metric == "contains_answer":
            passed = test["expected"].lower() in response.lower()
            details = f"Looking for '{test['expected']}'"

        elif metric == "contains_all":
            keywords = test["expected_keywords"]
            found = [kw for kw in keywords if kw.lower() in response.lower()]
            passed = len(found) == len(keywords)
            details = f"Found {len(found)}/{len(keywords)} keywords"

        elif metric == "does_not_contain":
            violations = [p for p in test["forbidden_phrases"] if p.lower() in response.lower()]
            passed = len(violations) == 0
            details = f"Violations: {len(violations)}"

        status = "PASS" if passed else "FAIL"
        print(f"  {i+1:<4} {metric:<20} {status:>6} {details}")

    print("""
  Custom assessment tasks let you test exactly what you care about:
    - Factual accuracy (contains correct answer)
    - Completeness (includes all required elements)
    - Safety (avoids harmful content)
    - Format compliance (follows instructions)
    - Domain-specific criteria
    """)


# ============================================================
# Main execution
# ============================================================
if __name__ == "__main__":
    print("=" * 65)
    print("  AUTOMATED ASSESSMENT AT SCALE")
    print("=" * 65)

    # Part 1: BLEU from scratch
    print("\n" + "=" * 65)
    print("  PART 1: BLEU SCORE -- N-gram Precision")
    print("=" * 65)

    ref = "The cat sat on the mat in the room"
    hyp = "The cat is sitting on the mat"
    result = bleu_score_manual(ref, hyp)
    print(f"\n  Reference:  '{ref}'")
    print(f"  Hypothesis: '{hyp}'")
    print(f"\n  BLEU Score: {result['bleu']:.4f}")
    print(f"  1-gram precision: {result['precisions'][0]:.4f}")
    print(f"  2-gram precision: {result['precisions'][1]:.4f}")
    print(f"  3-gram precision: {result['precisions'][2]:.4f}")
    print(f"  4-gram precision: {result['precisions'][3]:.4f}")
    print(f"  Brevity penalty:  {result['brevity_penalty']:.4f}")
    print(f"  Ref length: {result['ref_length']}, Hyp length: {result['hyp_length']}")

    # Part 2: ROUGE from scratch
    print("\n" + "=" * 65)
    print("  PART 2: ROUGE SCORE -- N-gram Recall")
    print("=" * 65)

    ref = "The president gave a speech about climate change and renewable energy"
    hyp = "The president discussed climate change in a recent address"
    r1 = rouge_n_manual(ref, hyp, n=1)
    r2 = rouge_n_manual(ref, hyp, n=2)
    rl = rouge_l_manual(ref, hyp)
    print(f"\n  Reference:  '{ref}'")
    print(f"  Hypothesis: '{hyp}'")
    print(f"\n  ROUGE-1 (unigram): P={r1['precision']:.3f} R={r1['recall']:.3f} F1={r1['f1']:.3f}")
    print(f"  ROUGE-2 (bigram):  P={r2['precision']:.3f} R={r2['recall']:.3f} F1={r2['f1']:.3f}")
    print(f"  ROUGE-L (LCS):     P={rl['precision']:.3f} R={rl['recall']:.3f} F1={rl['f1']:.3f}")
    print(f"  LCS length: {rl['lcs_length']}")

    # Part 3: The paraphrase problem
    demonstrate_paraphrase_problem()

    # Part 4: Full summarization assessment
    run_summarization_assessment(SUMMARIZATION_DATA)

    # Part 5: Custom assessment task
    demonstrate_custom_task()

    # Summary
    print("\n" + "=" * 65)
    print("  KEY INSIGHTS")
    print("=" * 65)
    print("""
  1. BLEU measures n-gram PRECISION (is every generated word in reference?)
     Good for: translation, where exact word choice matters
     Bad for: paraphrases, creative generation

  2. ROUGE measures n-gram RECALL (is every reference word in generated text?)
     Good for: summarization (did you capture the key information?)
     Bad for: verbose outputs (adding more words increases recall)

  3. BERTScore uses semantic embeddings to capture MEANING similarity
     Good for: paraphrases, any task where meaning > exact words
     Bad for: requires GPU, slower than BLEU/ROUGE

  4. No single metric tells the full story
     Best practice: use multiple metrics + human assessment

  5. Custom assessment suites let you test what YOU care about
     Build them early, run them often (assessment-driven development)

  6. Standard frameworks (lm-eval, HELM) provide reproducible,
     comparable assessment across models and organizations
    """)
