# Step 04: Automated Evaluation at Scale

## Prerequisites
- Understanding of LLM benchmarks (Step 02)
- Familiarity with text similarity concepts
- Basic understanding of NLP metrics (BLEU, ROUGE concepts)
- Experience running Python scripts with ML libraries

## The Big Idea

Once you move beyond simple multiple-choice benchmarks, you need more sophisticated ways to evaluate model outputs automatically. Traditional NLP metrics like BLEU (used in machine translation) and ROUGE (used in summarization) measure surface-level text overlap, but they miss semantic meaning — a paraphrase scores poorly even if it conveys the same information. Newer metrics like BERTScore use neural embeddings to capture semantic similarity, providing a more meaningful evaluation of text generation quality.

The modern approach to automated evaluation at scale uses standardized frameworks. The Eleuther AI LM Evaluation Harness (lm-eval) has become the standard tool for running benchmarks reproducibly. HELM (Holistic Evaluation of Language Models) from Stanford evaluates models across many dimensions simultaneously. These frameworks handle the complexity of prompt formatting, output parsing, and metric computation, making it possible to evaluate models consistently across dozens of tasks with a single command.

In production, automated evaluation becomes "eval-driven development" — you build a test suite of prompts and expected behaviors, then run it before and after every model change. This is analogous to unit testing in software engineering. If your evaluation suite catches regressions before deployment, you can iterate confidently. The key insight is that evaluation should be continuous and automated, not a one-time activity.

## Key Concepts

### 1. BLEU Score (Bilingual Evaluation Understudy)

Originally designed for machine translation. Measures n-gram overlap between generated text and reference text.

```
BLEU computes precision of n-grams (1-gram, 2-gram, 3-gram, 4-gram)
then combines them with a brevity penalty.

Example:
  Reference: "The cat sat on the mat"
  Generated: "The cat is on the mat"

  1-gram matches: the, cat, on, the, mat (5/6 = 0.83)
  2-gram matches: the cat, on the, the mat (3/5 = 0.60)
  3-gram matches: (none match exactly)

  BLEU = BP * exp(0.25 * sum(log(precision_n)))

Score range: 0 to 1 (higher = more overlap with reference)

Limitations:
  - Penalizes valid paraphrases ("The cat was sitting on the mat")
  - Doesn't understand meaning, only surface-level matches
  - Still used because it's fast, deterministic, and well-understood
```

### 2. ROUGE Score (Recall-Oriented Understudy for Gisting Evaluation)

Designed for summarization evaluation. Measures recall of reference n-grams.

```
ROUGE-N: n-gram recall
  ROUGE-1: unigram recall
  ROUGE-2: bigram recall

ROUGE-L: Longest Common Subsequence

Example:
  Reference: "The president gave a speech about climate change"
  Summary:   "The president discussed climate policies"

  ROUGE-1 recall: {the, president, climate} / 8 words = 0.375
  ROUGE-1 precision: {the, president, climate} / 5 words = 0.60
  ROUGE-1 F1: harmonic mean = 0.46

ROUGE vs BLEU:
  BLEU emphasizes precision (is every generated word in the reference?)
  ROUGE emphasizes recall (is every reference word in the generated text?)
```

### 3. BERTScore (Semantic Similarity)

Uses BERT embeddings to compute semantic similarity, not just word overlap.

```
How it works:
  1. Encode reference tokens with BERT -> embeddings R1, R2, ..., Rn
  2. Encode generated tokens with BERT -> embeddings G1, G2, ..., Gm
  3. For each generated token, find most similar reference token
  4. Average similarity scores

             Reference tokens
             R1    R2    R3    R4
  G1       [ 0.9   0.3   0.2   0.1 ]  -> max = 0.9
  G2       [ 0.2   0.8   0.4   0.1 ]  -> max = 0.8
  G3       [ 0.1   0.3   0.7   0.2 ]  -> max = 0.7

  Precision = mean(max per row) = (0.9 + 0.8 + 0.7) / 3 = 0.80
  Recall computed similarly (max per column)
  F1 = harmonic mean

Advantages over BLEU/ROUGE:
  + Captures paraphrases ("happy" ~ "joyful" get high similarity)
  + Works across languages
  + More robust to word order changes
```

### 4. LM Evaluation Harness (lm-eval)

The standard framework for benchmarking language models.

```
Installation: pip install lm-eval

Usage:
  lm_eval --model hf \
          --model_args pretrained=meta-llama/Llama-3-8B \
          --tasks mmlu,hellaswag,arc_easy \
          --batch_size 8

Features:
  - 200+ built-in tasks (MMLU, HellaSwag, GSM8K, etc.)
  - Standardized prompt formatting
  - Multiple model backends (HuggingFace, vLLM, OpenAI API)
  - Reproducible results
  - Used by the Open LLM Leaderboard

Custom tasks:
  You can add your own evaluation tasks by defining:
  - Prompt template
  - Input data format
  - Answer extraction method
  - Scoring metric
```

### 5. HELM (Holistic Evaluation of Language Models)

Stanford's comprehensive evaluation framework.

```
HELM evaluates across multiple dimensions simultaneously:

  Accuracy     |  How often is the model correct?
  Calibration  |  Does confidence match accuracy?
  Robustness   |  Does performance hold across perturbations?
  Fairness     |  Is performance equal across demographics?
  Bias         |  Does the model show systematic biases?
  Toxicity     |  Does the model generate harmful content?
  Efficiency   |  How fast/cheap is inference?

The philosophy: a single accuracy number is insufficient.
A model should be evaluated holistically across all
dimensions that matter for responsible deployment.
```

### 6. Custom Evaluation Suites

Building your own evaluation pipeline for specific use cases.

```
Structure of a custom eval suite:

  evaluation_suite/
    tasks/
      customer_support.jsonl    # Domain-specific test cases
      code_generation.jsonl     # Code correctness tests
      factual_qa.jsonl          # Fact-checking tests
    metrics/
      exact_match.py            # Is the answer exactly right?
      contains_answer.py        # Does output contain the answer?
      code_execution.py         # Does generated code run?
    run_eval.py                 # Main evaluation script

Each test case:
  {"prompt": "...", "expected": "...", "metric": "exact_match"}
  {"prompt": "...", "expected": "...", "metric": "contains_answer"}
  {"prompt": "...", "test_code": "...", "metric": "code_execution"}
```

### 7. Eval-Driven Development

The practice of running evaluations before and after every change.

```
Workflow:
  1. Define evaluation suite (test cases + metrics)
  2. Run baseline evaluation (current model)
  3. Make a change (fine-tune, prompt engineer, etc.)
  4. Run evaluation again
  5. Compare: did the change help or hurt?
  6. Only deploy if evaluation shows improvement

  Before Change        After Change
  MMLU:    72.3%  ->   MMLU:    73.1%   (+0.8 improvement)
  GSM8K:   45.2%  ->   GSM8K:   47.8%   (+2.6 improvement)
  Safety:  91.0%  ->   Safety:  90.5%   (-0.5 REGRESSION!)

  Decision: Don't deploy! Safety regressed.

This is the ML equivalent of CI/CD — continuous evaluation.
```

## Code Walkthrough

**Files:**
- `automated_eval.py` — Implements BLEU, ROUGE, and BERTScore computation from scratch (with explanations), then uses standard libraries. Builds a custom evaluation task for summarization. Demonstrates how to structure an automated evaluation pipeline. Shows how to compare model performance before and after changes.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module13_evaluation/step04_automated_evaluation/

# Install optional dependencies for BERTScore
pip install rouge-score bert-score nltk 2>/dev/null

python automated_eval.py
```

Expected runtime: 5-10 minutes.

## Exercises

1. **BLEU vs BERTScore**: Create pairs of sentences that are paraphrases (same meaning, different words). Compute BLEU and BERTScore for each pair. When does BERTScore significantly outperform BLEU?

2. **Custom Evaluation Task**: Build a custom evaluation task for a domain you care about (e.g., cooking advice, travel recommendations, technical support). Write 20 test cases with expected outputs and appropriate metrics.

3. **Metric Correlation**: Run BLEU, ROUGE, and BERTScore on 50 generated summaries. How well do the metrics correlate with each other? Which metric best matches your own judgment of quality?

4. **Regression Detection**: Modify a model (change temperature, system prompt, or fine-tune) and run your evaluation suite before and after. Can you detect the change in the metrics?

5. **Adversarial Examples**: Find cases where BLEU gives a high score but the output is clearly wrong, or where BERTScore gives a low score but the output is clearly good. What does this tell you about the limitations of automated metrics?

## Key Takeaway

Automated evaluation enables continuous, scalable assessment of model quality. Traditional metrics (BLEU, ROUGE) measure surface-level overlap and remain useful for standardized comparisons, while semantic metrics (BERTScore) better capture meaning. The real power comes from building custom evaluation suites tailored to your specific use case and running them as part of an eval-driven development workflow — evaluating before and after every change, catching regressions before they reach users.
