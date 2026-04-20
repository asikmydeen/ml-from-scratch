# Step 02: Benchmarks Overview — Standard LLM Evaluation

## Prerequisites
- Understanding of language models and how they generate text
- Familiarity with multiple-choice question answering
- Basic understanding of perplexity (Step 01)
- Comfort running Python scripts with HuggingFace models

## The Big Idea

How do you know if one language model is better than another? Perplexity measures prediction quality, but it does not tell you whether a model can answer science questions, solve math problems, or write correct code. Benchmarks are standardized test suites that measure specific capabilities. Just like standardized tests for students (SAT, GRE), LLM benchmarks provide a common yardstick for comparing models across organizations and time.

The LLM evaluation landscape has converged on a set of widely-used benchmarks. MMLU tests broad knowledge across 57 academic subjects. HellaSwag tests commonsense reasoning about everyday situations. GSM8K tests grade-school math. HumanEval tests code generation. These benchmarks are run using standardized frameworks like the Eleuther AI LM Evaluation Harness, and results are aggregated on leaderboards like the Open LLM Leaderboard and Chatbot Arena.

However, benchmarks have serious limitations. Models can be trained on benchmark data (contamination), leading to inflated scores that do not reflect real capability. Some benchmarks are saturated — models score so high that the benchmark no longer differentiates between them. And many important capabilities (creativity, helpfulness, safety) are not captured by any benchmark. The most trusted evaluation today is Chatbot Arena, where real users compare models head-to-head in blind tests, producing ELO ratings similar to chess rankings.

## Key Concepts

### 1. MMLU (Massive Multitask Language Understanding)

57 subjects, from abstract algebra to world religions. Multiple choice (A/B/C/D).

```
Example question (high school physics):
Q: A 2 kg ball is thrown vertically upward with an initial velocity
   of 10 m/s. What is the maximum height reached?
A) 2.5 m    B) 5.0 m    C) 10.0 m    D) 20.0 m
Answer: B

Scoring: accuracy (% correct)
Format: few-shot (5 examples given, then test question)

State-of-the-art: GPT-4 ~86%, LLaMA-3-70B ~82%
Random baseline: 25% (4 choices)
```

MMLU tests breadth of knowledge. A model that scores well on MMLU has absorbed information from many domains during training.

### 2. HellaSwag (Commonsense Reasoning)

Tests whether the model can predict the most plausible continuation of a scenario.

```
Context: "A woman is outside with a bucket and a dog. The dog
is running around trying to avoid a bath. She..."

A) ...gives the dog a treat and walks away
B) ...catches the dog and puts it in the bucket of water
C) ...starts to read a book while the dog plays
D) ...calls a taxi to take the dog to the vet

Answer: B (commonsense: she's trying to bathe the dog)

Scoring: accuracy
State-of-the-art: >95% (nearly saturated)
```

### 3. GSM8K (Grade School Math 8K)

8,500 grade school math word problems requiring multi-step reasoning.

```
Q: Janet's ducks lay 16 eggs per day. She eats three for breakfast
   every morning and bakes muffins for her friends every day with
   four. She sells the remainder at the farmers' market daily for
   $2 per fresh duck egg. How much in dollars does she make every
   day at the farmers' market?

A: Janet sells 16 - 3 - 4 = 9 duck eggs a day.
   She makes 9 * $2 = $18 per day.
   Answer: 18

Scoring: exact match on final numerical answer
Format: chain-of-thought prompting helps significantly
State-of-the-art: GPT-4 ~92%, smaller models ~50-70%
```

### 4. HumanEval (Code Generation)

164 programming challenges. The model must write a Python function from a docstring.

```
def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """Check if in given list of numbers, are any two numbers closer
    to each other than given threshold.
    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)
    False
    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)
    True
    """

Scoring: pass@k (does the code pass all test cases?)
  pass@1 = first attempt passes
  pass@10 = any of 10 attempts passes
State-of-the-art: GPT-4 ~86% pass@1
```

### 5. Other Important Benchmarks

```
Benchmark        | Tests                    | Format           | Notes
-----------------|--------------------------|------------------|------------------
TruthfulQA       | Avoiding misconceptions  | Multiple choice  | Tests if model
                 |                          |                  | repeats common myths
Winogrande       | Pronoun resolution       | Fill in blank    | "The trophy
                 |                          |                  | didn't fit in the
                 |                          |                  | suitcase because
                 |                          |                  | it was too [big]"
ARC              | Science questions        | Multiple choice  | Grade school level
                 | (Easy + Challenge)       |                  |
BBH              | BigBench Hard            | Various          | 23 hardest tasks
                 | (23 tasks)               |                  | from BIG-Bench
MATH             | Competition math         | Free-form        | AMC/AIME level
DROP             | Reading comprehension    | Extractive       | Requires discrete
                 | with discrete reasoning  |                  | reasoning over text
```

### 6. Leaderboards and Rankings

```
Open LLM Leaderboard (HuggingFace):
  - Runs benchmarks automatically on submitted models
  - Standardized evaluation using LM Eval Harness
  - Tracks: MMLU, ARC, HellaSwag, TruthfulQA, Winogrande, GSM8K
  - Open and transparent

Chatbot Arena (LMSYS):
  - Real users chat with two anonymous models side-by-side
  - Users vote for the better response
  - ELO rating system (like chess)
  - Most trusted ranking because it reflects real usage
  - Harder to game than automated benchmarks

  ELO Rating Examples:
    GPT-4-turbo:  ~1250
    Claude-3:     ~1240
    LLaMA-3-70B:  ~1180
    Mixtral-8x7B: ~1110
```

### 7. Limitations of Benchmarks

```
Problem               | Description                          | Impact
----------------------|--------------------------------------|------------------
Contamination         | Model trained on benchmark data      | Inflated scores
Saturation            | Models all score >95%                | Can't differentiate
Narrow evaluation     | Tests specific format (MCQ)          | Misses real skills
Gaming                | Optimizing for benchmark, not quality | Goodhart's law
Static                | Benchmarks don't change              | Stale over time
Format sensitivity    | Small prompt changes = big score     | Fragile results
                      | differences                          |

The fundamental problem: benchmarks measure WHAT WE CAN TEST,
not WHAT WE CARE ABOUT. We care about helpfulness, safety,
creativity — these are hard to reduce to a multiple choice test.
```

## Code Walkthrough

**Files:**
- `run_benchmarks.py` — Loads a model and runs it on a curated subset of MMLU (20 questions across subjects) and GSM8K (20 math word problems). Demonstrates how to format prompts correctly for each benchmark, extract model answers, and compute accuracy scores. Shows the difference between zero-shot and few-shot evaluation.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module13_evaluation/step02_benchmarks_overview/
python run_benchmarks.py
```

Expected runtime: 5-10 minutes (model inference on benchmark questions).

## Exercises

1. **Benchmark Sensitivity**: Change the few-shot prompt format (e.g., add "Let's think step by step" before the answer for GSM8K). How much does chain-of-thought prompting improve math scores?

2. **Model Size Scaling**: Run the benchmarks on GPT-2 Small vs GPT-2 Medium vs GPT-2 Large. Plot accuracy vs model size. Is the relationship linear or logarithmic?

3. **Custom Benchmark**: Create your own 10-question benchmark on a topic you know well. Run a model on it. How does its score compare to the standard benchmarks?

4. **Prompt Format Matters**: For MMLU, try different prompt formats: "Answer: A", "The answer is A", "A)", just "A". How sensitive are the scores to format?

5. **Contamination Check**: Take 5 MMLU questions and ask the model to complete them without the answer choices. If the model can recite the question, it might have been in the training data. What does this tell you about benchmark validity?

## Key Takeaway

Benchmarks provide standardized measurements of specific model capabilities — knowledge (MMLU), reasoning (HellaSwag, ARC), math (GSM8K), and code (HumanEval). They are essential for tracking progress and comparing models, but they have serious limitations: contamination, saturation, and narrow coverage. The most reliable evaluation today combines benchmark scores with human preference ratings (Chatbot Arena), because ultimately we care about whether the model is helpful in practice, not just whether it can pass a test.
