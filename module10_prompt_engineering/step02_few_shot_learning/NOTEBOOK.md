# Step 02: Few-Shot Learning

## Prerequisites
- Prompt engineering basics and patterns (Step 01)
- Understanding of how LLMs generate text token-by-token
- Basic Python and familiarity with running HuggingFace models

## The Big Idea

Few-shot learning is the technique of teaching a language model new behavior by providing examples directly in the prompt. Instead of fine-tuning the model's weights (which is expensive and slow), you show it what you want through 1-5 demonstrations, and the model generalizes from those examples to handle new inputs.

This works because large language models are powerful pattern matchers. When you show them "Input: X -> Output: Y" a few times, they learn the mapping pattern and apply it to new inputs. It is remarkably effective -- a model that has never been trained on your specific classification scheme can achieve 80-90% accuracy just from 3-5 well-chosen examples in the prompt.

The key insight is that example selection matters enormously. Random examples might give 60% accuracy, while carefully chosen diverse examples covering edge cases can push you to 90%+. The order of examples also matters -- models are sensitive to recency bias (favoring the pattern of the last example) and primacy bias (anchoring on the first example). Understanding these dynamics lets you engineer few-shot prompts that are remarkably reliable.

## Key Concepts

### 1. Zero-Shot vs One-Shot vs Few-Shot

```
ZERO-SHOT (no examples):
  "Classify the sentiment: 'This movie was terrible'"
  Model must figure out the task from the instruction alone.

ONE-SHOT (1 example):
  "Classify the sentiment:
   'Great product!' -> Positive
   'This movie was terrible' -> "
  One example establishes the pattern.

FEW-SHOT (2-5+ examples):
  "Classify the sentiment:
   'Great product!' -> Positive
   'Waste of money' -> Negative
   'It was okay' -> Neutral
   'This movie was terrible' -> "
  Multiple examples define the pattern clearly.
```

| Approach | Accuracy (typical) | Best When |
|----------|-------------------|-----------|
| Zero-shot | 50-70% | Task is obvious, model is large |
| One-shot | 65-80% | Format is the main thing to teach |
| Few-shot (3) | 75-90% | Task needs precise behavior definition |
| Few-shot (5+) | 80-95% | Edge cases exist, high accuracy needed |

### 2. Example Selection Strategies

Not all examples are created equal:

**Diverse examples** -- cover different categories and edge cases:
```
Good: positive, negative, neutral, mixed, sarcastic
Bad:  positive, positive, positive, positive, negative
```

**Representative examples** -- match the distribution of real inputs:
```
If 60% of real inputs are positive, include more positive examples
```

**Boundary examples** -- include hard cases that define category edges:
```
"The food was fine" -> Neutral  (not positive!)
"Not bad at all"    -> Positive (not negative!)
```

### 3. Example Ordering Effects

Models are sensitive to the order of examples:

```
RECENCY BIAS:
  Last example is "Negative" -> model slightly favors "Negative"

PRIMACY BIAS:
  First example anchors expectations about format and length

BEST PRACTICE:
  - Randomize order across multiple runs
  - Or: alternate categories (Pos, Neg, Neutral, Pos, Neg, Neutral)
  - Put the most "normal" example first, edge cases in the middle
```

### 4. Few-Shot for Different Tasks

| Task | Example Format | Typical Examples Needed |
|------|---------------|----------------------|
| Classification | "input -> label" | 2-3 per class |
| Entity extraction | "text -> {entities}" | 3-5 covering entity types |
| Format conversion | "input format -> output format" | 2-3 showing structure |
| Translation | "source -> target" | 1-3 per style/domain |
| Summarization | "long text -> summary" | 1-2 (limited by context) |

### 5. Limitations of Few-Shot

```
CONTEXT WINDOW LIMIT:
  Each example consumes tokens. 5 examples at 100 tokens each = 500 tokens
  used before the model even sees the real input.

INCONSISTENCY:
  Same examples, different runs -> sometimes different answers.
  Mitigation: use temperature=0 or majority voting.

COMPLEXITY CEILING:
  Some tasks are too complex for few-shot. If examples need
  multi-step reasoning, few-shot may not capture the full logic.
  -> Use chain-of-thought instead (Step 03).

LABEL BIAS:
  If all your examples of long text are "Positive", the model may
  learn "long text = Positive" instead of the actual pattern.
```

### 6. Measuring Few-Shot Performance

Always measure, never assume:

```
1. Create a test set (20-50 examples with known correct answers)
2. Run zero-shot as baseline
3. Add 1 example, run again
4. Add 3 examples, run again
5. Add 5 examples, run again
6. Plot accuracy vs number of examples
7. Find the sweet spot (often 3-5 for classification)
```

### 7. Few-Shot vs Fine-Tuning

| Factor | Few-Shot | Fine-Tuning |
|--------|----------|-------------|
| Setup time | Minutes | Hours to days |
| Data needed | 3-10 examples | 100-10,000+ examples |
| Cost | Zero (just tokens) | Compute cost |
| Flexibility | Change examples instantly | Retrain for changes |
| Accuracy ceiling | ~90% | ~95-99% |
| Best for | Prototyping, diverse tasks | Production, single task |

## Code Walkthrough

**Files:** `few_shot_demo.py`

This script demonstrates few-shot learning across three distinct tasks:
1. **Sentiment Classification** -- classifying text as positive, negative, or neutral
2. **Entity Extraction** -- pulling structured entities (names, dates, amounts) from text
3. **Format Conversion** -- converting unstructured text into structured markdown tables

For each task, it runs the model with 0, 1, 3, and 5 examples and measures accuracy against a test set. This shows the concrete impact of adding examples on task performance.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module10_prompt_engineering/step02_few_shot_learning
python few_shot_demo.py
```

## Exercises

### Exercise 1: Example Quality
Take the sentiment classification task. Replace the "good" examples with 5 very similar positive examples (all enthusiastic, same structure). How does accuracy change on negative and neutral test cases?

### Exercise 2: Ordering Experiment
Run the classification task 5 times with the same examples in different random orders. Record accuracy each time. How much variation do you see?

### Exercise 3: Custom Task
Design a few-shot prompt for a task of your choosing (e.g., classifying support tickets by priority, extracting recipe ingredients, converting dates between formats). Start with zero-shot, then add examples until you are satisfied with accuracy.

### Exercise 4: Example Count Sweet Spot
For the entity extraction task, run with 1, 2, 3, 4, 5, 7, and 10 examples. Plot accuracy vs example count. Where are the diminishing returns?

### Exercise 5: Cross-Domain Transfer
Take the sentiment classification examples (which are about products) and test on movie reviews, restaurant reviews, and app store reviews. Does few-shot transfer across domains?

## Key Takeaway

Few-shot learning is the fastest way to adapt a language model to a new task without any training. By providing 3-5 well-chosen, diverse examples that cover edge cases, you can achieve surprisingly high accuracy on classification, extraction, and formatting tasks. The key is intentional example selection -- diversity, boundary cases, and balanced representation matter far more than example quantity.
