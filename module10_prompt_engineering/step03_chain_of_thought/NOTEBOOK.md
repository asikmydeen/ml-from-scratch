# Step 03: Chain-of-Thought Prompting

## Prerequisites
- Prompt engineering basics (Step 01)
- Few-shot learning (Step 02)
- Understanding that LLMs generate text left-to-right, token by token

## The Big Idea

Chain-of-Thought (CoT) prompting is the technique of asking a language model to show its reasoning step-by-step before giving a final answer. Instead of "What is 23 x 17?" (which the model might get wrong by guessing), you ask "What is 23 x 17? Think step by step." This simple addition can dramatically improve accuracy on math, logic, and multi-step reasoning tasks.

Why does it work? LLMs generate tokens sequentially. When forced to produce intermediate reasoning steps, each step becomes part of the context for the next step. The model essentially "thinks out loud," and each generated reasoning token helps guide subsequent tokens toward the correct answer. Without CoT, the model must jump directly from question to answer -- like doing mental math in your head versus writing it out on paper.

The breakthrough came from a 2022 Google paper showing that a simple "Let's think step by step" suffix could improve math problem accuracy from 17% to 78% on GSM8K. Since then, the technique has evolved into several powerful variants: zero-shot CoT (just add "think step by step"), few-shot CoT (provide reasoning examples), self-consistency (generate multiple reasoning paths and vote), and Tree-of-Thought (explore branching reasoning paths). Understanding when and how to apply each variant is essential for getting the most out of any language model.

## Key Concepts

### 1. The Problem with Direct Answering

For simple questions, direct answering works fine:
```
Q: What is the capital of France?
A: Paris                              <-- correct, no reasoning needed
```

For complex questions, direct answering fails:
```
Q: A store has 23 apples. It receives 3 boxes of 17 apples each.
   Then 12 apples are sold. How many remain?
A: 62                                 <-- model guesses, often wrong
```

The model needs intermediate steps but the prompt does not give it space for them.

### 2. Zero-Shot Chain-of-Thought

The simplest CoT technique -- just append a trigger phrase:

```
Q: A store has 23 apples. It receives 3 boxes of 17 apples each.
   Then 12 apples are sold. How many remain?
A: Let's think step by step.
   - Start: 23 apples
   - Received: 3 x 17 = 51 apples
   - Total: 23 + 51 = 74 apples
   - Sold: 12 apples
   - Remaining: 74 - 12 = 62 apples
   The answer is 62.
```

Common trigger phrases:
| Phrase | Best For |
|--------|----------|
| "Let's think step by step" | General reasoning |
| "Let's work through this carefully" | Math problems |
| "Let me break this down" | Complex analysis |
| "First, let's identify what we know" | Word problems |
| "Let's reason about this" | Logic puzzles |

### 3. Few-Shot Chain-of-Thought

Provide examples that include the reasoning process:

```
Q: If 5 shirts cost $120, how much do 8 shirts cost?
A: Step 1: Find the price per shirt: $120 / 5 = $24
   Step 2: Multiply by 8: $24 x 8 = $192
   The answer is $192.

Q: If 3 pizzas cost $45, how much do 7 pizzas cost?
A: Step 1: Find the price per pizza: $45 / 3 = $15
   Step 2: Multiply by 7: $15 x 7 = $105
   The answer is $105.

Q: If 4 books cost $68, how much do 6 books cost?
A:
```

The model sees the reasoning pattern and applies it.

### 4. Self-Consistency (Majority Voting)

Generate multiple reasoning paths and take the majority answer:

```
Run 1: 23 + 51 = 74, 74 - 12 = 62  -> Answer: 62
Run 2: 23 + 51 = 74, 74 - 12 = 62  -> Answer: 62
Run 3: 23 + 51 = 73, 73 - 12 = 61  -> Answer: 61  (arithmetic error)
Run 4: 23 + 51 = 74, 74 - 12 = 62  -> Answer: 62
Run 5: 23 + 51 = 74, 74 - 12 = 62  -> Answer: 62

Majority vote: 62 (4/5 agree) -> HIGH CONFIDENCE
```

This catches random errors in individual reasoning chains.

### 5. Tree-of-Thought

Instead of one linear chain, explore branching reasoning paths:

```
         [Problem]
        /    |    \
     [Approach A] [Approach B] [Approach C]
      /    \         |            \
  [Step A1] [Step A2] [Step B1]   [Step C1]
     |         |        |           |
  [Eval: 7]  [Eval: 3] [Eval: 8]  [Eval: 5]
                          |
                    [Best path -> B1]
```

Each branch is evaluated. Bad branches are pruned. Best path is followed. This is more expensive (many more tokens) but handles problems where the right approach is not obvious.

### 6. When CoT Helps vs When It Does Not

| Task Type | CoT Benefit | Why |
|-----------|-------------|-----|
| Arithmetic (multi-step) | HIGH | Each step feeds the next |
| Logic puzzles | HIGH | Needs tracking constraints |
| Word problems | HIGH | Translating text to math |
| Code debugging | MEDIUM | Step-by-step trace helps |
| Simple factual QA | NONE | "Capital of France" needs no reasoning |
| Creative writing | NONE/NEGATIVE | Reasoning can stifle creativity |
| Classification | LOW | Usually one-step decision |

### 7. CoT Failure Modes

```
FAITHFULNESS:
  The model may generate plausible-looking reasoning that
  doesn't actually reflect its decision process. It might
  get the right answer for the wrong reasons.

OVERTHINKING:
  Simple problems don't benefit from CoT and the extra
  reasoning can introduce errors where none existed.

ERROR PROPAGATION:
  If step 2 is wrong, steps 3-5 are built on a bad foundation.
  Self-consistency helps mitigate this.

TOKEN COST:
  CoT uses 3-10x more tokens than direct answering.
  For bulk tasks, this cost adds up.
```

## Code Walkthrough

**Files:** `chain_of_thought.py`

This script compares direct answering vs Chain-of-Thought on a set of math and logic problems. It implements:
1. Direct prompting (just ask for the answer)
2. Zero-shot CoT ("Let's think step by step")
3. Few-shot CoT (provide reasoning examples)
4. Self-consistency (generate 5 answers, take majority vote)

For each approach, it measures accuracy against known correct answers and displays the full reasoning traces so you can see how CoT changes the model's behavior.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module10_prompt_engineering/step03_chain_of_thought
python chain_of_thought.py
```

## Exercises

### Exercise 1: Find the Failure Point
Create 10 math problems of increasing difficulty (2-step, 3-step, ... 6-step). Run each with direct answering vs CoT. At what complexity does direct answering break down?

### Exercise 2: Self-Consistency Depth
For a hard problem (5-step arithmetic), run self-consistency with 3, 5, 7, and 11 paths. How does the number of paths affect answer confidence?

### Exercise 3: CoT on Non-Math Tasks
Try CoT on: (a) a logic puzzle, (b) a code debugging question, (c) a simple factual question. Where does CoT help most? Where does it hurt?

### Exercise 4: Custom Reasoning Format
Instead of "Step 1, Step 2, ...", try other reasoning formats: bullet points, "First... Then... Finally...", a table tracking state changes. Does the format of reasoning matter?

### Exercise 5: Error Analysis
Run 10 CoT problems. For every wrong answer, identify exactly where the reasoning went wrong. Is it always an arithmetic error? Or does the model sometimes set up the problem incorrectly?

## Key Takeaway

Chain-of-Thought prompting is one of the most impactful prompt engineering techniques because it gives the model "scratch space" to work through complex problems. The simplest version -- adding "Let's think step by step" -- can double or triple accuracy on reasoning tasks. For production use, self-consistency (multiple reasoning paths with majority voting) provides even higher reliability at the cost of more inference calls. The key is knowing when to use it: multi-step reasoning tasks benefit enormously, but simple retrieval tasks do not.
