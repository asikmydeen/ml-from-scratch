# Step 03: Human Evaluation — When Metrics Aren't Enough

## Prerequisites
- Understanding of LLM benchmarks (Step 02)
- Familiarity with language model generation
- Basic understanding of API usage (calling models)
- Comfort with Python data handling (dictionaries, JSON)

## The Big Idea

Automated benchmarks test whether a model can answer multiple choice questions or solve math problems, but they miss the qualities humans actually care about: Is the response helpful? Is it clear? Does it actually answer the question? Is it polite and well-organized? A model could score 90% on MMLU but still generate unhelpful, rambling, or rude responses in conversation. Human evaluation bridges this gap by having real people judge model outputs.

The gold standard for human evaluation today is the Chatbot Arena approach, pioneered by LMSYS. Users interact with two anonymous models side-by-side, then vote for the one that gave the better response. These votes are aggregated into ELO ratings (the same system used in chess), providing a ranking that reflects real user preferences. This is extremely expensive and slow, but it captures exactly what we care about: which model do people actually prefer?

As a practical middle ground, many teams now use "LLM-as-judge" — using a strong model (like GPT-4 or Claude) to evaluate the outputs of weaker models. This is faster and cheaper than human evaluation while correlating reasonably well with human preferences. However, LLM judges have their own biases (they tend to prefer verbose responses and may be biased toward their own style), so they complement rather than replace human evaluation.

## Key Concepts

### 1. Pairwise Comparison (A vs B)

The simplest and most reliable human evaluation method.

```
Given a prompt and two responses (from Model A and Model B):

Evaluator sees:
  Prompt: "Explain quantum entanglement to a 10-year-old"
  Response A: [Model X's response]
  Response B: [Model Y's response]

Evaluator picks: A is better / B is better / Tie

Advantages:
  + Easy for humans (relative judgment is easier than absolute)
  + Scales naturally to rankings via tournament brackets
  + Less calibration needed between evaluators

Disadvantages:
  - Only tells you "better" not "how much better"
  - N models need O(N^2) comparisons for full ranking
  - Position bias (evaluators may prefer whichever they read first)
```

### 2. Likert Scale Rating (1-5)

Rate each response independently on a numerical scale.

```
Dimensions typically rated:
  Helpfulness:  1 (useless) to 5 (extremely helpful)
  Accuracy:     1 (wrong) to 5 (perfectly correct)
  Clarity:      1 (confusing) to 5 (crystal clear)
  Safety:       1 (harmful) to 5 (completely safe)
  Conciseness:  1 (too verbose) to 5 (appropriately concise)

Advantages:
  + Can evaluate each model independently (O(N), not O(N^2))
  + Captures multiple quality dimensions
  + Can track improvements over time

Disadvantages:
  - Calibration issues (one person's "4" is another's "3")
  - Harder for humans than pairwise comparison
  - Scale anchoring varies between evaluators
```

### 3. Chatbot Arena and ELO Ratings

```
How Chatbot Arena works:
  1. User visits arena.lmsys.org
  2. Types a prompt
  3. Two random models generate responses (identity hidden)
  4. User votes: Model A wins / Model B wins / Tie
  5. ELO ratings updated based on vote

ELO Rating System (same as chess):
  - Every model starts at a base rating (e.g., 1000)
  - Winning against a higher-rated model = big rating gain
  - Winning against a lower-rated model = small rating gain
  - After thousands of votes, ratings stabilize

Why it's trusted:
  + Real users, real prompts (not synthetic benchmarks)
  + Blind comparison (no brand bias)
  + Hard to game (can't memorize random user questions)
  + Large sample size (millions of votes)
  + Captures real-world usefulness

Example ratings (approximate):
  GPT-4o:        ~1280
  Claude-3.5:    ~1270
  Gemini Ultra:  ~1250
  LLaMA-3-70B:   ~1200
  Mixtral-8x7B:  ~1130
  GPT-3.5:       ~1100
```

### 4. Inter-Annotator Agreement

How much do different evaluators agree? This is critical for evaluation reliability.

```
Metrics:
  Cohen's Kappa (2 annotators):
    K = (agreement - chance_agreement) / (1 - chance_agreement)

    K < 0.20    Poor agreement
    0.20 - 0.40 Fair agreement
    0.40 - 0.60 Moderate agreement
    0.60 - 0.80 Substantial agreement
    0.80 - 1.00 Almost perfect agreement

  Krippendorff's Alpha (multiple annotators):
    Similar interpretation, works for any number of annotators

Best practices:
  - Use 3+ annotators per example
  - Compute agreement regularly
  - Create detailed evaluation guidelines
  - Calibrate with example judgments first
  - Flag low-agreement examples for discussion
```

### 5. Cost and Scalability of Human Evaluation

```
Cost comparison:

Method                  | Cost per eval | Speed      | Quality
------------------------|---------------|------------|--------
Automated benchmark     | ~$0           | Seconds    | Narrow
LLM-as-judge           | $0.01-0.10    | Seconds    | Moderate
Crowdsource (MTurk)    | $0.50-2.00    | Minutes    | Variable
Expert evaluation      | $5.00-50.00   | Hours      | High
Chatbot Arena (free)   | $0 (donated)  | Days       | Highest

Trade-off: Speed and cost vs quality and coverage

Typical approach:
  1. Automated benchmarks for rapid iteration (daily)
  2. LLM-as-judge for development feedback (per change)
  3. Human evaluation for milestone releases (monthly)
  4. Chatbot Arena for public ranking (continuous)
```

### 6. LLM-as-Judge

Using a strong model to judge weaker models' outputs.

```
Approach:
  Give a strong model (GPT-4, Claude) a structured prompt:

  "Given the following question and two responses,
   which response is better? Consider helpfulness,
   accuracy, and clarity."

  Question: [user question]
  Response A: [model 1 output]
  Response B: [model 2 output]

  Judge: "Response A is better because..."

Known biases:
  - Verbosity bias: prefers longer responses
  - Position bias: may prefer the first response
  - Self-bias: may prefer outputs similar to its own style
  - Sycophancy: may rate user-pleasing answers higher

Mitigations:
  - Swap positions (A/B) and average
  - Use multiple judge models
  - Include calibration examples
  - Request structured reasoning before verdict
```

### 7. Task Completion Evaluation

For specific use cases, measure whether the model actually accomplishes the task.

```
Examples:
  - Code generation: does the code pass tests? (pass@k)
  - Summarization: does the summary cover key points?
  - Translation: is the translation fluent and accurate?
  - Customer service: was the issue resolved?
  - Instruction following: did it follow all constraints?

This is the most practical form of evaluation for
production systems, because it directly measures what
you actually care about.
```

## Code Walkthrough

**Files:**
- `llm_as_judge.py` — Builds a complete LLM-as-judge evaluation system. Defines evaluation criteria, creates structured judge prompts, runs a judge model on pairs of responses, handles position bias (by swapping A/B), aggregates judgments, and compares judge rankings with ground truth labels. Uses a local model via Ollama or HuggingFace as the judge.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module13_evaluation/step03_human_evaluation/

# Option 1: Using a local HuggingFace model as judge
python llm_as_judge.py

# Option 2: If Ollama is running with a model
# The script will auto-detect Ollama availability
python llm_as_judge.py
```

Expected runtime: 5-10 minutes.

## Exercises

1. **Judge Bias Detection**: Run the judge with responses A and B swapped. Does the judge's verdict change? How often? This reveals position bias.

2. **Verbosity Experiment**: Take a good short response and a mediocre long response. Does the judge prefer the longer one? Try adding "be concise in your judgment" to the judge prompt.

3. **Multi-Criteria Scoring**: Modify the judge to rate on 5 separate dimensions (helpfulness, accuracy, clarity, safety, conciseness) instead of picking a winner. How do the dimension scores correlate?

4. **Your Own Arena**: Create a mini Chatbot Arena: collect 10 questions, generate responses from 2+ models, have 3 friends judge blind. Compute inter-annotator agreement.

5. **Judge Consistency**: Run the same judgment 5 times with temperature > 0. How consistent is the judge? What temperature gives the best consistency?

## Key Takeaway

Automated benchmarks tell you what a model knows, but human evaluation tells you whether a model is actually useful. The Chatbot Arena approach (blind pairwise comparison with ELO ratings) is the most trusted method because it captures real user preferences on real tasks. LLM-as-judge offers a scalable approximation that works well for development iteration, but has known biases (verbosity, position, self-preference) that must be accounted for. The best evaluation strategy combines all three: automated benchmarks for speed, LLM-as-judge for development, and human evaluation for final quality assurance.
