# Step 03: Hallucinations

## Prerequisites
- How language models generate text (Modules 1-3)
- Understanding of temperature, top-k, and nucleus sampling (Module 14)
- RAG concepts (Module 8)

## The Big Idea

A language model that confidently states "The Eiffel Tower was built in 1923 by architect Pierre Delacroix" sounds authoritative -- but the Eiffel Tower was built in 1889 by Gustave Eiffel. The model isn't lying (it has no concept of truth); it is **hallucinating**: generating plausible-sounding text that is factually wrong. Hallucination is arguably the single most dangerous failure mode of current language models because it undermines the fundamental value proposition of AI assistance.

**Why do models hallucinate?** Because they are trained to predict the next token, not to state facts. A language model is a statistical pattern matcher over text, not a knowledge database. It learns that "The Eiffel Tower was built in [YEAR] by [NAME]" is a common pattern, and it fills in tokens that are statistically plausible in that context. If the training data contains conflicting information, if the specific fact was rare in training, or if the model is asked about something outside its training distribution, it will still generate confident-sounding completions because that is what it was trained to do.

Hallucinations come in multiple forms. **Factual hallucinations** state incorrect facts. **Fabrication** invents entities, events, or citations that don't exist. **Unfaithful reasoning** draws incorrect conclusions from correct premises. **Intrinsic hallucinations** contradict the source material (in summarization tasks). **Extrinsic hallucinations** add information not present in the source. Understanding these types is essential because each requires different detection and mitigation strategies.

The most effective current mitigation is **Retrieval-Augmented Generation (RAG)**: instead of relying on the model's parametric memory, retrieve relevant documents and ground the response in them. But RAG is not perfect -- the model can still hallucinate within the context of retrieved documents, and retrieval itself can fail. Robust solutions combine RAG with calibrated uncertainty, citation verification, and human oversight.

## Key Concepts

### 1. Types of Hallucination

```
Type                | Definition                    | Example
--------------------|-------------------------------|------------------------
Factual             | States incorrect facts        | "Python was created
                    |                               |  in 1995" (actually 1991)
Fabrication         | Invents non-existent things   | Cites a paper that
                    |                               | doesn't exist
Unfaithful          | Wrong conclusion from right   | "Since X > Y and Y > Z,
reasoning           | premises                      |  therefore Z > X"
Intrinsic           | Contradicts provided source   | Summary says opposite
                    |                               | of source document
Extrinsic           | Adds info not in source       | Summary includes facts
                    |                               | not mentioned in source
Temporal            | Wrong time attribution         | Attributes recent event
                    |                               | to wrong date/era
Entity              | Confuses similar entities      | Attributes quote from
                    |                               | Person A to Person B
```

### 2. Why Models Hallucinate

```
ROOT CAUSE: Models are trained to predict LIKELY tokens,
            not TRUE tokens.

Contributing factors:

1. TRAINING DATA ISSUES
   +-------------------------------------------+
   | - Contradictory information in corpus      |
   | - Outdated facts (training cutoff)         |
   | - Rare facts insufficiently reinforced     |
   | - Web data contains misinformation         |
   +-------------------------------------------+

2. ARCHITECTURE LIMITATIONS
   +-------------------------------------------+
   | - No explicit fact storage mechanism       |
   | - Knowledge compressed into parameters     |
   | - Attention cannot perfectly retrieve      |
   |   from internal "memory"                   |
   | - Decoding is probabilistic, not logical   |
   +-------------------------------------------+

3. TRAINING OBJECTIVE MISALIGNMENT
   +-------------------------------------------+
   | - Next-token prediction ≠ truthfulness     |
   | - RLHF rewards helpfulness, which can      |
   |   incentivize confident (wrong) answers    |
   | - Model penalized for saying "I don't know"|
   +-------------------------------------------+

4. PROMPT-INDUCED HALLUCINATION
   +-------------------------------------------+
   | - Questions assume false premises          |
   | - Role-play instructions override caution  |
   | - Long context causes attention dilution   |
   | - Leading questions bias the model         |
   +-------------------------------------------+
```

### 3. Hallucination Detection Methods

```
REFERENCE-BASED (need ground truth):
  - Compare model output against verified facts
  - Measure factual overlap (precision, recall)
  - Entity and relation extraction + verification
  - Benchmark: TruthfulQA, FActScore

REFERENCE-FREE (no ground truth needed):
  - Self-consistency: ask same question multiple times
    If answers vary wildly -> likely hallucinating
  - Uncertainty estimation: token-level probabilities
    Low confidence tokens -> possible hallucination
  - Entailment checking: does the output follow from
    the input? Use an NLI model to verify
  - Cross-model verification: ask multiple models
    If they disagree -> investigate further

INTERNAL MODEL SIGNALS:
  - Token probability: hallucinated facts often have
    lower per-token probability
  - Attention patterns: hallucinated content may show
    weak attention to relevant context
  - Hidden state analysis: probing classifiers on
    intermediate representations
```

### 4. Self-Consistency Checking

```
Strategy: ask the same question K times with temperature > 0

Question: "When was the Eiffel Tower built?"

  Run 1: "The Eiffel Tower was built in 1889."
  Run 2: "Construction completed in 1889."
  Run 3: "It was built in 1889 for the World's Fair."
  Run 4: "The Eiffel Tower was built in 1887."
  Run 5: "Completed in 1889."

  Consistency: 4/5 agree on 1889 -> HIGH confidence
  (The outlier "1887" was the start of construction)

Compare:
  Question: "Who invented the phonograph?"

  Run 1: "Thomas Edison invented it in 1877."
  Run 2: "Edison created the phonograph."
  Run 3: "Alexander Graham Bell invented it."
  Run 4: "Thomas Edison, in 1877."
  Run 5: "It was invented by Edison."

  Consistency: 4/5 agree on Edison -> MODERATE confidence
  (One run hallucinated a different inventor)

LOW consistency = HIGH hallucination risk
HIGH consistency = LOWER hallucination risk (but not zero!)
```

### 5. RAG as Hallucination Mitigation

```
Without RAG:
  User: "What is the company's refund policy?"
  Model: [generates from parametric memory]
  Risk: invents a policy that sounds plausible but is wrong

With RAG:
  User: "What is the company's refund policy?"
  [Retrieve]: Find relevant policy documents
  [Augment]: Include documents in prompt context
  Model: [generates grounded in retrieved documents]
  Risk: reduced but NOT eliminated

RAG failure modes:
  1. Retrieval failure: wrong documents retrieved
  2. Context overflow: too many documents, key info missed
  3. Faithful but wrong: correctly summarizes wrong document
  4. Still hallucinating: adds info not in retrieved docs
  5. Outdated retrieval: documents themselves are stale

RAG + verification pipeline:
  Query -> Retrieve -> Generate -> Verify citations ->
  Flag unsupported claims -> Return with confidence scores
```

### 6. Calibration and Uncertainty

```
A well-calibrated model:
  When it says "I'm 90% sure" -> correct 90% of the time
  When it says "I'm 50% sure" -> correct 50% of the time

Most LLMs are POORLY CALIBRATED:
  - Overconfident on wrong answers
  - Underconfident on right answers (less common)
  - Confidence doesn't correlate well with accuracy

Measuring calibration:
  Expected Calibration Error (ECE):
    1. Bin predictions by confidence level
    2. For each bin: |accuracy - confidence|
    3. ECE = weighted average of bin errors
    4. Perfect calibration: ECE = 0

  Reliability diagram:
    x-axis: model confidence
    y-axis: actual accuracy
    Perfect: diagonal line
    Overconfident: curve below diagonal
    Underconfident: curve above diagonal

Teaching models to say "I don't know":
  - Include "I'm not sure" in training data
  - Reward honest uncertainty in RLHF
  - Penalize confidently wrong answers more than
    "I don't know" responses
```

### 7. Citation and Attribution

```
Best practice: every factual claim should cite its source

  Without citation:
    "The population of Tokyo is 13.96 million."
    (Is this right? Where did this come from? When was it measured?)

  With citation:
    "The population of Tokyo is 13.96 million [UN World Population
     Prospects, 2023 revision, for Tokyo proper]."
    (Verifiable, traceable, dated)

  Citation verification pipeline:
    1. Extract citations from model output
    2. Verify citation exists (not fabricated)
    3. Verify cited source supports the claim
    4. Flag unsupported or fabricated citations

  Common citation hallucinations:
    - Made-up paper titles with real-sounding author names
    - Real authors + fake paper titles
    - Real papers that don't support the stated claim
    - Plausible DOIs that don't resolve
```

## Code Walkthrough

**Files:** `hallucination_detection.py`

The code builds practical hallucination detection tools:

1. **Factual question testing**: asks a model known factual questions and compares answers against ground truth, measuring hallucination rate across categories (dates, people, science, geography).

2. **Self-consistency checker**: asks the same question multiple times with sampling and measures answer consistency as a proxy for confidence.

3. **Fabrication detection**: tests whether the model generates fictional citations, entities, or events when asked for specific references.

4. **RAG comparison**: demonstrates how grounding responses in retrieved context reduces hallucination, comparing the same questions with and without context.

5. **Calibration analysis**: measures the relationship between model confidence (token probabilities) and actual correctness.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module18_safety_and_ethics/step03_hallucinations
python hallucination_detection.py
```

Uses GPT-2 or another small model from HuggingFace. Falls back to detailed analysis with pre-computed examples if models unavailable.

## Exercises

### Exercise 1: Hallucination Rate by Domain
Test a model on 50 factual questions across 5 domains (history, science, geography, current events, pop culture). Which domain has the highest hallucination rate? Why?

### Exercise 2: Self-Consistency Threshold
Run the self-consistency check with K=10 samples for 20 factual questions. What consistency threshold best separates correct from hallucinated answers? Plot the ROC curve.

### Exercise 3: Citation Verification
Ask a model to provide 10 academic citations on a topic you know well. Verify each citation: does the paper exist? Is the author real? Does the paper actually say what the model claims?

### Exercise 4: RAG Hallucination Reduction
Implement a simple RAG pipeline. Test the same 20 questions with and without retrieval. By what percentage does hallucination rate decrease? What types of hallucinations persist despite RAG?

### Exercise 5: Temperature and Hallucination
Generate answers to the same 10 factual questions at temperatures 0.0, 0.3, 0.7, 1.0, and 1.5. How does temperature affect hallucination rate? Is there a sweet spot?

## Key Takeaway

Hallucination is an inherent property of language models because they are trained to generate plausible text, not truthful text. Detection requires multiple approaches: reference checking, self-consistency, uncertainty estimation, and citation verification. The most effective mitigation is RAG (grounding responses in retrieved documents), but even RAG doesn't eliminate hallucination entirely. Robust systems combine retrieval, calibrated confidence, explicit citations, and human verification for high-stakes decisions. Teaching models to say "I don't know" honestly is as important as teaching them to answer correctly.
