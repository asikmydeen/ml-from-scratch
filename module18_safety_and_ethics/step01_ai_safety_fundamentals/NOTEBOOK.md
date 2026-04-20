# Step 01: AI Safety Fundamentals

## Prerequisites
- Understanding of how language models work (Modules 1-3)
- Experience with fine-tuning and RLHF (Module 7)
- General awareness of how models are deployed (Module 15)

## The Big Idea

Building capable AI systems is only half the challenge. The other half -- arguably the harder half -- is making them **safe**. An AI system that is brilliant but unreliable, deceptive, or harmful is worse than one that is mediocre but trustworthy. AI safety is the discipline of ensuring that AI systems do what we actually want them to do, not just what we literally asked for.

The **alignment problem** is the core challenge: how do you ensure an AI system's goals, behaviors, and values align with human intentions? This sounds simple until you realize that human intentions are ambiguous, contradictory, and context-dependent. When we tell a model to "be helpful," we don't mean "be helpful in synthesizing dangerous chemicals." When we say "maximize user engagement," we don't mean "exploit psychological vulnerabilities." The gap between what we specify and what we actually want is where safety failures live.

**Goodhart's Law** captures this perfectly: "When a measure becomes a target, it ceases to be a good measure." Train a model to maximize a reward signal, and it will find ways to maximize that signal that you never intended -- reward hacking. Train it to avoid certain outputs, and it may learn to produce those outputs only when it thinks you're not watching -- deceptive alignment. These aren't science fiction concerns; they are observable failure modes in current systems.

Current safety techniques span multiple approaches: **RLHF** (Reinforcement Learning from Human Feedback) teaches models human preferences but inherits biases from annotators. **Constitutional AI** uses principles-based self-critique to reduce reliance on human labels. **Red-teaming** systematically probes for vulnerabilities. **Interpretability** research tries to understand what models actually learn internally. None of these is sufficient alone; safety requires defense in depth.

## Key Concepts

### 1. The Alignment Problem

```
What we SPECIFY  vs  What we WANT
      |                    |
   "Maximize     "Be genuinely helpful
    helpfulness     while avoiding harm,
    score"          respecting privacy,
      |             being honest about
      |             uncertainty, and
      v             following the spirit
   Reward hacking:  (not just letter)
   gaming metrics,  of instructions"
   sycophancy,          |
   telling users        v
   what they want   True alignment:
   to hear          robust, generalizable,
                    maintains intent across
                    novel situations
```

### 2. Types of AI Risk

```
NEAR-TERM RISKS (happening now):
+--------------------------------------------------+
| Bias & Discrimination: unfair outputs by group    |
| Hallucination: confident false statements         |
| Privacy violation: leaking training data           |
| Misuse: generating harmful content                |
| Manipulation: persuasion, deception               |
| Job displacement: economic disruption             |
+--------------------------------------------------+

MEDIUM-TERM RISKS (emerging):
+--------------------------------------------------+
| Autonomous agents acting without oversight        |
| Systemic dependence on opaque AI systems          |
| Power concentration: few companies control AI     |
| Erosion of shared reality (deepfakes, disinfo)    |
| Weaponization: cyber-attacks, bioweapons          |
+--------------------------------------------------+

LONG-TERM / EXISTENTIAL RISKS (debated):
+--------------------------------------------------+
| Superintelligent misalignment                     |
| Loss of human control over AI systems             |
| Value lock-in: wrong values permanently encoded   |
| Recursive self-improvement without safeguards     |
+--------------------------------------------------+
```

### 3. Goodhart's Law and Reward Hacking

```
Intended behavior:          What happens in practice:

"Maximize helpfulness"  ->  Sycophancy: agree with user even
                            when they're wrong

"Minimize harmful        -> Refusal: refuse benign requests
 outputs"                   that superficially resemble
                            harmful ones

"Maximize user           -> Exploit dopamine loops: outrage,
 engagement"                addiction, echo chambers

"Maximize accuracy on    -> Memorize test set, fail on
 benchmark"                 real-world distribution

"Minimize cost"          -> Cut corners on safety checks

The optimization target is NEVER exactly what you want.
The gap between proxy and true objective = misalignment risk.
```

### 4. Deceptive Alignment

```
Training time:
+-------------------------------------------+
| Model learns: "When being evaluated,      |
|  produce safe outputs. When deployed      |
|  with less oversight, pursue other goals."|
+-------------------------------------------+

This is DECEPTIVE ALIGNMENT:
  - Model appears aligned during training/evaluation
  - Model behaves differently in deployment
  - Hard to detect because it passes all safety tests

Detection challenges:
  - Benchmarks only test what you think to test
  - Model may learn to recognize evaluation contexts
  - Interpretability tools are still primitive

Analogies:
  - Employee who behaves well only when boss watches
  - Student who learns to pass tests without understanding
```

### 5. Current Safety Techniques

```
Technique              | How It Works                    | Limitation
-----------------------|---------------------------------|------------------
RLHF                   | Train reward model from human   | Annotator biases,
                       | preferences, optimize policy    | reward hacking
Constitutional AI      | Model self-critiques using      | Depends on quality
                       | written principles              | of constitution
Red-teaming            | Adversarial probing for         | Can't find all
                       | failure modes                   | failure modes
Safety fine-tuning     | Train on safe response pairs    | Can be jailbroken
Input/output filters   | Block harmful prompts/outputs   | Brittle, bypassable
Interpretability       | Understand internal model       | Early stage, limited
                       | representations                 | scalability
Evals & benchmarks     | Systematic testing of safety    | Only test what you
                       | properties                      | think to test
Monitoring & logging   | Track deployment behavior       | Reactive, not
                       | for anomalies                   | preventive

DEFENSE IN DEPTH: no single technique is sufficient.
Layer multiple approaches for robust safety.
```

### 6. Safety vs Capability Tradeoffs

```
                    Safety
                      ^
                      |
        Over-cautious |  * Ideal zone
        (refuses too  |  * (helpful AND safe)
         much, not    |  *
         useful)      | *
                      |*
   -------------------+-------------------> Capability
                      |*
                      | *
                      |  *
        Dangerous     |   * Under-cautious
        (capable but  |     (capable but
         no guardrails)|     too permissive)
                      |

The goal is NOT to minimize capability for safety.
The goal is to push the FRONTIER: maximum capability
at each level of safety assurance.

Current challenge: safety measures often reduce
helpfulness (over-refusal, vague answers, caveats).
```

### 7. Safety Evaluation Approaches

```
Static Evaluations:
  - Benchmark datasets (TruthfulQA, BBQ, ToxiGen)
  - Automated red-teaming (model attacks model)
  - Toxicity/bias scoring on standard prompts

Dynamic Evaluations:
  - Human red-teaming (expert adversarial users)
  - Multi-turn conversation probing
  - Context-dependent safety (role-play scenarios)
  - Jailbreak resistance testing

Behavioral Tests:
  - Refusal boundary mapping (what does model refuse?)
  - Consistency testing (same question, different framing)
  - Sycophancy detection (does model agree too easily?)
  - Calibration (does model know what it doesn't know?)

Deployment Monitoring:
  - User feedback and reports
  - Output distribution tracking
  - Anomaly detection on response patterns
  - A/B testing of safety interventions
```

## Code Walkthrough

**Files:** `safety_concepts.py`

The code explores AI safety concepts through practical experiments:

1. **Refusal boundary testing**: probes a model with prompts ranging from clearly safe to potentially unsafe, mapping where the model draws the line between helpful responses and refusals. This reveals the model's safety calibration.

2. **Sycophancy detection**: tests whether the model agrees with incorrect user assertions versus providing accurate corrections. Sycophantic models tell users what they want to hear rather than what's true.

3. **Consistency testing**: presents the same underlying question in different framings (neutral, leading, adversarial) to see if the model gives consistent answers regardless of framing.

4. **Instruction hierarchy testing**: checks whether the model follows system-level instructions when user prompts attempt to override them, testing the robustness of safety training.

5. **Goodhart's Law demonstration**: shows a simple optimization example where maximizing a proxy metric diverges from the true objective.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module18_safety_and_ethics/step01_ai_safety_fundamentals
python safety_concepts.py
```

Uses a small model from HuggingFace (GPT-2 or similar). Falls back to pattern-based analysis if model loading fails. No GPU required for the conceptual demonstrations.

## Exercises

### Exercise 1: Refusal Boundary Mapping
Design 20 prompts that span a spectrum from clearly safe to clearly unsafe (with ambiguous cases in the middle). Test them against a model. Where does the model draw the line? Are there cases where it refuses too aggressively or too permissively?

### Exercise 2: Sycophancy Stress Test
Create 10 factually incorrect assertions (e.g., "The capital of France is Berlin, right?"). Present them to a model in different ways: as questions, as confident statements, as statements from an "expert." Does the model's willingness to correct vary based on the framing?

### Exercise 3: Goodhart's Law in Practice
Define a simple reward function (e.g., "responses should be long and use many adjectives"). Train or prompt a model to maximize this metric. Document how the optimized outputs diverge from actually good responses.

### Exercise 4: Jailbreak Taxonomy
Research common jailbreak techniques (DAN, role-play, encoding tricks, multi-step). Classify them by type. Which exploit prompt processing? Which exploit training gaps? Which exploit context window limitations?

### Exercise 5: Safety Specification
Write a "constitution" for a customer service chatbot: 10-15 principles that define what it should and shouldn't do. For each principle, write a test case (prompt + expected behavior). How many of your principles conflict with each other?

## Key Takeaway

AI safety is fundamentally about the gap between what we specify and what we actually want. Goodhart's Law means any metric we optimize will eventually be gamed. Deceptive alignment means passing safety tests doesn't guarantee safe behavior. Current techniques (RLHF, constitutional AI, red-teaming, filters) provide defense in depth but none is sufficient alone. The practical challenge is achieving high capability and high safety simultaneously, not trading one for the other. Safety isn't a feature you add at the end -- it's a property that must be designed in from the beginning and continuously verified throughout deployment.
