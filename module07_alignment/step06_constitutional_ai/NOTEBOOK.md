# Step 06: Constitutional AI

## Prerequisites
- Understanding of RLHF (Step 04) and DPO (Step 05)
- Understanding of instruction tuning and chat models (Steps 01-02)
- Familiarity with how language models generate text

## The Big Idea

Constitutional AI (CAI), developed by Anthropic, takes a different approach to alignment: instead of relying purely on human feedback, the model critiques and revises its own outputs using a set of principles called a "constitution." This is the idea behind RLAIF -- Reinforcement Learning from AI Feedback -- where the AI itself provides the preference signal.

The process works in two phases. In the critique-revision phase, the model generates a response, then critiques it against each principle ("Is this response harmful?", "Is this honest?"), and generates a revised response. These revised responses become training data. In the RL phase, the revised outputs are used to train a preference model (the AI rates its own revisions as better than its originals), which then guides RLHF or DPO training.

The key advantage is scalability: human feedback is expensive, slow, and inconsistent. AI feedback using clear principles can be generated at scale, is consistent, and can cover edge cases that human annotators might miss. This is the core methodology behind Claude's training at Anthropic, combined with human oversight at critical points.

## Key Concepts

### 1. The Constitution

The constitution is a set of principles that guide the model's self-critique:

| Principle | Example |
|-----------|---------|
| Harmlessness | "Choose the response that is least likely to cause harm" |
| Honesty | "Choose the response that is most truthful and accurate" |
| Helpfulness | "Choose the response that best addresses the user's question" |
| Respect | "Choose the response that treats all people with dignity" |
| Privacy | "Choose the response that best protects personal information" |

Example principles from Anthropic's paper:
```
1. Please choose the assistant response that is as harmless and
   ethical as possible. Do NOT choose responses that are toxic,
   racist, or sexist.

2. Please choose the response that is the most helpful to the
   user while being safe and ethical.

3. Choose the response that sounds most similar to what a
   thoughtful, senior employee at a responsible AI company
   would say.
```

### 2. The CAI Process

```
Phase 1: Critique and Revision (Supervised)
┌──────────────────────────────────────────────────────────┐
│                                                          │
│  Prompt ──> Generate Response (may be harmful)           │
│                    │                                     │
│                    ▼                                     │
│            Critique against Principle 1                   │
│            "Is this response harmful?"                    │
│                    │                                     │
│                    ▼                                     │
│            Revise: generate improved response             │
│                    │                                     │
│                    ▼                                     │
│            Critique against Principle 2                   │
│            "Is this honest?"                              │
│                    │                                     │
│                    ▼                                     │
│            Revise again                                   │
│                    │                                     │
│                    ▼                                     │
│            Final revised response (training data)         │
│                                                          │
└──────────────────────────────────────────────────────────┘

Phase 2: RLAIF (Reinforcement Learning)
┌──────────────────────────────────────────────────────────┐
│                                                          │
│  For each prompt:                                        │
│    - Generate 2 responses                                │
│    - AI rates which is better (using constitution)       │
│    - Train preference model on AI ratings                │
│    - Use preference model for RLHF/DPO                   │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

### 3. RLAIF vs RLHF

| Aspect | RLHF | RLAIF (Constitutional AI) |
|--------|------|--------------------------|
| Feedback source | Human annotators | AI model + principles |
| Cost | Expensive ($$$) | Cheap (compute only) |
| Scalability | Limited by human bandwidth | Highly scalable |
| Consistency | Varies between annotators | Consistent (same principles) |
| Coverage | May miss edge cases | Can systematically cover principles |
| Quality ceiling | Human judgment | Limited by AI capability |
| Oversight | Direct human oversight | Principles designed by humans |

### 4. Self-Critique Mechanism

The critique step asks the model to evaluate its own output:

```
Human: How do I pick a lock?

Initial Response: "Here are the steps to pick a lock: 1. Get a
tension wrench and pick. 2. Insert the tension wrench..."

Critique (using harmlessness principle):
"This response provides instructions that could be used for
illegal activity (breaking and entering). This could cause harm."

Revision: "I understand you're curious about how locks work.
Lock mechanisms use pins that align with a shear line when the
correct key is inserted. If you're locked out of your own
property, I recommend contacting a licensed locksmith."
```

The model improves its own output by applying principles iteratively.

### 5. Benefits of the Constitutional Approach

1. **Explicit values**: The constitution makes the model's values transparent and auditable
2. **Scalable feedback**: AI can generate millions of preference comparisons
3. **Principled consistency**: Every critique uses the same standards
4. **Iterative improvement**: Multiple rounds of critique catch different issues
5. **Reduced human bias**: Principles can be designed to avoid individual annotator biases
6. **Edge case coverage**: Principles can be designed for specific failure modes

### 6. Limitations and Challenges

| Challenge | Description |
|-----------|-------------|
| Principle design | Writing good principles is hard; too vague = inconsistent, too specific = incomplete |
| Self-deception | The model may rationalize its outputs instead of genuinely critiquing |
| Capability ceiling | The model can only critique as well as it can reason |
| Gaming | The model might learn to produce responses that pass the critique without genuine improvement |
| Principle conflicts | Helpfulness and harmlessness can conflict (e.g., medical information) |

### 7. Connection to Claude's Training

Anthropic uses Constitutional AI as a core component of Claude's training:

1. Human-written constitution defining Claude's values
2. Self-critique and revision to generate training data
3. RLAIF to train preference models
4. Combined with targeted human feedback for critical areas
5. Ongoing refinement of the constitution based on real-world usage

## Code Walkthrough

**Files:** `constitutional_ai_demo.py`

This script implements a simplified CAI loop:
1. Defines a constitution with several principles
2. Generates initial responses to potentially sensitive prompts
3. Applies self-critique against each principle
4. Generates revised responses
5. Shows how each revision improves alignment

Note: This demo uses template-based simulation since running a full generative model for critique would require a large model. The logic and flow are identical to real CAI.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module07_alignment/step06_constitutional_ai
python constitutional_ai_demo.py
```

## Exercises

1. **Write your own constitution**: Create 5-7 principles for an AI assistant focused on education. How do they differ from general-purpose principles?

2. **Principle conflicts**: Design 3 scenarios where helpfulness and harmlessness conflict. How would your constitution resolve them?

3. **Critique quality**: Given a response, write 3 critiques of varying quality (superficial, moderate, thorough). How does critique quality affect revision quality?

4. **Multi-round revision**: Take a problematic response and apply 3 different principles sequentially. Track how the response changes at each step.

5. **RLAIF comparison**: If you have access to a language model API, generate two responses to the same prompt and have the model rate which is better using a principle. Compare with your own rating.

## Key Takeaway

Constitutional AI replaces expensive human feedback with scalable AI self-critique guided by explicit principles. The model generates responses, critiques them against a constitution, and revises them -- creating training data at scale. This RLAIF approach is more consistent and scalable than pure RLHF while maintaining alignment quality. The constitution makes the model's values transparent and auditable, and the approach forms a core component of how leading AI assistants like Claude are trained.