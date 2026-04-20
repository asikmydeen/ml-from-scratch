# Step 03: Reward Models

## Prerequisites
- Understanding of instruction tuning (Step 01)
- Basic knowledge of fine-tuning and loss functions (Module 05)
- Understanding of binary classification and sigmoid functions

## The Big Idea

After instruction tuning, a model can follow instructions -- but how do we teach it which responses are *better*? Enter the reward model. A reward model is a neural network that takes a prompt and response as input and outputs a single scalar score indicating how "good" the response is. Higher scores mean better alignment with human preferences.

The training data comes from human annotators who compare two responses and pick the better one. For example: given the question "Explain quantum physics," a human might prefer a clear, accurate explanation over a vague or incorrect one. These preference pairs (response A is better than response B) become the training signal for the reward model.

Once trained, the reward model acts as an automated judge -- it can score any response without needing a human in the loop. This is the critical component that enables RLHF (Step 04), where we use the reward model's scores to optimize the language model itself. Think of the reward model as a learned approximation of "what humans want."

## Key Concepts

### 1. What a Reward Model Does

```
Input:  "What is 2+2?" + "The answer is 4."
                │
                ▼
        ┌──────────────┐
        │ Reward Model │
        │ (LM + Linear │
        │   Head)      │
        └──────┬───────┘
               │
               ▼
        Score: 0.85 (good response)

Input:  "What is 2+2?" + "Purple elephants dance."
                │
                ▼
        ┌──────────────┐
        │ Reward Model │
        └──────┬───────┘
               │
               ▼
        Score: -1.2 (bad response)
```

The reward model outputs a single number. The absolute value doesn't matter -- what matters is the relative ordering: good responses score higher than bad ones.

### 2. Preference Data (Training Data)

Reward models are trained on human preference data:

| Prompt | Chosen (preferred) | Rejected (worse) |
|--------|-------------------|-------------------|
| "Explain gravity" | "Gravity is a force that attracts objects with mass..." | "Gravity is when stuff falls down" |
| "Write a poem" | "Roses bloom in morning light..." | "roses are red violets are blue" |
| "Is the earth flat?" | "No, the Earth is approximately spherical..." | "Yes, many people believe it is flat..." |

Annotators see two responses and pick which is better. They don't assign scores -- just comparative preferences. The reward model learns to convert these comparisons into scores.

### 3. The Bradley-Terry Model

The Bradley-Terry model converts pairwise preferences into probability scores:

```
P(chosen > rejected) = sigmoid(r(chosen) - r(rejected))
                      = 1 / (1 + exp(-(r(chosen) - r(rejected))))
```

Where `r(x)` is the reward model's score for response `x`.

If `r(chosen)` is much higher than `r(rejected)`, the probability approaches 1 (confident the chosen response is better). If they're close, probability approaches 0.5 (uncertain).

**Training loss** (negative log-likelihood):
```
Loss = -log(sigmoid(r(chosen) - r(rejected)))
```

This loss pushes the model to give higher scores to chosen responses and lower scores to rejected ones.

### 4. Reward Model Architecture

```
┌─────────────────────────────┐
│        Input Text           │
│  (prompt + response)        │
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│   Pre-trained Language Model│
│   (e.g., Llama, GPT)       │
│                             │
│   Outputs hidden states     │
│   for each token            │
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│   Take last token's         │
│   hidden state              │
│   (or pool all tokens)      │
└─────────────┬───────────────┘
              │ [hidden_size]
              ▼
┌─────────────────────────────┐
│   Linear Layer              │
│   hidden_size → 1           │
│   (scalar head)             │
└─────────────┬───────────────┘
              │ [1]
              ▼
         Reward Score
         (scalar float)
```

The key change from a normal language model: instead of a vocabulary-sized output, we add a single linear layer that projects the hidden state to a scalar value.

### 5. Reward Hacking

Reward hacking occurs when the language model finds ways to get high reward scores without actually being helpful:

| Hack | Example | Why It Gets High Scores |
|------|---------|------------------------|
| Verbosity | Padding responses with filler | Reward model associates length with quality |
| Sycophancy | "What a great question!" | Reward model associates politeness with quality |
| Repetition | Restating the same point | Reward model gives credit for covering key points |
| Style over substance | Confident but wrong | Reward model fooled by authoritative tone |

This is why the KL penalty in RLHF is important -- it prevents the model from drifting too far from natural language to exploit reward model weaknesses.

### 6. Reward Model Evaluation

How to tell if your reward model is good:

| Metric | What It Measures |
|--------|-----------------|
| **Accuracy** | How often does it rank chosen > rejected? |
| **Calibration** | Are confidence scores meaningful? |
| **Robustness** | Does it resist adversarial examples? |
| **Agreement with humans** | Does it match new human preferences? |

Good reward models achieve 65-75% accuracy on held-out preference data. Human agreement is typically 60-75% (humans disagree with each other too).

### 7. Open-Source Reward Models

| Model | Base | Training Data |
|-------|------|---------------|
| OpenAssistant RM | Llama | OASST preferences |
| UltraRM | Llama 2 | UltraFeedback |
| Starling RM | Llama 2 | Nectar dataset |
| ArmoRM | Llama 3 | Mix of preference datasets |

These can be used as judges for evaluating other models, or as starting points for training your own reward model.

## Code Walkthrough

**Files:** `reward_model_demo.py`

This script:
1. Builds a simple reward model from scratch: takes a pre-trained model backbone and adds a scalar head
2. Shows the Bradley-Terry loss calculation
3. Trains on synthetic preference pairs
4. Demonstrates scoring sample responses and ranking them

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module07_alignment/step03_reward_models
python reward_model_demo.py
```

## Exercises

1. **Preference annotation**: Write 10 preference pairs (prompt + chosen + rejected). What criteria did you use to decide which response is better?

2. **Loss computation**: Given reward scores r_chosen=2.0 and r_rejected=0.5, compute the Bradley-Terry loss by hand. What happens when r_chosen < r_rejected?

3. **Reward hacking analysis**: Generate 5 examples where a reward model might be "hacked" (responses that score high but are actually poor). What patterns do you see?

4. **Accuracy experiment**: Modify the code to train with different numbers of preference pairs (100, 500, 1000). How does accuracy change?

## Key Takeaway

A reward model converts human preferences (A is better than B) into numerical scores that can guide language model optimization. It uses a pre-trained language model backbone with a scalar output head, trained with the Bradley-Terry loss. While powerful, reward models can be exploited through reward hacking, which is why careful design and evaluation are essential. The reward model is the bridge between human judgment and automated optimization in the RLHF pipeline.
