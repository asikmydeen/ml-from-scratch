# Step 05: DPO (Direct Preference Optimization)

## Prerequisites
- Understanding of RLHF pipeline (Step 04)
- Understanding of reward models and Bradley-Terry (Step 03)
- Familiarity with fine-tuning and cross-entropy loss (Module 05)

## The Big Idea

DPO is a simpler alternative to RLHF that achieves similar results without needing a separate reward model or PPO. The key insight from the DPO paper (Rafailov et al., 2023) is elegant: you can mathematically derive that the optimal RLHF policy has a closed-form solution in terms of the reward function, and then rearrange the equations to express the loss directly in terms of preference data.

Instead of the three-step RLHF pipeline (SFT -> train reward model -> PPO), DPO collapses it into a single step: fine-tune directly on preference pairs. You give the model pairs of (chosen response, rejected response) and a reference model (usually the SFT model), and the DPO loss pushes the model to increase the probability of chosen responses relative to rejected ones, while staying close to the reference model.

This is a major practical improvement. RLHF requires training and maintaining a separate reward model, implementing PPO (which is notoriously finicky), managing multiple model copies in memory, and tuning many hyperparameters. DPO reduces this to standard supervised fine-tuning with a specialized loss function. Most modern alignment pipelines now use DPO or its variants.

## Key Concepts

### 1. The Key Mathematical Insight

The RLHF optimal policy can be written as:

```
pi*(y|x) = (1/Z(x)) * pi_ref(y|x) * exp(r(x,y) / beta)
```

Rearranging for the reward:
```
r(x,y) = beta * log(pi*(y|x) / pi_ref(y|x)) + beta * log(Z(x))
```

Substituting into the Bradley-Terry preference model and simplifying (the Z(x) terms cancel):

```
DPO Loss = -log(sigmoid(beta * (log(pi/pi_ref)_chosen - log(pi/pi_ref)_rejected)))
```

This is the DPO loss. No reward model needed -- just log probability ratios.

### 2. DPO vs RLHF Comparison

```
RLHF Pipeline:                    DPO Pipeline:
┌──────────┐                      ┌──────────┐
│ SFT Model│                      │ SFT Model│
└────┬─────┘                      └────┬─────┘
     │                                 │
     ├── Train Reward Model            │ (skip!)
     │                                 │
     ├── Run PPO (complex!)            ├── DPO Loss
     │   - Generate responses          │   (standard fine-tuning)
     │   - Score with RM               │
     │   - Compute advantages          │
     │   - Clip updates                │
     │                                 │
     ▼                                 ▼
┌──────────┐                      ┌──────────┐
│ Aligned  │                      │ Aligned  │
│  Model   │                      │  Model   │
└──────────┘                      └──────────┘
```

| Aspect | RLHF | DPO |
|--------|------|-----|
| Reward model needed | Yes | No |
| Training algorithm | PPO (RL) | Supervised fine-tuning |
| Stability | Tricky to tune | More stable |
| Memory | 4 models (policy, ref, RM, value) | 2 models (policy, ref) |
| Implementation | Complex | Simple |
| Performance | Benchmark | Comparable |

### 3. The DPO Loss Function

```
L_DPO = -E[log sigmoid(beta * (
    log pi_theta(y_w | x) / pi_ref(y_w | x)   # chosen ratio
  - log pi_theta(y_l | x) / pi_ref(y_l | x)   # rejected ratio
))]
```

Where:
- `pi_theta` = current model (being trained)
- `pi_ref` = reference model (frozen SFT model)
- `y_w` = chosen (winning) response
- `y_l` = rejected (losing) response
- `beta` = temperature parameter

The loss says: make the log-probability ratio (vs reference) higher for chosen responses and lower for rejected responses.

### 4. Beta Parameter

Beta controls how far the model can deviate from the reference:

| Beta | Effect |
|------|--------|
| Small (0.01) | Model can deviate far from reference. Stronger alignment but risk of degradation |
| Medium (0.1) | Standard setting. Good balance of alignment and quality |
| Large (0.5+) | Model stays very close to reference. Conservative, less alignment |

This is analogous to the KL coefficient (beta) in RLHF -- they serve the same purpose of controlling deviation from the reference model.

### 5. DPO Data Format

DPO needs preference data in this format:

```json
{
    "prompt": "What is the capital of France?",
    "chosen": "The capital of France is Paris, located in the north-central part of the country.",
    "rejected": "I think it might be London or maybe Berlin."
}
```

Popular preference datasets:
- **UltraFeedback**: 64K preferences from GPT-4 rankings
- **HH-RLHF**: Anthropic's helpfulness and harmlessness data
- **Nectar**: 180K GPT-4 ranked responses
- **Argilla DPO Mix**: Curated mix for DPO training

### 6. DPO Variants

| Variant | Key Difference |
|---------|---------------|
| **IPO** | Identity Preference Optimization -- avoids overfitting to preferences |
| **KTO** | Kahneman-Tversky Optimization -- works with binary (good/bad) labels, no pairs needed |
| **ORPO** | Odds Ratio Preference Optimization -- combines SFT and alignment in one step |
| **SimPO** | Simple Preference Optimization -- removes need for reference model |
| **CPO** | Contrastive Preference Optimization -- adds SFT loss to DPO |

### 7. TRL DPOTrainer

```python
from trl import DPOConfig, DPOTrainer

config = DPOConfig(
    beta=0.1,
    learning_rate=5e-7,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
)

trainer = DPOTrainer(
    model=model,
    ref_model=ref_model,
    args=config,
    train_dataset=dataset,
    tokenizer=tokenizer,
)

trainer.train()
```

## Code Walkthrough

**Files:** `dpo_training.py`

This script:
1. Implements the DPO loss from scratch to show the math
2. Creates synthetic preference data
3. Trains a small model with DPO
4. Compares responses before and after DPO training
5. Shows the loss curve and how the model's preferences shift

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module07_alignment/step05_dpo
python dpo_training.py
```

## Exercises

1. **Beta sweep**: Train with beta values of 0.01, 0.1, 0.5, and 1.0. Plot (or print) the loss curve for each. Which gives the best balance?

2. **Loss derivation**: Starting from the Bradley-Terry model and the RLHF optimal policy, derive the DPO loss step by step. (Hint: substitute the rearranged reward into Bradley-Terry.)

3. **Data quality**: Create 5 preference pairs where the "chosen" is only slightly better than "rejected." How does the model handle ambiguous preferences compared to clear ones?

4. **TRL experiment**: Use TRL's DPOTrainer to fine-tune a small model (e.g., TinyLlama) on a subset of UltraFeedback. Compare with the from-scratch implementation.

5. **DPO vs RLHF**: If you completed the RLHF step, compare the final reward scores of DPO-trained and RLHF-trained models on the same preference data. Which converges faster?

## Key Takeaway

DPO achieves the same goal as RLHF (aligning models with human preferences) but with a much simpler implementation. By deriving a closed-form solution from the RLHF objective, DPO eliminates the need for a separate reward model and the complexity of PPO. The result is a stable, efficient training procedure that has become the standard for preference-based alignment. The beta parameter controls the alignment-quality tradeoff, just like the KL coefficient in RLHF.
