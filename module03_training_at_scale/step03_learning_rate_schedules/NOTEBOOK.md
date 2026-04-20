# Step 03: Learning Rate Schedules

## Prerequisites
- Step 02 (optimizers -- especially Adam)
- Understanding of the training loop

## The Big Idea

Using a constant learning rate throughout training is like driving at the same speed on every road. At the start of training, parameters are random and gradients are noisy -- you need to start slow (warmup) to avoid destabilizing the network. In the middle, you can go faster. Near the end, you want to slow down for fine-grained convergence. **Learning rate schedules** automate this: they change the learning rate during training according to a predefined plan.

The standard for transformer training is **linear warmup followed by cosine decay**. Warmup gradually increases the learning rate from near-zero to the peak over the first few thousand steps, letting the Adam optimizer's running averages stabilize. Then cosine decay smoothly decreases the LR to near-zero by the end of training. This simple schedule is used by virtually all modern LLM training runs -- GPT, Llama, Gemma, and others.

Getting the learning rate right (and scheduling it properly) has more impact on training success than almost any other hyperparameter. An LR that is too high causes divergence; too low wastes compute.

## Key Concepts

### 1. Why Constant LR is Suboptimal

With a constant learning rate:
- **Early training**: Adam's moment estimates (m, v) start at zero. Large LR with poor estimates = unstable updates, possible divergence.
- **Mid training**: A well-chosen constant LR works okay here.
- **Late training**: The model is near a minimum. Large steps overshoot, preventing fine convergence.

### 2. Warmup

Gradually increase LR from ~0 to peak_lr over N warmup steps:

```
if step < warmup_steps:
    lr = peak_lr * (step / warmup_steps)
```

Why it helps:
- Lets Adam's running averages (m, v) populate with meaningful values
- Prevents large parameter updates when the model is still "cold"
- Typical warmup: 1-5% of total training steps

### 3. Cosine Decay

After warmup, decrease LR following a cosine curve:

```
lr = min_lr + 0.5 * (peak_lr - min_lr) * (1 + cos(pi * progress))
```

Where `progress` goes from 0 (end of warmup) to 1 (end of training).

The cosine shape starts with slow decrease, accelerates in the middle, then slows again at the end -- a smooth "soft landing."

### 4. Other Common Schedules

| Schedule | Shape | Used By |
|---|---|---|
| Warmup + Cosine | Ramp up, smooth decay | GPT, Llama, most LLMs |
| Warmup + Linear | Ramp up, straight decay | BERT, some LLMs |
| Step Decay | Drops by factor at fixed epochs | CNNs (ResNet) |
| Exponential Decay | Continuous exponential drop | Older models |
| OneCycleLR | Ramp up then ramp down | Fast training, Super-Convergence |
| Constant | No change | Baseline / debugging |

### 5. The Warmup + Cosine Standard

```
Peak LR
  |         /\
  |        /  \
  |       /    \
  |      /      \___
  |     /           \___
  |    /                \___
  |   /                     \___
  |  /                          \
  | /                            \
  |/                              \
  +─────────────────────────────────→ step
  |warm|      cosine decay          |
  |up  |                            |
```

Typical values for transformer training:
- Peak LR: 1e-4 to 6e-4
- Warmup: 2000 steps (or ~1-5% of total)
- Min LR: peak_lr / 10 or 0
- Total steps: depends on dataset size

### 6. Learning Rate Finder

How to choose peak LR? Use the LR finder:
1. Start with a tiny LR (1e-7)
2. Train for one epoch, increasing LR exponentially each batch
3. Plot loss vs LR
4. Best peak LR is just before the loss starts increasing rapidly

This was popularized by Leslie Smith (2017) and works well in practice.

### 7. Schedule Impact on Training

The right schedule can:
- Prevent early divergence (warmup)
- Speed up convergence (higher peak LR than safe constant)
- Improve final loss (decay allows fine-grained convergence)
- Save compute (reach same quality in fewer steps)

## Code Walkthrough

**File:** `lr_schedules.py`

Implements and visualizes 5+ learning rate schedules. Shows the LR curves as ASCII art. Demonstrates warmup + cosine decay (the transformer standard). Trains a small model with different schedules and compares convergence.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module03_training_at_scale/step03_learning_rate_schedules/
python lr_schedules.py
```

## Exercises

### Exercise 1: Warmup Length
Try warmup of 0, 100, 500, 2000 steps. With Adam, how does warmup length affect early training stability?

### Exercise 2: Peak LR
Use the cosine schedule with peak_lr = 1e-5, 1e-4, 1e-3, 1e-2. Which gives the lowest final loss? Which diverges?

### Exercise 3: Cosine vs Linear Decay
Compare cosine and linear decay with the same peak LR and total steps. Which reaches lower final loss?

### Exercise 4: OneCycleLR
Implement OneCycleLR (ramp up to peak, then ramp down below initial LR). How does it compare to warmup+cosine?

### Exercise 5: Apply to Mini GPT
Go back to Module 02's mini GPT. Replace the constant LR with warmup + cosine decay. Does it train better?

## Key Takeaway

Learning rate schedules adapt the step size throughout training: start slow (warmup for optimizer stability), go fast (peak LR for rapid progress), then slow down (decay for fine convergence). The warmup + cosine decay schedule is the industry standard for transformer training. Getting the learning rate and schedule right is one of the most impactful hyperparameter decisions in deep learning.
