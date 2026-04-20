# Step 04: RLHF (Reinforcement Learning from Human Feedback)

## Prerequisites
- Understanding of instruction tuning (Step 01)
- Understanding of reward models (Step 03)
- Basic familiarity with reinforcement learning concepts (policy, reward, optimization)

## The Big Idea

RLHF is the technique that transformed language models from text completers into helpful assistants. It's the process used to train ChatGPT, Claude, and other leading AI assistants. The core idea is simple: use a reward model (trained on human preferences) to guide a language model toward generating responses that humans prefer.

The full RLHF pipeline has three stages: (1) Supervised Fine-Tuning (SFT) on demonstration data, (2) training a reward model on human preference comparisons, and (3) optimizing the language model using Proximal Policy Optimization (PPO) against the reward model. Stage 3 is where the "reinforcement learning" happens -- the model generates responses, the reward model scores them, and the model updates its weights to produce higher-scoring responses.

The key challenge is preventing the model from "reward hacking" -- gaming the reward model by producing responses that score high but are actually low quality. RLHF addresses this with a KL divergence penalty that keeps the optimized model close to the original SFT model. This creates a tug-of-war: the reward signal pulls the model toward higher-scoring responses, while the KL penalty pulls it back toward natural language.

## Key Concepts

### 1. The RLHF Pipeline

```
Stage 1: SFT (Supervised Fine-Tuning)
┌──────────┐    instruction     ┌──────────┐
│Base Model │ ──── data ────── │ SFT Model│
│ (Llama)  │    (demonstrations)│          │
└──────────┘                    └──────────┘

Stage 2: Reward Model Training
┌──────────┐    preference      ┌──────────┐
│Pre-trained│ ──── pairs ────── │ Reward   │
│  Model   │    (A > B)         │  Model   │
└──────────┘                    └──────────┘

Stage 3: PPO Optimization
┌──────────┐                    ┌──────────┐
│ SFT Model│ ← policy updates ←│   PPO    │
│ (policy) │                    │ Trainer  │
└─────┬────┘                    └─────┬────┘
      │ generates                     │ computes
      │ responses                     │ loss
      ▼                               │
┌──────────┐                          │
│ Reward   │ ── scores responses ─────┘
│  Model   │
└──────────┘
```

### 2. PPO (Proximal Policy Optimization)

PPO is the RL algorithm used in RLHF. In the RL framing:

| RL Concept | RLHF Equivalent |
|------------|-----------------|
| **Agent** | The language model |
| **Environment** | The prompt + reward model |
| **Action** | Generating the next token |
| **State** | Tokens generated so far |
| **Policy** | The model's probability distribution over tokens |
| **Reward** | Reward model score for the complete response |

PPO works by:
1. Generate a batch of responses using the current policy
2. Score each response with the reward model
3. Compute the advantage (how much better/worse than expected)
4. Update the policy to increase probability of high-advantage tokens
5. Clip the update to prevent too-large policy changes (the "proximal" part)

### 3. The KL Penalty

The KL divergence penalty is crucial for preventing reward hacking:

```
Total Reward = RM_score(response) - beta * KL(policy || reference)
```

Where:
- `RM_score`: the reward model's score
- `beta`: controls the strength of the penalty (typically 0.01-0.2)
- `KL(policy || reference)`: how different the current policy is from the SFT model

```
                    ┌─── RM score pulls toward "better" responses
                    │
Total Reward = RM_score - beta * KL_penalty
                                    │
                                    └─── KL penalty pulls toward natural language
```

Without the KL penalty, the model degenerates into reward-hacking mode. With too much KL penalty, the model barely changes from the SFT baseline.

### 4. The PPO Objective

The PPO loss function (simplified):

```
L_PPO = -min(r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t)

where:
  r_t = pi_theta(a|s) / pi_old(a|s)    (probability ratio)
  A_t = advantage estimate               (how good this action was)
  eps = clipping parameter (typically 0.2)
```

The clipping prevents the policy from changing too much in a single update. This is what makes PPO "proximal" -- it stays close to the previous policy.

### 5. InstructGPT: The Paper That Started It All

The InstructGPT paper (Ouyang et al., 2022) introduced the RLHF pipeline:

1. Started with GPT-3 (175B parameters)
2. SFT on 13K demonstration examples from human labelers
3. Trained RM on 33K preference comparisons
4. PPO optimization for a few hundred steps
5. Result: InstructGPT (1.3B) preferred by humans over GPT-3 (175B)

Key finding: A much smaller RLHF-trained model can be preferred over a much larger base model. Alignment matters more than raw scale.

### 6. Why RLHF Is Hard

| Challenge | Description |
|-----------|-------------|
| **Reward hacking** | Model exploits reward model weaknesses |
| **Training instability** | PPO is notoriously unstable, requires careful hyperparameters |
| **Cost** | Need human annotators, multiple model copies in memory |
| **KL-reward tradeoff** | Too little KL = reward hacking, too much = no improvement |
| **Mode collapse** | Model converges to a narrow set of responses |
| **Alignment tax** | Some capabilities degrade after RLHF |

### 7. TRL Library

The TRL (Transformer Reinforcement Learning) library by Hugging Face makes RLHF accessible:

```python
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead

# 1. Load model with value head (needed for PPO)
model = AutoModelForCausalLMWithValueHead.from_pretrained("sft-model")

# 2. Configure PPO
config = PPOConfig(batch_size=64, learning_rate=1e-5)

# 3. Create trainer
trainer = PPOTrainer(config, model, tokenizer=tokenizer)

# 4. Training loop
for batch in dataset:
    response = model.generate(batch["input_ids"])
    reward = reward_model(batch["input_ids"], response)
    trainer.step(batch["input_ids"], response, reward)
```

## Code Walkthrough

**Files:** `rlhf_conceptual.py`

This script implements a simplified RLHF loop:
1. Creates a tiny language model (the "policy")
2. Defines a toy reward function (simulates a reward model)
3. Implements the PPO update step with KL penalty
4. Shows how the policy shifts toward higher-reward responses over training
5. Demonstrates the KL-reward tradeoff with different beta values

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module07_alignment/step04_rlhf
python rlhf_conceptual.py
```

## Exercises

1. **KL penalty experiment**: Run the code with beta=0, beta=0.1, and beta=1.0. What happens to reward and KL divergence in each case?

2. **Reward hacking**: Modify the toy reward function to have an exploitable weakness (e.g., always give high reward to long sequences). Watch the model exploit it with and without KL penalty.

3. **PPO clipping**: Modify the clipping parameter from 0.2 to 0.5 and 0.05. How does training stability change?

4. **InstructGPT analysis**: Read the InstructGPT paper abstract and results section. What surprised you about the comparison between InstructGPT-1.3B and GPT-3-175B?

## Key Takeaway

RLHF optimizes a language model to produce responses that score high according to a reward model trained on human preferences. The PPO algorithm handles the optimization while a KL penalty prevents reward hacking. Despite its challenges (instability, cost, reward hacking), RLHF produced the breakthrough that turned language models into useful assistants. Modern alternatives like DPO (next step) simplify the process by eliminating the reward model and PPO entirely.
