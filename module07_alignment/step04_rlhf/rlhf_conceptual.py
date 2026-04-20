"""
RLHF Conceptual Implementation
================================
Shows the RLHF loop mechanics: generate response -> score with reward model ->
compute PPO loss -> update policy.

Uses a tiny model and toy reward function to make the mechanics clear.
This is NOT a production RLHF implementation -- it's designed to teach
the concepts by making every step visible.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random

# ============================================================================
# Part 1: The RLHF Pipeline Overview
# ============================================================================

def show_pipeline_overview():
    """Print the conceptual RLHF pipeline."""
    print("=" * 70)
    print("PART 1: THE RLHF PIPELINE")
    print("=" * 70)

    print("""
The RLHF pipeline has 3 stages:

STAGE 1: Supervised Fine-Tuning (SFT)
  Base Model + Instruction Data -> SFT Model
  (Standard fine-tuning, see Module 05)

STAGE 2: Reward Model Training
  Pre-trained Model + Preference Data -> Reward Model
  (See Step 03 of this module)

STAGE 3: PPO Optimization (THIS STEP)
  for each batch of prompts:
    1. Generate responses using current policy
    2. Score responses with reward model
    3. Compute KL penalty vs reference model
    4. Compute PPO loss
    5. Update policy (gradient descent)

  Total reward = RM_score - beta * KL_penalty

We implement Stage 3 with a toy model to show the mechanics.
""")


# ============================================================================
# Part 2: Tiny Language Model (Policy)
# ============================================================================

class TinyLM(nn.Module):
    """
    A minimal language model used as the RL policy.

    In real RLHF, this would be a full LLM (Llama, GPT, etc.).
    Here we use a tiny model so we can see the training dynamics clearly.
    """

    def __init__(self, vocab_size=50, d_model=64, n_heads=2, n_layers=1,
                 max_len=32):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len

        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.0, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids):
        """Get logits for all positions."""
        seq_len = input_ids.shape[1]
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.embed(input_ids) + self.pos_embed(positions)

        # Causal mask
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=input_ids.device) * float('-inf'),
            diagonal=1
        )

        x = self.transformer(x, mask=causal_mask)
        logits = self.lm_head(x)
        return logits

    def generate(self, prompt_ids, max_new_tokens=10, temperature=1.0):
        """
        Generate tokens autoregressively.

        Returns:
            generated_ids: full sequence (prompt + generated)
            log_probs: log probabilities of each generated token
        """
        self.eval()
        current_ids = prompt_ids.clone()
        log_probs = []

        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = self.forward(current_ids)
                next_logits = logits[:, -1, :] / temperature

                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, 1)

                # Record log probability of the chosen token
                log_prob = F.log_softmax(next_logits, dim=-1)
                token_log_prob = log_prob.gather(1, next_token).squeeze(-1)
                log_probs.append(token_log_prob)

                current_ids = torch.cat([current_ids, next_token], dim=1)

                # Truncate to max length
                if current_ids.shape[1] >= self.max_len:
                    break

        return current_ids, torch.stack(log_probs, dim=1)

    def get_log_probs(self, input_ids, response_start_idx):
        """Get log probabilities for the response portion of input."""
        logits = self.forward(input_ids)
        log_probs = F.log_softmax(logits, dim=-1)

        # Get log prob of each actual token (teacher-forced)
        # Shift: logits[t] predicts token[t+1]
        response_logits = log_probs[:, response_start_idx-1:-1, :]
        response_tokens = input_ids[:, response_start_idx:]

        token_log_probs = response_logits.gather(
            2, response_tokens.unsqueeze(-1)
        ).squeeze(-1)

        return token_log_probs


# ============================================================================
# Part 3: Toy Reward Function
# ============================================================================

def toy_reward_function(generated_ids, prompt_length):
    """
    A toy reward function that simulates a reward model.

    In real RLHF, this would be the trained reward model from Step 03.
    Here we define simple rules:
    - Reward for using "good" tokens (IDs 1-15)
    - Penalty for using "bad" tokens (IDs 35-49)
    - Slight bonus for moderate length
    - Penalty for very short or very long responses
    """
    batch_size = generated_ids.shape[0]
    rewards = torch.zeros(batch_size)

    for i in range(batch_size):
        response = generated_ids[i, prompt_length:]
        resp_len = response.shape[0]

        # Count good and bad tokens
        good_count = ((response >= 1) & (response <= 15)).sum().item()
        bad_count = ((response >= 35) & (response <= 49)).sum().item()

        # Base reward from token quality
        reward = (good_count - bad_count) * 0.3

        # Length bonus/penalty
        if 5 <= resp_len <= 10:
            reward += 1.0  # Good length
        elif resp_len < 3:
            reward -= 1.0  # Too short
        elif resp_len > 15:
            reward -= 0.5  # Too long

        rewards[i] = reward

    return rewards


# ============================================================================
# Part 4: KL Divergence Computation
# ============================================================================

def compute_kl_penalty(policy_log_probs, reference_log_probs):
    """
    Compute token-level KL divergence between policy and reference.

    KL(policy || reference) = sum(policy_prob * (policy_log_prob - ref_log_prob))

    For simplicity, we use the approximation:
    KL approx = policy_log_prob - reference_log_prob
    (This is the per-token KL, which is common in RLHF implementations)
    """
    # Per-token KL divergence
    kl_per_token = policy_log_probs - reference_log_probs

    # Sum over tokens for each sequence
    kl_per_sequence = kl_per_token.sum(dim=1)

    return kl_per_sequence


def demonstrate_kl_penalty():
    """Show how KL penalty works."""
    print("=" * 70)
    print("PART 2: KL PENALTY DEMONSTRATION")
    print("=" * 70)

    print("\nThe KL penalty prevents the policy from drifting too far from")
    print("the reference model (SFT model).\n")

    print("Total Reward = RM_score - beta * KL(policy || reference)\n")

    # Simulate different scenarios
    scenarios = [
        ("Same as reference", 0.0, 2.0),
        ("Slightly different", 0.5, 2.5),
        ("Moderately different", 2.0, 3.0),
        ("Very different", 5.0, 4.0),
        ("Extremely different", 15.0, 5.0),
    ]

    beta = 0.1
    print(f"Beta = {beta}")
    print(f"{'Scenario':<25} {'KL':<8} {'RM Score':<10} {'KL Penalty':<12} {'Total Reward':<12}")
    print("-" * 70)

    for name, kl, rm_score in scenarios:
        kl_penalty = beta * kl
        total = rm_score - kl_penalty
        print(f"{name:<25} {kl:<8.1f} {rm_score:<10.1f} {kl_penalty:<12.1f} {total:<12.1f}")

    print()
    print("Notice: even though 'Very different' gets a high RM score (4.0),")
    print("the KL penalty drags its total reward down.")
    print("The model learns: improve quality, but stay close to natural language.\n")


# ============================================================================
# Part 5: Simplified PPO Update
# ============================================================================

def ppo_update(policy, reference, optimizer, prompts, beta=0.1, clip_eps=0.2,
               max_new_tokens=10):
    """
    One PPO update step.

    1. Generate responses with current policy
    2. Score with reward function
    3. Compute advantages
    4. Update policy with clipped objective
    """
    device = next(policy.parameters()).device
    prompt_length = prompts.shape[1]

    # --- Step 1: Generate responses ---
    policy.eval()
    with torch.no_grad():
        generated, old_log_probs = policy.generate(
            prompts, max_new_tokens=max_new_tokens
        )

    # --- Step 2: Score with reward function ---
    rewards = toy_reward_function(generated, prompt_length).to(device)

    # --- Step 3: Compute KL penalty ---
    reference.eval()
    with torch.no_grad():
        ref_log_probs = reference.get_log_probs(generated, prompt_length)

    # Recompute policy log probs (for gradient)
    policy.train()
    new_log_probs = policy.get_log_probs(generated, prompt_length)

    # KL divergence (per sequence)
    kl_div = (new_log_probs - ref_log_probs).sum(dim=1)

    # Total reward with KL penalty
    total_rewards = rewards - beta * kl_div.detach()

    # --- Step 4: PPO clipped objective ---
    # Probability ratio
    ratio = (new_log_probs - old_log_probs).sum(dim=1).exp()

    # Advantage = total reward (simplified; real PPO uses GAE)
    advantages = total_rewards - total_rewards.mean()

    # Clipped objective
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
    ppo_loss = -torch.min(unclipped, clipped).mean()

    # --- Step 5: Update ---
    optimizer.zero_grad()
    ppo_loss.backward()

    # Gradient clipping for stability
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()

    return {
        "loss": ppo_loss.item(),
        "reward_mean": rewards.mean().item(),
        "kl_mean": kl_div.detach().mean().item(),
        "total_reward_mean": total_rewards.mean().item(),
    }


# ============================================================================
# Part 6: Full Training Loop
# ============================================================================

def run_rlhf_training(beta=0.1, num_steps=50):
    """Run the full RLHF training loop."""
    print(f"\n--- Training with beta={beta} ---")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize policy and reference (both start from same weights)
    vocab_size = 50
    policy = TinyLM(vocab_size=vocab_size).to(device)
    reference = TinyLM(vocab_size=vocab_size).to(device)
    reference.load_state_dict(policy.state_dict())

    # Freeze reference model
    for param in reference.parameters():
        param.requires_grad = False

    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)

    # Training prompts (batch of simple prompts)
    prompt_len = 5
    batch_size = 16

    history = []

    for step in range(num_steps):
        # Random prompts each step
        prompts = torch.randint(0, vocab_size // 5, (batch_size, prompt_len)).to(device)

        stats = ppo_update(
            policy, reference, optimizer, prompts,
            beta=beta, max_new_tokens=10
        )

        history.append(stats)

        if (step + 1) % 10 == 0:
            print(f"  Step {step+1:3d}: "
                  f"Reward={stats['reward_mean']:>6.2f}, "
                  f"KL={stats['kl_mean']:>6.3f}, "
                  f"Total={stats['total_reward_mean']:>6.2f}, "
                  f"Loss={stats['loss']:>6.3f}")

    return history, policy, reference, device


def run_full_experiment():
    """Run RLHF with different beta values to show the tradeoff."""
    print("\n" + "=" * 70)
    print("PART 3: RLHF TRAINING (PPO)")
    print("=" * 70)

    print("\nTraining a tiny LM with PPO and toy reward function.")
    print("We will try different beta values to show the KL-reward tradeoff.\n")

    results = {}

    # Try different beta values
    for beta in [0.0, 0.05, 0.2]:
        history, policy, reference, device = run_rlhf_training(
            beta=beta, num_steps=50
        )
        results[beta] = history

    # Compare final results
    print("\n" + "=" * 70)
    print("COMPARISON: Effect of KL Penalty (beta)")
    print("=" * 70)

    print(f"\n{'Beta':<8} {'Final Reward':<14} {'Final KL':<12} {'Final Total':<14}")
    print("-" * 50)

    for beta, history in results.items():
        # Average last 10 steps
        last_10 = history[-10:]
        avg_reward = sum(h["reward_mean"] for h in last_10) / 10
        avg_kl = sum(h["kl_mean"] for h in last_10) / 10
        avg_total = sum(h["total_reward_mean"] for h in last_10) / 10
        print(f"{beta:<8.2f} {avg_reward:<14.3f} {avg_kl:<12.3f} {avg_total:<14.3f}")

    print("""
Observations:
  - beta=0.0 (no KL penalty): Highest raw reward, but model drifts far
    from reference. In practice, this leads to reward hacking.
  - beta=0.05 (moderate penalty): Balanced -- good reward with controlled drift.
  - beta=0.2 (strong penalty): Model stays close to reference but
    cannot improve as much. Safer but less capable.

The art of RLHF is finding the right beta for your use case.
""")


# ============================================================================
# Part 7: Showing Before/After Responses
# ============================================================================

def show_before_after(policy, reference, device):
    """Compare responses from reference (before) and policy (after RLHF)."""
    print("=" * 70)
    print("PART 4: BEFORE vs AFTER RLHF")
    print("=" * 70)

    prompt = torch.randint(0, 10, (1, 5)).to(device)
    print(f"\nPrompt tokens: {prompt[0].tolist()}")

    print("\n--- Reference Model (before RLHF) ---")
    ref_responses = []
    for i in range(5):
        gen, _ = reference.generate(prompt, max_new_tokens=10, temperature=0.8)
        response = gen[0, 5:].tolist()
        reward = toy_reward_function(gen, 5).item()
        ref_responses.append(reward)
        print(f"  Response {i+1}: {response}  (reward: {reward:.2f})")

    print("\n--- Policy Model (after RLHF) ---")
    policy_responses = []
    for i in range(5):
        gen, _ = policy.generate(prompt, max_new_tokens=10, temperature=0.8)
        response = gen[0, 5:].tolist()
        reward = toy_reward_function(gen, 5).item()
        policy_responses.append(reward)
        print(f"  Response {i+1}: {response}  (reward: {reward:.2f})")

    ref_avg = sum(ref_responses) / len(ref_responses)
    policy_avg = sum(policy_responses) / len(policy_responses)
    print(f"\nAverage reward - Reference: {ref_avg:.2f}, Policy: {policy_avg:.2f}")
    print(f"Improvement: {policy_avg - ref_avg:+.2f}")

    if policy_avg > ref_avg:
        print("RLHF successfully improved the model's responses!")
    else:
        print("(With a toy model, results vary. Real RLHF shows clear improvement.)")


# ============================================================================
# Part 8: TRL Library Reference
# ============================================================================

def show_trl_reference():
    """Show how you would do this with the TRL library."""
    print("\n" + "=" * 70)
    print("PART 5: REAL RLHF WITH TRL LIBRARY")
    print("=" * 70)

    print("""
In practice, you would use the TRL library by Hugging Face:

  from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead
  from transformers import AutoTokenizer

  # 1. Load SFT model with value head (PPO needs value estimates)
  model = AutoModelForCausalLMWithValueHead.from_pretrained("your-sft-model")
  ref_model = AutoModelForCausalLMWithValueHead.from_pretrained("your-sft-model")
  tokenizer = AutoTokenizer.from_pretrained("your-sft-model")

  # 2. Configure PPO
  config = PPOConfig(
      batch_size=64,
      learning_rate=1.41e-5,
      init_kl_coef=0.2,         # beta (KL penalty coefficient)
      adap_kl_ctrl=True,        # Adaptive KL control
      cliprange=0.2,            # PPO clipping
  )

  # 3. Create PPO trainer
  trainer = PPOTrainer(config=config, model=model, ref_model=ref_model,
                       tokenizer=tokenizer)

  # 4. Training loop
  for batch in dataloader:
      query_tensors = batch["input_ids"]
      response_tensors = trainer.generate(query_tensors)
      texts = tokenizer.batch_decode(response_tensors)
      rewards = reward_model(texts)
      stats = trainer.step(query_tensors, response_tensors, rewards)

Key differences from our toy implementation:
  - Uses a real LLM backbone (Llama, GPT, etc.)
  - Value head estimates state values (for advantage computation)
  - Adaptive KL coefficient (adjusts beta dynamically)
  - Proper GAE (Generalized Advantage Estimation)
  - Batched generation with proper padding
  - Gradient accumulation for large models
""")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("RLHF CONCEPTUAL IMPLEMENTATION")
    print("=" * 70)
    print("Showing the RLHF training loop with a toy model.\n")

    # Overview
    show_pipeline_overview()

    # KL penalty demo
    demonstrate_kl_penalty()

    # Full training with different betas
    run_full_experiment()

    # Also do a single detailed run for before/after
    print("\n" + "=" * 70)
    print("DETAILED RUN: Before vs After RLHF")
    print("=" * 70)
    history, policy, reference, device = run_rlhf_training(beta=0.05, num_steps=80)
    show_before_after(policy, reference, device)

    # TRL reference
    show_trl_reference()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. RLHF uses PPO to optimize a language model against a reward model.
2. The KL penalty prevents reward hacking by keeping the model close
   to its SFT starting point.
3. The tradeoff: higher beta = safer but less improvement,
   lower beta = more improvement but risk of reward hacking.
4. Real RLHF is complex (TRL library handles the engineering).
5. Modern alternatives like DPO (next step) simplify this significantly.
""")
