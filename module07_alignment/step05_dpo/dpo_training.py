"""
DPO (Direct Preference Optimization) Training
===============================================
Fine-tune a small model with DPO. Shows the math, prepares preference data,
trains, and compares responses before/after.

DPO is simpler than RLHF: no reward model, no PPO.
Just a specialized loss function on preference pairs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import math
import copy

# ============================================================================
# Part 1: The DPO Loss Function (Math)
# ============================================================================

def demonstrate_dpo_loss():
    """Show the DPO loss computation step by step."""
    print("=" * 70)
    print("PART 1: DPO LOSS FUNCTION")
    print("=" * 70)

    print("""
DPO Loss = -log(sigmoid(beta * (
    log pi(y_chosen | x) / pi_ref(y_chosen | x)
  - log pi(y_rejected | x) / pi_ref(y_rejected | x)
)))

Computing this step by step:
""")

    beta = 0.1

    # Simulated log probabilities (per-sequence)
    scenarios = [
        {
            "name": "Model prefers chosen (good)",
            "pi_chosen": -5.0,
            "pi_ref_chosen": -6.0,
            "pi_rejected": -8.0,
            "pi_ref_rejected": -7.0,
        },
        {
            "name": "Model prefers rejected (bad, needs correction)",
            "pi_chosen": -8.0,
            "pi_ref_chosen": -6.0,
            "pi_rejected": -4.0,
            "pi_ref_rejected": -7.0,
        },
        {
            "name": "Model same as reference (no change yet)",
            "pi_chosen": -6.0,
            "pi_ref_chosen": -6.0,
            "pi_rejected": -7.0,
            "pi_ref_rejected": -7.0,
        },
    ]

    for scenario in scenarios:
        print(f"--- {scenario['name']} ---")

        # Step 1: Log ratios
        chosen_ratio = scenario["pi_chosen"] - scenario["pi_ref_chosen"]
        rejected_ratio = scenario["pi_rejected"] - scenario["pi_ref_rejected"]

        print(f"  log(pi/pi_ref) chosen:   {scenario['pi_chosen']:.1f} - {scenario['pi_ref_chosen']:.1f} = {chosen_ratio:.1f}")
        print(f"  log(pi/pi_ref) rejected: {scenario['pi_rejected']:.1f} - {scenario['pi_ref_rejected']:.1f} = {rejected_ratio:.1f}")

        # Step 2: Difference
        diff = chosen_ratio - rejected_ratio
        print(f"  Difference: {chosen_ratio:.1f} - {rejected_ratio:.1f} = {diff:.1f}")

        # Step 3: Scale by beta
        scaled = beta * diff
        print(f"  Scaled by beta={beta}: {scaled:.3f}")

        # Step 4: Sigmoid
        prob = 1.0 / (1.0 + math.exp(-scaled))
        print(f"  sigmoid({scaled:.3f}) = {prob:.4f}")

        # Step 5: Loss
        loss = -math.log(prob)
        print(f"  Loss = -log({prob:.4f}) = {loss:.4f}")
        print()

    # PyTorch implementation
    print("--- PyTorch Implementation (vectorized) ---")
    pi_chosen_logps = torch.tensor([-5.0, -8.0, -6.0])
    pi_ref_chosen_logps = torch.tensor([-6.0, -6.0, -6.0])
    pi_rejected_logps = torch.tensor([-8.0, -4.0, -7.0])
    pi_ref_rejected_logps = torch.tensor([-7.0, -7.0, -7.0])

    chosen_rewards = beta * (pi_chosen_logps - pi_ref_chosen_logps)
    rejected_rewards = beta * (pi_rejected_logps - pi_ref_rejected_logps)

    loss = -F.logsigmoid(chosen_rewards - rejected_rewards)
    print(f"Per-example losses: {loss.tolist()}")
    print(f"Mean DPO loss: {loss.mean().item():.4f}")


# ============================================================================
# Part 2: Small Language Model
# ============================================================================

class SmallLM(nn.Module):
    """Small language model for DPO demonstration."""

    def __init__(self, vocab_size=200, d_model=128, n_heads=4, n_layers=2,
                 max_len=64):
        super().__init__()
        self.vocab_size = vocab_size

        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids):
        """Get logits for all positions."""
        seq_len = input_ids.shape[1]
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.embed(input_ids) + self.pos_embed(positions)

        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=input_ids.device) * float('-inf'),
            diagonal=1
        )
        x = self.transformer(x, mask=causal_mask)
        x = self.ln(x)
        return self.lm_head(x)

    def get_sequence_log_probs(self, input_ids, response_start):
        """
        Compute total log probability of the response tokens.

        This is the key computation for DPO: we need
        log pi(response | prompt) = sum of log P(token_i | tokens_<i)
        """
        logits = self.forward(input_ids)
        log_probs = F.log_softmax(logits, dim=-1)

        # Shift: logits at position t predict token at position t+1
        shift_logits = log_probs[:, response_start-1:-1, :]
        shift_labels = input_ids[:, response_start:]

        # Gather log probs of actual tokens
        token_log_probs = shift_logits.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

        # Sum over response tokens to get sequence log probability
        seq_log_probs = token_log_probs.sum(dim=1)

        return seq_log_probs

    def generate(self, prompt, max_new_tokens=15, temperature=0.8):
        """Simple autoregressive generation."""
        self.eval()
        current = prompt.clone()

        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = self.forward(current)
                next_logits = logits[:, -1, :] / temperature
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, 1)
                current = torch.cat([current, next_token], dim=1)
                if current.shape[1] >= 64:
                    break

        return current


# ============================================================================
# Part 3: Preference Dataset
# ============================================================================

class DPODataset(Dataset):
    """
    Synthetic preference dataset for DPO training.

    Each example has prompt, chosen response, and rejected response.
    "Chosen" uses low-range tokens, "rejected" uses high-range tokens.
    """

    def __init__(self, num_examples=500, prompt_len=8, max_response_len=20):
        self.examples = []

        for _ in range(num_examples):
            prompt = torch.randint(1, 50, (prompt_len,))

            chosen_len = torch.randint(8, max_response_len, (1,)).item()
            chosen = torch.randint(1, 60, (chosen_len,))

            rejected_len = torch.randint(5, max_response_len, (1,)).item()
            rejected = torch.randint(140, 199, (rejected_len,))

            self.examples.append({
                "prompt": prompt,
                "chosen": torch.cat([prompt, chosen]),
                "rejected": torch.cat([prompt, rejected]),
                "prompt_len": prompt_len,
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def dpo_collate(batch):
    """Pad chosen and rejected sequences to equal length."""
    prompt_lens = [ex["prompt_len"] for ex in batch]
    chosen_seqs = [ex["chosen"] for ex in batch]
    rejected_seqs = [ex["rejected"] for ex in batch]

    max_len = max(
        max(s.shape[0] for s in chosen_seqs),
        max(s.shape[0] for s in rejected_seqs)
    )

    chosen_ids = torch.zeros(len(batch), max_len, dtype=torch.long)
    rejected_ids = torch.zeros(len(batch), max_len, dtype=torch.long)

    for i, (c, r) in enumerate(zip(chosen_seqs, rejected_seqs)):
        chosen_ids[i, :c.shape[0]] = c
        rejected_ids[i, :r.shape[0]] = r

    return {
        "chosen_ids": chosen_ids,
        "rejected_ids": rejected_ids,
        "prompt_len": prompt_lens[0],
    }


# ============================================================================
# Part 4: DPO Loss Implementation
# ============================================================================

def dpo_loss(policy_model, ref_model, chosen_ids, rejected_ids, prompt_len,
             beta=0.1):
    """
    Compute DPO loss.

    L = -log sigmoid(beta * (
        log pi(chosen|prompt)/pi_ref(chosen|prompt)
      - log pi(rejected|prompt)/pi_ref(rejected|prompt)
    ))
    """
    # Get log probabilities from policy
    pi_chosen_logps = policy_model.get_sequence_log_probs(chosen_ids, prompt_len)
    pi_rejected_logps = policy_model.get_sequence_log_probs(rejected_ids, prompt_len)

    # Get log probabilities from reference (frozen)
    with torch.no_grad():
        ref_chosen_logps = ref_model.get_sequence_log_probs(chosen_ids, prompt_len)
        ref_rejected_logps = ref_model.get_sequence_log_probs(rejected_ids, prompt_len)

    # Log ratios
    chosen_log_ratios = pi_chosen_logps - ref_chosen_logps
    rejected_log_ratios = pi_rejected_logps - ref_rejected_logps

    # DPO loss
    logits = beta * (chosen_log_ratios - rejected_log_ratios)
    loss = -F.logsigmoid(logits).mean()

    # Metrics
    chosen_rewards = beta * chosen_log_ratios.detach()
    rejected_rewards = beta * rejected_log_ratios.detach()
    reward_margin = (chosen_rewards - rejected_rewards).mean().item()
    accuracy = (chosen_rewards > rejected_rewards).float().mean().item()

    return loss, {
        "loss": loss.item(),
        "reward_margin": reward_margin,
        "accuracy": accuracy,
        "chosen_reward": chosen_rewards.mean().item(),
        "rejected_reward": rejected_rewards.mean().item(),
    }


# ============================================================================
# Part 5: Training Loop
# ============================================================================

def train_dpo():
    """Train a model with DPO."""
    print("\n" + "=" * 70)
    print("PART 2: DPO TRAINING")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")

    # Create policy and reference models
    policy = SmallLM(vocab_size=200).to(device)
    ref_model = copy.deepcopy(policy)
    for param in ref_model.parameters():
        param.requires_grad = False

    dataset = DPODataset(num_examples=800)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_data, val_data = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True,
                              collate_fn=dpo_collate)
    val_loader = DataLoader(val_data, batch_size=32, collate_fn=dpo_collate)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=5e-5)

    beta = 0.1
    num_epochs = 15
    print(f"Beta: {beta}")
    print(f"Training examples: {train_size}")
    print(f"Epochs: {num_epochs}\n")

    loss_history = []

    for epoch in range(num_epochs):
        policy.train()
        epoch_loss = 0
        epoch_acc = 0
        num_batches = 0

        for batch in train_loader:
            chosen_ids = batch["chosen_ids"].to(device)
            rejected_ids = batch["rejected_ids"].to(device)
            prompt_len = batch["prompt_len"]

            loss, metrics = dpo_loss(policy, ref_model, chosen_ids, rejected_ids,
                                     prompt_len, beta=beta)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            epoch_loss += metrics["loss"]
            epoch_acc += metrics["accuracy"]
            num_batches += 1

        # Validate
        policy.eval()
        val_loss = 0
        val_acc = 0
        val_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                chosen_ids = batch["chosen_ids"].to(device)
                rejected_ids = batch["rejected_ids"].to(device)
                prompt_len = batch["prompt_len"]

                loss, metrics = dpo_loss(policy, ref_model, chosen_ids, rejected_ids,
                                         prompt_len, beta=beta)
                val_loss += metrics["loss"]
                val_acc += metrics["accuracy"]
                val_batches += 1

        avg_train_loss = epoch_loss / num_batches
        avg_train_acc = epoch_acc / num_batches * 100
        avg_val_loss = val_loss / val_batches
        avg_val_acc = val_acc / val_batches * 100

        loss_history.append({
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "train_acc": avg_train_acc,
            "val_acc": avg_val_acc,
        })

        if (epoch + 1) % 3 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:2d}: "
                  f"Train Loss={avg_train_loss:.4f} Acc={avg_train_acc:.1f}% | "
                  f"Val Loss={avg_val_loss:.4f} Acc={avg_val_acc:.1f}%")

    return policy, ref_model, device, loss_history


# ============================================================================
# Part 6: Loss Curve
# ============================================================================

def show_loss_curve(history):
    """Display the training loss curve as ASCII art."""
    print("\n" + "=" * 70)
    print("PART 3: LOSS CURVE")
    print("=" * 70)

    print("\nTraining Loss over Epochs:")
    losses = [h["train_loss"] for h in history]
    max_loss = max(losses)
    min_loss = min(losses)
    range_loss = max_loss - min_loss if max_loss > min_loss else 1.0

    width = 40
    for i, loss in enumerate(losses):
        normalized = int((loss - min_loss) / range_loss * width)
        bar = "#" * normalized
        print(f"  Epoch {i+1:2d} | {bar:<{width}} | {loss:.4f}")

    print()
    print("Preference Accuracy (should increase toward 100%):")
    accuracies = [h["val_acc"] for h in history]
    for i, acc in enumerate(accuracies):
        bar_len = int(acc / 100 * width)
        bar = "#" * bar_len
        print(f"  Epoch {i+1:2d} | {bar:<{width}} | {acc:.1f}%")


# ============================================================================
# Part 7: Before vs After Comparison
# ============================================================================

def compare_before_after(policy, ref_model, device):
    """Show how model responses change after DPO training."""
    print("\n" + "=" * 70)
    print("PART 4: BEFORE vs AFTER DPO")
    print("=" * 70)

    prompt = torch.randint(1, 30, (1, 8)).to(device)
    print(f"\nPrompt tokens: {prompt[0].tolist()}")

    print("\n--- Reference Model (before DPO) ---")
    for i in range(3):
        gen = ref_model.generate(prompt, max_new_tokens=12)
        response = gen[0, 8:].tolist()
        good = sum(1 for t in response if 1 <= t <= 60)
        bad = sum(1 for t in response if 140 <= t <= 199)
        print(f"  Response {i+1}: {response}")
        print(f"    Good tokens: {good}, Bad tokens: {bad}")

    print("\n--- DPO-Trained Model (after DPO) ---")
    for i in range(3):
        gen = policy.generate(prompt, max_new_tokens=12)
        response = gen[0, 8:].tolist()
        good = sum(1 for t in response if 1 <= t <= 60)
        bad = sum(1 for t in response if 140 <= t <= 199)
        print(f"  Response {i+1}: {response}")
        print(f"    Good tokens: {good}, Bad tokens: {bad}")

    print("\nAfter DPO, the model should generate more 'good' tokens (1-60)")
    print("and fewer 'bad' tokens (140-199).")


# ============================================================================
# Part 8: Beta Parameter Comparison
# ============================================================================

def compare_betas():
    """Show how different beta values affect DPO training."""
    print("\n" + "=" * 70)
    print("PART 5: BETA PARAMETER COMPARISON")
    print("=" * 70)

    print("\nBeta controls how far the model can deviate from the reference.")
    print("Training 5 epochs with different beta values...\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = DPODataset(num_examples=400)
    loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=dpo_collate)

    results = {}

    for beta in [0.01, 0.1, 0.5]:
        policy = SmallLM(vocab_size=200).to(device)
        ref_model = copy.deepcopy(policy)
        for p in ref_model.parameters():
            p.requires_grad = False

        optimizer = torch.optim.AdamW(policy.parameters(), lr=5e-5)

        final_metrics = None
        for epoch in range(5):
            policy.train()
            for batch in loader:
                chosen_ids = batch["chosen_ids"].to(device)
                rejected_ids = batch["rejected_ids"].to(device)
                prompt_len = batch["prompt_len"]

                loss, metrics = dpo_loss(policy, ref_model, chosen_ids, rejected_ids,
                                         prompt_len, beta=beta)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                final_metrics = metrics

        results[beta] = final_metrics

    print(f"{'Beta':<8} {'Loss':<10} {'Accuracy':<12} {'Chosen R':<12} {'Rejected R':<12} {'Margin':<10}")
    print("-" * 65)
    for beta, m in results.items():
        print(f"{beta:<8.2f} {m['loss']:<10.4f} {m['accuracy']*100:<12.1f} "
              f"{m['chosen_reward']:<12.4f} {m['rejected_reward']:<12.4f} "
              f"{m['reward_margin']:<10.4f}")

    print("""
  - Small beta (0.01): Large reward margin, but model may diverge too far
  - Medium beta (0.1): Balanced -- standard choice
  - Large beta (0.5): Small margin, conservative. Model stays close to reference
""")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("DPO (DIRECT PREFERENCE OPTIMIZATION) TRAINING")
    print("=" * 70)
    print("Training a model with DPO -- simpler alternative to RLHF.\n")

    # Part 1: Math
    demonstrate_dpo_loss()

    # Part 2-3: Train and show loss curve
    policy, ref_model, device, loss_history = train_dpo()
    show_loss_curve(loss_history)

    # Part 4: Before/After
    compare_before_after(policy, ref_model, device)

    # Part 5: Beta comparison
    compare_betas()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. DPO skips the reward model entirely -- trains directly on preferences.
2. The loss uses log-probability ratios between policy and reference model.
3. Beta controls deviation from reference (like KL coefficient in RLHF).
4. DPO is more stable and simpler to implement than RLHF with PPO.
5. Modern alignment pipelines predominantly use DPO or its variants.
""")
