"""
Reward Model Demo
==================
Build a simple reward model from scratch: take a pre-trained model backbone,
add a scalar head, train on preference pairs, and score responses.

Uses a small model to keep things fast and educational.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import random
import math

# ============================================================================
# Part 1: The Bradley-Terry Model (Math)
# ============================================================================

def demonstrate_bradley_terry():
    """
    Show how the Bradley-Terry model converts reward scores to preferences.

    P(chosen > rejected) = sigmoid(r_chosen - r_rejected)
    Loss = -log(sigmoid(r_chosen - r_rejected))
    """
    print("=" * 70)
    print("PART 1: BRADLEY-TERRY MODEL")
    print("=" * 70)

    print("\nThe Bradley-Terry model converts pairwise preferences into scores.")
    print("P(A > B) = sigmoid(r(A) - r(B)) = 1 / (1 + exp(-(r(A) - r(B))))")
    print()

    # Show examples with different score gaps
    examples = [
        (3.0, 1.0, "Clear winner"),
        (2.0, 1.8, "Close call"),
        (1.0, 1.0, "Tied"),
        (0.5, 2.0, "Wrong order (chosen scored lower)"),
        (5.0, -2.0, "Huge gap"),
    ]

    print(f"{'r_chosen':<12} {'r_rejected':<12} {'P(chosen>rej)':<15} {'Loss':<12} {'Notes'}")
    print("-" * 75)

    for r_chosen, r_rejected, notes in examples:
        diff = r_chosen - r_rejected
        prob = 1.0 / (1.0 + math.exp(-diff))
        loss = -math.log(prob)
        print(f"{r_chosen:<12.1f} {r_rejected:<12.1f} {prob:<15.4f} {loss:<12.4f} {notes}")

    print("\nKey observations:")
    print("  - When r_chosen > r_rejected: P > 0.5, loss is small")
    print("  - When r_chosen = r_rejected: P = 0.5, loss = 0.693 (= -log(0.5))")
    print("  - When r_chosen < r_rejected: P < 0.5, loss is large (penalized!)")
    print("  - Larger gaps = more confident, lower loss")
    print()

    # Show with PyTorch
    print("--- PyTorch Implementation ---")
    r_c = torch.tensor([3.0, 2.0, 1.0, 0.5, 5.0])
    r_r = torch.tensor([1.0, 1.8, 1.0, 2.0, -2.0])

    # Loss = -log(sigmoid(r_chosen - r_rejected))
    loss = -F.logsigmoid(r_c - r_r)
    print(f"Losses: {loss.tolist()}")
    print(f"Mean loss: {loss.mean().item():.4f}")


# ============================================================================
# Part 2: Reward Model Architecture
# ============================================================================

class SimpleRewardModel(nn.Module):
    """
    A reward model that scores text quality.

    Architecture:
      text -> embedding -> transformer layers -> last token hidden state -> linear -> scalar

    For education, we build a small model from scratch instead of using
    a pre-trained LM backbone. In practice, you'd start from a pre-trained
    model like Llama or GPT.
    """

    def __init__(self, vocab_size=1000, d_model=128, n_heads=4, n_layers=2,
                 max_seq_len=128):
        super().__init__()

        self.d_model = d_model

        # Token and position embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # The reward head: projects hidden state to a single scalar
        # This is the KEY difference from a language model
        self.reward_head = nn.Linear(d_model, 1)

        # Layer norm before the reward head
        self.ln = nn.LayerNorm(d_model)

    def forward(self, input_ids, attention_mask=None):
        """
        Forward pass: embed tokens, run through transformer, output scalar reward.

        Args:
            input_ids: [batch_size, seq_len] token IDs
            attention_mask: [batch_size, seq_len] 1 for real tokens, 0 for padding

        Returns:
            rewards: [batch_size] scalar reward scores
        """
        batch_size, seq_len = input_ids.shape

        # Embeddings
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)

        # Transformer
        if attention_mask is not None:
            # Convert to the format TransformerEncoder expects
            # (True = ignore, opposite of HF convention)
            src_key_padding_mask = (attention_mask == 0)
        else:
            src_key_padding_mask = None

        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        # Take the last non-padding token's hidden state
        if attention_mask is not None:
            # Find the index of the last real token for each item in batch
            seq_lengths = attention_mask.sum(dim=1) - 1  # [batch_size]
            last_hidden = x[torch.arange(batch_size), seq_lengths]
        else:
            # No mask: use the last token
            last_hidden = x[:, -1, :]

        # Layer norm + reward head
        last_hidden = self.ln(last_hidden)
        rewards = self.reward_head(last_hidden).squeeze(-1)  # [batch_size]

        return rewards


def demonstrate_architecture():
    """Show the reward model architecture and forward pass."""
    print("\n" + "=" * 70)
    print("PART 2: REWARD MODEL ARCHITECTURE")
    print("=" * 70)

    model = SimpleRewardModel(vocab_size=1000, d_model=128, n_heads=4, n_layers=2)

    print("\nModel architecture:")
    print(model)
    print()

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    head_params = sum(p.numel() for p in model.reward_head.parameters())
    print(f"Total parameters: {total_params:,}")
    print(f"Reward head parameters: {head_params:,}")
    print(f"Backbone parameters: {total_params - head_params:,}")
    print(f"Reward head is {head_params/total_params*100:.2f}% of total")
    print()

    # Forward pass demo
    print("--- Forward Pass Demo ---")
    input_ids = torch.randint(0, 1000, (2, 20))  # batch of 2, length 20
    attention_mask = torch.ones(2, 20)
    attention_mask[1, 15:] = 0  # Second example is shorter

    rewards = model(input_ids, attention_mask)
    print(f"Input shape: {input_ids.shape}")
    print(f"Output rewards: {rewards.tolist()}")
    print(f"Output shape: {rewards.shape}")
    print("Each input gets ONE scalar reward score.")


# ============================================================================
# Part 3: Preference Dataset
# ============================================================================

class PreferenceDataset(Dataset):
    """
    Dataset of (chosen, rejected) pairs.

    In a real scenario, these would be human-labeled preferences.
    Here we create synthetic data with clear quality signals:
    - "Chosen" responses are longer, more informative, and on-topic
    - "Rejected" responses are short, vague, or off-topic
    """

    def __init__(self, num_examples=500, vocab_size=1000, max_len=50,
                 prompt_len=10):
        self.examples = []
        self.vocab_size = vocab_size

        for _ in range(num_examples):
            # Create a "prompt" (random tokens representing a question)
            prompt = torch.randint(1, vocab_size // 10, (prompt_len,))

            # "Chosen" response: related tokens (low IDs = "good vocabulary")
            # and longer
            chosen_len = random.randint(20, max_len)
            chosen = torch.randint(1, vocab_size // 3, (chosen_len,))

            # "Rejected" response: unrelated tokens (high IDs = "bad vocabulary")
            # and shorter
            rejected_len = random.randint(5, max_len // 2)
            rejected = torch.randint(vocab_size // 2, vocab_size, (rejected_len,))

            # Concatenate prompt + response
            chosen_full = torch.cat([prompt, chosen])
            rejected_full = torch.cat([prompt, rejected])

            self.examples.append((chosen_full, rejected_full))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def collate_fn(batch):
    """Pad sequences to the same length within a batch."""
    chosen_list, rejected_list = zip(*batch)

    # Find max length
    max_len = max(
        max(c.shape[0] for c in chosen_list),
        max(r.shape[0] for r in rejected_list)
    )

    # Pad and create masks
    chosen_ids = torch.zeros(len(batch), max_len, dtype=torch.long)
    chosen_mask = torch.zeros(len(batch), max_len, dtype=torch.long)
    rejected_ids = torch.zeros(len(batch), max_len, dtype=torch.long)
    rejected_mask = torch.zeros(len(batch), max_len, dtype=torch.long)

    for i, (c, r) in enumerate(batch):
        chosen_ids[i, :c.shape[0]] = c
        chosen_mask[i, :c.shape[0]] = 1
        rejected_ids[i, :r.shape[0]] = r
        rejected_mask[i, :r.shape[0]] = 1

    return chosen_ids, chosen_mask, rejected_ids, rejected_mask


# ============================================================================
# Part 4: Training Loop
# ============================================================================

def train_reward_model():
    """Train the reward model on preference pairs."""
    print("\n" + "=" * 70)
    print("PART 3: TRAINING THE REWARD MODEL")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")

    # Create model and data
    model = SimpleRewardModel(vocab_size=1000, d_model=128, n_heads=4, n_layers=2)
    model = model.to(device)

    dataset = PreferenceDataset(num_examples=1000)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True,
                              collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=32, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    print(f"Training examples: {train_size}")
    print(f"Validation examples: {val_size}")
    print(f"Training for 10 epochs...\n")

    # Training loop
    for epoch in range(10):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for chosen_ids, chosen_mask, rejected_ids, rejected_mask in train_loader:
            chosen_ids = chosen_ids.to(device)
            chosen_mask = chosen_mask.to(device)
            rejected_ids = rejected_ids.to(device)
            rejected_mask = rejected_mask.to(device)

            # Get reward scores for both chosen and rejected
            r_chosen = model(chosen_ids, chosen_mask)
            r_rejected = model(rejected_ids, rejected_mask)

            # Bradley-Terry loss: -log(sigmoid(r_chosen - r_rejected))
            loss = -F.logsigmoid(r_chosen - r_rejected).mean()

            # Track accuracy (how often chosen scores higher)
            correct += (r_chosen > r_rejected).sum().item()
            total += chosen_ids.shape[0]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0

        with torch.no_grad():
            for chosen_ids, chosen_mask, rejected_ids, rejected_mask in val_loader:
                chosen_ids = chosen_ids.to(device)
                chosen_mask = chosen_mask.to(device)
                rejected_ids = rejected_ids.to(device)
                rejected_mask = rejected_mask.to(device)

                r_chosen = model(chosen_ids, chosen_mask)
                r_rejected = model(rejected_ids, rejected_mask)

                loss = -F.logsigmoid(r_chosen - r_rejected).mean()
                val_loss += loss.item()
                val_correct += (r_chosen > r_rejected).sum().item()
                val_total += chosen_ids.shape[0]

        train_acc = correct / total * 100
        val_acc = val_correct / val_total * 100
        avg_train_loss = total_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        print(f"Epoch {epoch+1:2d}: "
              f"Train Loss={avg_train_loss:.4f}, Train Acc={train_acc:.1f}% | "
              f"Val Loss={avg_val_loss:.4f}, Val Acc={val_acc:.1f}%")

    return model, device


# ============================================================================
# Part 5: Scoring Responses
# ============================================================================

def score_responses(model, device):
    """Use the trained reward model to score and rank responses."""
    print("\n" + "=" * 70)
    print("PART 4: SCORING AND RANKING RESPONSES")
    print("=" * 70)

    model.eval()

    # Create test examples with varying quality
    # "Good" responses use low-ID tokens (model learned these = chosen)
    # "Bad" responses use high-ID tokens (model learned these = rejected)
    test_cases = [
        ("Long, good vocab (should score high)",
         torch.randint(1, 200, (45,))),
        ("Medium, good vocab",
         torch.randint(1, 200, (25,))),
        ("Short, good vocab",
         torch.randint(1, 200, (10,))),
        ("Long, bad vocab (should score low)",
         torch.randint(600, 999, (45,))),
        ("Short, bad vocab",
         torch.randint(600, 999, (10,))),
        ("Mixed vocab, medium length",
         torch.randint(1, 999, (25,))),
    ]

    print("\nScoring test responses:")
    print(f"{'Description':<45} {'Score':>8}")
    print("-" * 55)

    scores = []
    with torch.no_grad():
        for desc, tokens in test_cases:
            input_ids = tokens.unsqueeze(0).to(device)
            score = model(input_ids).item()
            scores.append((desc, score))

    # Sort by score (highest first)
    scores.sort(key=lambda x: x[1], reverse=True)

    for desc, score in scores:
        bar = "+" * max(0, int((score + 3) * 5))  # Visual bar
        print(f"{desc:<45} {score:>8.4f}  {bar}")

    print("\nThe reward model has learned to prefer responses with 'good vocabulary'")
    print("(low token IDs in our synthetic setup) and longer responses.")
    print("In a real system, it would learn from actual human preferences.")


# ============================================================================
# Part 6: Reward Hacking Demonstration
# ============================================================================

def demonstrate_reward_hacking():
    """Show conceptually how reward hacking works."""
    print("\n" + "=" * 70)
    print("PART 5: REWARD HACKING (CONCEPTUAL)")
    print("=" * 70)

    print("""
Reward hacking happens when the model exploits weaknesses in the reward model.

Example scenarios:

1. LENGTH HACK
   Reward model: longer = better (accidentally)
   Model learns to pad responses with filler:
   "The answer is 4. To elaborate further on this
    important and fascinating topic, one must
    consider the many implications and nuances..."

2. SYCOPHANCY HACK
   Reward model: polite = better (accidentally)
   Model learns excessive flattery:
   "What an excellent and insightful question!
    You clearly have a deep understanding of..."

3. CONFIDENCE HACK
   Reward model: confident = better (accidentally)
   Model learns to never express uncertainty:
   "I can definitively say that [wrong answer]"
   instead of "I'm not sure, but..."

Mitigations:
  - KL penalty: keep the model close to its pre-training distribution
  - Diverse reward models: use multiple RMs and aggregate scores
  - Reward model ensembles: reduce any single RM's biases
  - Regular checking: look for known hacking patterns
  - Constitutional AI: use principles-based self-critique (Step 06)
""")

    # Quantitative example
    print("--- Reward Score Inflation Example ---")
    print()
    print("Epoch | Reward Score | Response Quality | What's Happening")
    print("-" * 70)
    examples = [
        (0, 0.5, "OK", "Starting point: reasonable responses"),
        (100, 1.2, "Good", "Genuine improvement in quality"),
        (500, 2.5, "Very Good", "Learning helpful patterns"),
        (1000, 4.0, "Good-ish", "Starting to game the reward model"),
        (2000, 8.0, "Medium", "Verbose padding, sycophantic"),
        (5000, 15.0, "Poor", "Full reward hacking: meaningless filler"),
    ]

    for epoch, score, quality, desc in examples:
        print(f"{epoch:>5d} | {score:>12.1f} | {quality:<16} | {desc}")

    print()
    print("Notice: reward score goes UP while actual quality goes DOWN.")
    print("This is why RLHF uses a KL penalty to prevent over-optimization.")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("REWARD MODEL DEMO")
    print("=" * 70)
    print("Building a reward model that scores response quality.\n")

    # Part 1: Math behind it
    demonstrate_bradley_terry()

    # Part 2: Architecture
    demonstrate_architecture()

    # Part 3-4: Train and score
    model, device = train_reward_model()
    score_responses(model, device)

    # Part 5: Reward hacking
    demonstrate_reward_hacking()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. Reward models score responses: higher = more aligned with human preferences.
2. Trained on preference pairs using Bradley-Terry loss.
3. Architecture: LM backbone + linear head -> scalar score.
4. Reward hacking is a real risk: models exploit RM weaknesses.
5. In RLHF, the reward model guides policy optimization (next step).
""")
