"""
Module 12, Step 02: Mixture of Experts from Scratch
=====================================================

Build a simple MoE layer in PyTorch:
- 4 expert FFN networks
- Gating/router network (top-2 selection)
- Load balancing loss
- Train on a task and visualize expert specialization

Requirements: torch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ─────────────────────────────────────────────────────────────────────
# Step 1: Build the MoE Layer
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("BUILDING A MIXTURE OF EXPERTS LAYER FROM SCRATCH")
print("=" * 70)


class ExpertFFN(nn.Module):
    """
    A single expert: a standard Feed-Forward Network.
    In a real MoE transformer, each expert is a full FFN block
    with up-projection, activation, and down-projection.
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.up = nn.Linear(input_dim, hidden_dim)
        self.down = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.SiLU()  # Same as Llama, Mixtral

    def forward(self, x):
        return self.down(self.activation(self.up(x)))


class MoELayer(nn.Module):
    """
    Mixture of Experts layer with top-K routing.

    Architecture:
        Input -> Router -> Select top-K experts -> Weighted combination -> Output

    The router is a simple linear layer that produces a probability
    distribution over experts for each token.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_experts: int = 4,
        top_k: int = 2,
        load_balance_weight: float = 0.01,
    ):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k
        self.load_balance_weight = load_balance_weight

        # Create the expert networks
        self.experts = nn.ModuleList([
            ExpertFFN(input_dim, hidden_dim, output_dim)
            for _ in range(num_experts)
        ])

        # The router/gate: maps each token to expert scores
        self.router = nn.Linear(input_dim, num_experts, bias=False)

        # Track routing statistics
        self.routing_counts = torch.zeros(num_experts)

    def forward(self, x):
        """
        Args:
            x: (batch_size, input_dim) or (batch_size, seq_len, input_dim)

        Returns:
            output: same shape as x (with output_dim instead of input_dim)
            aux_loss: load balancing loss
        """
        original_shape = x.shape
        if x.dim() == 3:
            batch_size, seq_len, dim = x.shape
            x = x.view(-1, dim)  # Flatten to (batch * seq, dim)
        else:
            batch_size = x.shape[0]

        num_tokens = x.shape[0]

        # Step 1: ROUTING - compute gate scores for each token
        gate_logits = self.router(x)  # (num_tokens, num_experts)
        gate_probs = F.softmax(gate_logits, dim=-1)  # Probability distribution

        # Step 2: TOP-K SELECTION - pick the best K experts per token
        top_k_probs, top_k_indices = torch.topk(gate_probs, self.top_k, dim=-1)

        # Normalize the top-K probabilities to sum to 1
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)

        # Step 3: EXPERT COMPUTATION - run selected experts
        output = torch.zeros(num_tokens, self.experts[0].down.out_features, device=x.device)

        for expert_idx in range(self.num_experts):
            # Find which tokens selected this expert
            expert_mask = (top_k_indices == expert_idx).any(dim=-1)  # (num_tokens,)

            if not expert_mask.any():
                continue

            # Get the tokens that need this expert
            expert_input = x[expert_mask]

            # Run the expert
            expert_output = self.experts[expert_idx](expert_input)

            # Get the gate weight for this expert for selected tokens
            positions = (top_k_indices[expert_mask] == expert_idx)
            weights = (top_k_probs[expert_mask] * positions.float()).sum(dim=-1, keepdim=True)

            # Weighted addition
            output[expert_mask] += weights * expert_output

        # Step 4: LOAD BALANCING LOSS
        # Encourages all experts to be used roughly equally
        tokens_per_expert = torch.zeros(self.num_experts, device=x.device)
        for i in range(self.num_experts):
            tokens_per_expert[i] = (top_k_indices == i).float().sum()
        f = tokens_per_expert / (num_tokens * self.top_k)
        P = gate_probs.mean(dim=0)
        aux_loss = self.num_experts * (f * P).sum() * self.load_balance_weight

        # Update routing statistics
        with torch.no_grad():
            self.routing_counts += tokens_per_expert.cpu()

        # Reshape output if needed
        if len(original_shape) == 3:
            output = output.view(batch_size, seq_len, -1)

        return output, aux_loss


# ─────────────────────────────────────────────────────────────────────
# Step 2: Demonstrate routing behavior
# ─────────────────────────────────────────────────────────────────────

print("\n--- Demonstrating Expert Routing ---\n")

INPUT_DIM = 64
HIDDEN_DIM = 128
OUTPUT_DIM = 64
NUM_EXPERTS = 4
TOP_K = 2

moe = MoELayer(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, NUM_EXPERTS, TOP_K).to(device)

torch.manual_seed(42)
batch_size = 8

# Different input patterns to show routing
input_types = {
    "Type A (code-like)": torch.randn(batch_size, INPUT_DIM, device=device) + torch.tensor([1.0] * 32 + [0.0] * 32, device=device),
    "Type B (text-like)": torch.randn(batch_size, INPUT_DIM, device=device) + torch.tensor([0.0] * 32 + [1.0] * 32, device=device),
    "Type C (math-like)": torch.randn(batch_size, INPUT_DIM, device=device) + torch.tensor([1.0] * 16 + [0.0] * 16 + [1.0] * 16 + [0.0] * 16, device=device),
    "Type D (mixed)":     torch.randn(batch_size, INPUT_DIM, device=device) * 0.5,
}

print(f"MoE Configuration:")
print(f"  Input dim: {INPUT_DIM}, Hidden dim: {HIDDEN_DIM}")
print(f"  Experts: {NUM_EXPERTS}, Top-K: {TOP_K}")
print(f"  Total params: {sum(p.numel() for p in moe.parameters()):,}")
active_per_token = sum(p.numel() for p in moe.experts[0].parameters()) * TOP_K + sum(p.numel() for p in moe.router.parameters())
print(f"  Active params per token: ~{active_per_token:,}")
print()

for type_name, x in input_types.items():
    with torch.no_grad():
        gate_logits = moe.router(x)
        gate_probs = F.softmax(gate_logits, dim=-1)
        top_k_probs, top_k_indices = torch.topk(gate_probs, TOP_K, dim=-1)

    print(f"  {type_name}:")
    for token_idx in range(min(4, batch_size)):
        experts = top_k_indices[token_idx].cpu().tolist()
        probs = top_k_probs[token_idx].cpu().tolist()
        expert_str = ", ".join(f"E{e}({p:.2f})" for e, p in zip(experts, probs))
        print(f"    Token {token_idx}: -> {expert_str}")
    print()


# ─────────────────────────────────────────────────────────────────────
# Step 3: Train MoE vs Dense on classification
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("TRAINING: MoE vs Dense on a Classification Task")
print("=" * 70)

# Synthetic dataset: 4 classes with distinct patterns
torch.manual_seed(42)
NUM_CLASSES = 4
SAMPLES_PER_CLASS = 200
TOTAL = NUM_CLASSES * SAMPLES_PER_CLASS

data_list = []
label_list = []
for class_idx in range(NUM_CLASSES):
    center = torch.zeros(INPUT_DIM)
    center[class_idx * 16:(class_idx + 1) * 16] = 2.0
    samples = torch.randn(SAMPLES_PER_CLASS, INPUT_DIM) * 0.5 + center
    data_list.append(samples)
    label_list.append(torch.full((SAMPLES_PER_CLASS,), class_idx, dtype=torch.long))

X = torch.cat(data_list).to(device)
y = torch.cat(label_list).to(device)
perm = torch.randperm(TOTAL)
X, y = X[perm], y[perm]

split = int(0.8 * TOTAL)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"\nDataset: {TOTAL} samples, {NUM_CLASSES} classes, Train: {split}, Test: {TOTAL-split}")


class MoEClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.moe = MoELayer(INPUT_DIM, HIDDEN_DIM, INPUT_DIM, NUM_EXPERTS, TOP_K)
        self.classifier = nn.Linear(INPUT_DIM, NUM_CLASSES)

    def forward(self, x):
        features, aux_loss = self.moe(x)
        logits = self.classifier(features)
        return logits, aux_loss


class DenseClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM * TOP_K),
            nn.SiLU(),
            nn.Linear(HIDDEN_DIM * TOP_K, INPUT_DIM),
        )
        self.classifier = nn.Linear(INPUT_DIM, NUM_CLASSES)

    def forward(self, x):
        features = self.ffn(x)
        logits = self.classifier(features)
        return logits


def train_model(model_obj, X_tr, y_tr, X_te, y_te, epochs=50, lr=0.001, is_moe=False):
    optimizer = torch.optim.Adam(model_obj.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "test_acc": []}

    for epoch in range(epochs):
        model_obj.train()
        if is_moe:
            logits, aux_loss = model_obj(X_tr)
            loss = criterion(logits, y_tr) + aux_loss
        else:
            logits = model_obj(X_tr)
            loss = criterion(logits, y_tr)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model_obj.eval()
        with torch.no_grad():
            if is_moe:
                test_logits, _ = model_obj(X_te)
            else:
                test_logits = model_obj(X_te)
            preds = test_logits.argmax(dim=-1)
            acc = (preds == y_te).float().mean().item()

        history["train_loss"].append(loss.item())
        history["test_acc"].append(acc)

        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1:>3}: loss={loss.item():.4f}, test_acc={acc:.4f}")

    return history


print(f"\n--- Training MoE Classifier ---")
moe_model = MoEClassifier().to(device)
moe_params = sum(p.numel() for p in moe_model.parameters())
print(f"  Total parameters: {moe_params:,}")
moe_history = train_model(moe_model, X_train, y_train, X_test, y_test, is_moe=True)

print(f"\n--- Training Dense Classifier ---")
dense_model = DenseClassifier().to(device)
dense_params = sum(p.numel() for p in dense_model.parameters())
print(f"  Total parameters: {dense_params:,}")
dense_history = train_model(dense_model, X_train, y_train, X_test, y_test, is_moe=False)


# ─────────────────────────────────────────────────────────────────────
# Step 4: Analyze expert specialization
# ─────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 70}")
print("EXPERT SPECIALIZATION ANALYSIS")
print("=" * 70)

moe_model.eval()
with torch.no_grad():
    gate_logits = moe_model.moe.router(X_test)
    gate_probs = F.softmax(gate_logits, dim=-1)
    top_k_probs, top_k_indices = torch.topk(gate_probs, TOP_K, dim=-1)

    print(f"\nExpert selection frequency by class:")
    print(f"{'Class':<10}", end="")
    for e in range(NUM_EXPERTS):
        print(f"{'Expert '+str(e):>12}", end="")
    print()
    print("-" * (10 + 12 * NUM_EXPERTS))

    for class_idx in range(NUM_CLASSES):
        mask = y_test == class_idx
        class_indices = top_k_indices[mask]

        counts = torch.zeros(NUM_EXPERTS)
        for e in range(NUM_EXPERTS):
            counts[e] = (class_indices == e).float().sum()
        total_c = counts.sum()
        fractions = counts / total_c

        print(f"Class {class_idx:<4}", end="")
        for e in range(NUM_EXPERTS):
            bar = "#" * int(fractions[e] * 20)
            print(f"  {fractions[e]:.2f} {bar:<7}", end="")
        print()


# ─────────────────────────────────────────────────────────────────────
# Final comparison
# ─────────────────────────────────────────────────────────────────────

moe_acc = moe_history["test_acc"][-1]
dense_acc = dense_history["test_acc"][-1]

print(f"""

{'=' * 70}
FINAL COMPARISON: MoE vs Dense
{'=' * 70}

  Model          Total Params    Final Accuracy
  -----------------------------------------------
  MoE (4 experts)  {moe_params:>10,}     {moe_acc:>10.4f}
  Dense            {dense_params:>10,}     {dense_acc:>10.4f}

  MoE has more total parameters (all experts stored)
  but only activates {TOP_K} of {NUM_EXPERTS} experts per token.

KEY OBSERVATIONS:
  1. MoE achieves competitive accuracy with conditional computation
  2. Different classes route to different experts (specialization!)
  3. Load balancing loss prevents expert collapse
  4. Total params determine memory, active params determine speed

IN REAL MoE MODELS (Mixtral 8x7B):
  - 8 experts, top-2 active = 47B total, ~13B active
  - Matches Llama-2-70B quality at Llama-2-13B speed
  - Experts naturally specialize in different content types

NEXT STEP: In step03, we explore State Space Models -
linear-time alternatives to attention for long sequences.
""")

# Show routing counts
print(f"  Overall routing statistics:")
counts = moe_model.moe.routing_counts
total_r = counts.sum()
for i in range(NUM_EXPERTS):
    pct = counts[i] / total_r * 100
    bar = "#" * int(pct)
    print(f"    Expert {i}: {pct:>5.1f}% {bar}")
