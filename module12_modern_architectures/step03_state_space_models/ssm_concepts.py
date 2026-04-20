"""
Module 12, Step 03: State Space Models
========================================

Implement a simple SSM layer from scratch and compare
computation time against attention at different sequence lengths.

Demonstrates:
1. SSM recurrence (sequential processing)
2. Parallel training via convolution view
3. O(n) vs O(n^2) scaling comparison

Requirements: torch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


print("=" * 70)
print("BUILDING A STATE SPACE MODEL LAYER FROM SCRATCH")
print("=" * 70)


class SimpleSSM(nn.Module):
    """
    A simplified State Space Model layer.

    The SSM processes a sequence by maintaining a hidden state:
        h[k] = A_bar * h[k-1] + B_bar * x[k]
        y[k] = C * h[k]

    This operates independently per channel (like depthwise conv).
    """
    def __init__(self, d_model: int, state_dim: int = 16,
                 dt_min: float = 0.001, dt_max: float = 0.1):
        super().__init__()

        self.d_model = d_model
        self.state_dim = state_dim

        # A: state transition (diagonal, initialized for stability)
        self.log_A = nn.Parameter(
            torch.log(torch.linspace(1, state_dim, state_dim).repeat(d_model, 1))
        )

        # B: input projection
        self.B = nn.Parameter(torch.randn(d_model, state_dim) * 0.01)

        # C: output projection
        self.C = nn.Parameter(torch.randn(d_model, state_dim) * 0.01)

        # D: skip connection
        self.D = nn.Parameter(torch.ones(d_model))

        # dt: discretization step size
        self.log_dt = nn.Parameter(
            torch.rand(d_model) * (torch.log(torch.tensor(dt_max))
            - torch.log(torch.tensor(dt_min)))
            + torch.log(torch.tensor(dt_min))
        )

    def discretize(self):
        """Convert continuous-time params to discrete-time."""
        dt = self.log_dt.exp()
        A = -self.log_A.exp()

        # Zero-order hold discretization
        A_bar = torch.exp(A * dt.unsqueeze(-1))
        B_bar = (A_bar - 1.0) / A * self.B

        return A_bar, B_bar

    def forward_recurrent(self, x):
        """
        Sequential processing - O(n) time, O(1) memory per step.
        Used at inference time.
        """
        batch_size, seq_len, d_model = x.shape
        A_bar, B_bar = self.discretize()

        h = torch.zeros(batch_size, d_model, self.state_dim, device=x.device)
        outputs = []

        for k in range(seq_len):
            x_k = x[:, k, :]
            # State update: h[k] = A_bar * h[k-1] + B_bar * x[k]
            h = A_bar.unsqueeze(0) * h + B_bar.unsqueeze(0) * x_k.unsqueeze(-1)
            # Output: y[k] = C * h[k] + D * x[k]
            y_k = (self.C.unsqueeze(0) * h).sum(dim=-1) + self.D * x_k
            outputs.append(y_k)

        return torch.stack(outputs, dim=1)

    def forward_conv(self, x):
        """
        Parallel (convolution) processing - O(n log n) via FFT.
        Used during training for parallelism.
        """
        batch_size, seq_len, d_model = x.shape
        A_bar, B_bar = self.discretize()

        # Build convolution kernel: K[k] = C * A_bar^k * B_bar
        powers = torch.arange(seq_len, device=x.device).float()
        A_powers = A_bar.unsqueeze(-1) ** powers.unsqueeze(0).unsqueeze(0)
        kernel = (self.C.unsqueeze(-1) * A_powers * B_bar.unsqueeze(-1)).sum(dim=1)

        # Causal convolution via FFT
        fft_size = 2 * seq_len
        x_t = x.permute(0, 2, 1)
        x_fft = torch.fft.rfft(x_t, n=fft_size, dim=-1)
        k_fft = torch.fft.rfft(kernel, n=fft_size, dim=-1)
        y_fft = x_fft * k_fft.unsqueeze(0)
        y_conv = torch.fft.irfft(y_fft, n=fft_size, dim=-1)[..., :seq_len]

        # Add skip connection
        y = y_conv + self.D.unsqueeze(0).unsqueeze(-1) * x_t
        return y.permute(0, 2, 1)

    def forward(self, x):
        if self.training:
            return self.forward_conv(x)
        else:
            return self.forward_recurrent(x)


# ─────────────────────────────────────────────────────────────────────
# Compare SSM recurrent vs convolution modes
# ─────────────────────────────────────────────────────────────────────

print("\n--- SSM: Recurrent vs Convolution Mode ---\n")

D_MODEL = 64
STATE_DIM = 16

ssm = SimpleSSM(D_MODEL, STATE_DIM).to(device)
x = torch.randn(4, 128, D_MODEL, device=device)

ssm.eval()  # use recurrent mode
with torch.no_grad():
    y_recurrent = ssm.forward_recurrent(x)
    y_conv = ssm.forward_conv(x)

diff = (y_recurrent - y_conv).abs().mean().item()
print(f"  Recurrent output shape: {y_recurrent.shape}")
print(f"  Convolution output shape: {y_conv.shape}")
print(f"  Mean absolute difference: {diff:.6f}")
print(f"  (Small difference expected due to floating point)\n")


# ─────────────────────────────────────────────────────────────────────
# Standard Attention for comparison
# ─────────────────────────────────────────────────────────────────────

class SimpleAttention(nn.Module):
    """Standard self-attention for comparison."""
    def __init__(self, d_model: int, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)

    def forward(self, x):
        seq_len = x.size(1)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
        out, _ = self.attn(x, x, x, attn_mask=mask)
        return out


# ─────────────────────────────────────────────────────────────────────
# Timing Comparison
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("TIMING: SSM vs Attention at Different Sequence Lengths")
print("=" * 70)

SEQ_LENGTHS = [128, 256, 512, 1024, 2048, 4096]
BATCH = 2
D = 64
NUM_RUNS = 5

ssm_model = SimpleSSM(D, state_dim=16).to(device)
attn_model = SimpleAttention(D, num_heads=4).to(device)

print(f"\n{'Seq Len':>8} {'SSM (ms)':>12} {'Attn (ms)':>12} {'Speedup':>10} {'Winner':>10}")
print("-" * 55)

timing_data = []

for seq_len in SEQ_LENGTHS:
    x = torch.randn(BATCH, seq_len, D, device=device)

    # Time SSM (convolution mode for training)
    ssm_model.train()
    with torch.no_grad():
        _ = ssm_model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    ssm_times = []
    for _ in range(NUM_RUNS):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = ssm_model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ssm_times.append((time.perf_counter() - t0) * 1000)
    ssm_ms = sum(ssm_times) / len(ssm_times)

    # Time Attention
    attn_model.eval()
    with torch.no_grad():
        _ = attn_model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    attn_times = []
    for _ in range(NUM_RUNS):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = attn_model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        attn_times.append((time.perf_counter() - t0) * 1000)
    attn_ms = sum(attn_times) / len(attn_times)

    speedup = attn_ms / ssm_ms if ssm_ms > 0 else 0
    winner = "SSM" if ssm_ms < attn_ms else "Attn"
    print(f"{seq_len:>8} {ssm_ms:>11.2f} {attn_ms:>11.2f} {speedup:>9.2f}x {winner:>10}")
    timing_data.append((seq_len, ssm_ms, attn_ms))

# ASCII chart
print(f"\n  SSM (=) vs Attention (#):")
max_time = max(max(s, a) for _, s, a in timing_data)
for seq_len, ssm_ms, attn_ms in timing_data:
    ssm_bar = "=" * max(1, int(ssm_ms / max_time * 40))
    attn_bar = "#" * max(1, int(attn_ms / max_time * 40))
    print(f"  {seq_len:>5} SSM  |{ssm_bar:<40}| {ssm_ms:.1f}ms")
    print(f"  {' ':>5} Attn |{attn_bar:<40}| {attn_ms:.1f}ms")
    print()


# ─────────────────────────────────────────────────────────────────────
# Train SSM on sequence classification
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("TRAINING: SSM on Sequence Classification")
print("=" * 70)

torch.manual_seed(42)

def generate_data(n=500, seq=64, d=32):
    """3 patterns: rising, falling, oscillating."""
    X, y = [], []
    for _ in range(n):
        label = torch.randint(0, 3, (1,)).item()
        t = torch.linspace(0, 1, seq)
        if label == 0:
            sig = t.unsqueeze(-1).expand(-1, d) + torch.randn(seq, d) * 0.1
        elif label == 1:
            sig = (1-t).unsqueeze(-1).expand(-1, d) + torch.randn(seq, d) * 0.1
        else:
            sig = torch.sin(t*6).unsqueeze(-1).expand(-1, d) + torch.randn(seq, d) * 0.1
        X.append(sig)
        y.append(label)
    return torch.stack(X), torch.tensor(y)

X_tr, y_tr = generate_data(400, 64, 32)
X_te, y_te = generate_data(100, 64, 32)
X_tr, y_tr = X_tr.to(device), y_tr.to(device)
X_te, y_te = X_te.to(device), y_te.to(device)


class SSMClassifier(nn.Module):
    def __init__(self, d_model, num_classes):
        super().__init__()
        self.ssm = SimpleSSM(d_model, state_dim=16)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        h = self.ssm(x)
        h = self.pool(h.permute(0, 2, 1)).squeeze(-1)
        return self.head(h)


clf = SSMClassifier(32, 3).to(device)
opt = torch.optim.Adam(clf.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

print(f"\nTraining SSM classifier...")
for epoch in range(30):
    clf.train()
    logits = clf(X_tr)
    loss = loss_fn(logits, y_tr)
    opt.zero_grad()
    loss.backward()
    opt.step()

    if (epoch + 1) % 10 == 0:
        clf.eval()
        with torch.no_grad():
            acc = (clf(X_te).argmax(-1) == y_te).float().mean().item()
        print(f"  Epoch {epoch+1:>3}: loss={loss.item():.4f}, test_acc={acc:.4f}")


print(f"""

{'=' * 70}
SUMMARY: State Space Models
{'=' * 70}

WHAT WE BUILT:
  - Complete SSM layer with discrete state transitions
  - Recurrent mode (inference, O(n)) and convolution mode (training, O(n log n))
  - Timing comparison against standard attention

THE SSM RECURRENCE:
  h[k] = A_bar * h[k-1] + B_bar * x[k]   (update state)
  y[k] = C * h[k] + D * x[k]              (produce output)

SCALING:
  SSM:       O(n)   -- linear in sequence length
  Attention: O(n^2) -- quadratic in sequence length

THE EVOLUTION:
  S4 (2022)      -> Fixed parameters, parallel training
  Mamba (2023)   -> Input-dependent (selective) parameters
  Mamba-2 (2024) -> Simplified, duality with attention
  Hybrids        -> Best of SSM + attention in one model

NEXT: Vision Transformers -- applying transformers to images.
""")
