"""
Module 12, Step 04: Vision Transformer from Scratch
=====================================================

Build a complete Vision Transformer (ViT) in PyTorch:
- Patch embedding via convolution
- Learnable position embeddings
- CLS token for classification
- Transformer encoder blocks (attention + FFN)
- Train on synthetic image classification
- Visualize attention patterns

Requirements: torch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import math

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# ─────────────────────────────────────────────────────────────────────
# Step 1: Patch Embedding
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("BUILDING A VISION TRANSFORMER FROM SCRATCH")
print("=" * 70)


class PatchEmbedding(nn.Module):
    """
    Split an image into patches and project each to an embedding.

    A 224x224 image with patch_size=16 produces 14x14 = 196 patches.
    Each patch (16x16x3 = 768 values) is linearly projected to embed_dim.

    Implementation: a single Conv2d with kernel_size=stride=patch_size.
    This is mathematically equivalent to flatten + linear, but faster.
    """
    def __init__(self, img_size: int = 64, patch_size: int = 8,
                 in_channels: int = 3, embed_dim: int = 128):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        # Conv2d does patch extraction + linear projection in one step
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        """
        Args: x of shape (batch, channels, height, width)
        Returns: patch embeddings of shape (batch, num_patches, embed_dim)
        """
        # x: (B, C, H, W) -> (B, embed_dim, H/P, W/P)
        x = self.proj(x)
        # Flatten spatial dims and transpose
        # (B, embed_dim, grid, grid) -> (B, num_patches, embed_dim)
        x = x.flatten(2).transpose(1, 2)
        return x


# ─────────────────────────────────────────────────────────────────────
# Step 2: Transformer Encoder Block
# ─────────────────────────────────────────────────────────────────────

class MultiHeadSelfAttention(nn.Module):
    """
    Standard multi-head self-attention.
    Each head computes attention independently, then results are concatenated.
    """
    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

        # Store attention weights for visualization
        self.attn_weights = None

    def forward(self, x):
        B, N, D = x.shape

        # Compute Q, K, V in one projection
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        self.attn_weights = attn.detach()
        attn = self.dropout(attn)

        # Combine heads
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class FeedForward(nn.Module):
    """FFN block: Linear -> GELU -> Linear, with expansion ratio."""
    def __init__(self, embed_dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    """
    Single transformer encoder block:
    LayerNorm -> Attention -> Residual -> LayerNorm -> FFN -> Residual
    """
    def __init__(self, embed_dim: int, num_heads: int = 4,
                 mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim, mlp_ratio, dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# ─────────────────────────────────────────────────────────────────────
# Step 3: Complete Vision Transformer
# ─────────────────────────────────────────────────────────────────────

class VisionTransformer(nn.Module):
    """
    Complete Vision Transformer for image classification.

    Architecture:
      Image -> PatchEmbedding -> [CLS] + patches + pos_embed
            -> TransformerBlocks -> CLS token -> Classification Head
    """
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Patch embedding
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        # CLS token: a learnable vector prepended to the patch sequence
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        # Position embeddings: one for CLS + one per patch
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + num_patches, embed_dim) * 0.02)

        # Transformer encoder
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # Classification head
        self.head = nn.Linear(embed_dim, num_classes)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        B = x.shape[0]

        # Step 1: Patch embedding
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)

        # Step 2: Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, 1+num_patches, embed_dim)

        # Step 3: Add position embeddings
        x = x + self.pos_embed

        # Step 4: Transformer encoder blocks
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        # Step 5: Take CLS token output and classify
        cls_output = x[:, 0]  # (B, embed_dim)
        return self.head(cls_output)


# ─────────────────────────────────────────────────────────────────────
# Demonstrate the architecture
# ─────────────────────────────────────────────────────────────────────

print("\n--- ViT Architecture ---\n")

IMG_SIZE = 64
PATCH_SIZE = 8
IN_CHANNELS = 3
NUM_CLASSES = 5
EMBED_DIM = 128
DEPTH = 4
NUM_HEADS = 4

vit = VisionTransformer(
    img_size=IMG_SIZE,
    patch_size=PATCH_SIZE,
    in_channels=IN_CHANNELS,
    num_classes=NUM_CLASSES,
    embed_dim=EMBED_DIM,
    depth=DEPTH,
    num_heads=NUM_HEADS,
).to(device)

num_patches = (IMG_SIZE // PATCH_SIZE) ** 2
total_params = sum(p.numel() for p in vit.parameters())

print(f"  Image size: {IMG_SIZE}x{IMG_SIZE}x{IN_CHANNELS}")
print(f"  Patch size: {PATCH_SIZE}x{PATCH_SIZE}")
print(f"  Number of patches: {num_patches} ({IMG_SIZE//PATCH_SIZE}x{IMG_SIZE//PATCH_SIZE} grid)")
print(f"  Sequence length: {num_patches + 1} (patches + CLS token)")
print(f"  Embedding dim: {EMBED_DIM}")
print(f"  Transformer depth: {DEPTH} layers")
print(f"  Attention heads: {NUM_HEADS}")
print(f"  Total parameters: {total_params:,}")
print()

# Forward pass demonstration
dummy_img = torch.randn(2, IN_CHANNELS, IMG_SIZE, IMG_SIZE, device=device)
with torch.no_grad():
    logits = vit(dummy_img)
print(f"  Input shape:  {dummy_img.shape}  (batch, channels, H, W)")
print(f"  Output shape: {logits.shape}  (batch, num_classes)")


# ─────────────────────────────────────────────────────────────────────
# Step 4: Patch embedding visualization
# ─────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 70}")
print("PATCH EMBEDDING: How Images Become Sequences")
print("=" * 70)

print(f"\n  Step-by-step for a {IMG_SIZE}x{IMG_SIZE} image with patch_size={PATCH_SIZE}:")
print(f"  1. Split into {IMG_SIZE//PATCH_SIZE}x{IMG_SIZE//PATCH_SIZE} = {num_patches} patches")
print(f"  2. Each patch: {PATCH_SIZE}x{PATCH_SIZE}x{IN_CHANNELS} = {PATCH_SIZE*PATCH_SIZE*IN_CHANNELS} values")
print(f"  3. Project each patch: {PATCH_SIZE*PATCH_SIZE*IN_CHANNELS} -> {EMBED_DIM}")
print(f"  4. Prepend CLS token: {num_patches} -> {num_patches + 1} tokens")
print(f"  5. Add position embeddings: {num_patches + 1} vectors of dim {EMBED_DIM}")

# Show what patches look like
test_img = torch.randn(1, IN_CHANNELS, IMG_SIZE, IMG_SIZE, device=device)
with torch.no_grad():
    patches = vit.patch_embed(test_img)
print(f"\n  Raw image shape:    {test_img.shape}")
print(f"  After patching:     {patches.shape}  ({patches.shape[1]} patches of dim {patches.shape[2]})")

# Show position embedding structure
pos = vit.pos_embed.detach().squeeze(0)
# Compute cosine similarity between position embeddings
pos_norm = F.normalize(pos, dim=-1)
sim = (pos_norm @ pos_norm.T)

print(f"\n  Position embedding matrix shape: {vit.pos_embed.shape}")
print(f"  Cosine similarity range: [{sim.min().item():.3f}, {sim.max().item():.3f}]")


# ─────────────────────────────────────────────────────────────────────
# Step 5: Build a simple CNN for comparison
# ─────────────────────────────────────────────────────────────────────

class SimpleCNN(nn.Module):
    """A simple CNN classifier for comparison with ViT."""
    def __init__(self, in_channels=3, num_classes=5, img_size=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ─────────────────────────────────────────────────────────────────────
# Step 6: Train ViT vs CNN on synthetic data
# ─────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 70}")
print("TRAINING: ViT vs CNN on Synthetic Image Classification")
print("=" * 70)

torch.manual_seed(42)

def generate_image_data(n_samples, img_size=64, num_classes=5):
    """
    Generate synthetic images with distinct patterns per class.
    Class 0: Horizontal stripes
    Class 1: Vertical stripes
    Class 2: Diagonal pattern
    Class 3: Circular pattern
    Class 4: Checkerboard pattern
    """
    images = []
    labels = []

    for _ in range(n_samples):
        label = torch.randint(0, num_classes, (1,)).item()
        img = torch.randn(3, img_size, img_size) * 0.1  # Base noise

        y_coords = torch.arange(img_size).float().unsqueeze(1).expand(img_size, img_size) / img_size
        x_coords = torch.arange(img_size).float().unsqueeze(0).expand(img_size, img_size) / img_size

        if label == 0:  # Horizontal stripes
            pattern = torch.sin(y_coords * 8 * math.pi)
            img[0] += pattern
            img[1] += pattern * 0.5
        elif label == 1:  # Vertical stripes
            pattern = torch.sin(x_coords * 8 * math.pi)
            img[1] += pattern
            img[2] += pattern * 0.5
        elif label == 2:  # Diagonal
            pattern = torch.sin((x_coords + y_coords) * 6 * math.pi)
            img[2] += pattern
            img[0] += pattern * 0.5
        elif label == 3:  # Circular
            cx, cy = 0.5, 0.5
            dist = torch.sqrt((x_coords - cx)**2 + (y_coords - cy)**2)
            pattern = torch.sin(dist * 12 * math.pi)
            img[0] += pattern
            img[2] += pattern
        else:  # Checkerboard
            pattern = torch.sin(x_coords * 6 * math.pi) * torch.sin(y_coords * 6 * math.pi)
            img[1] += pattern
            img[0] += pattern * 0.3

        images.append(img)
        labels.append(label)

    return torch.stack(images), torch.tensor(labels)


# Generate data
N_TRAIN, N_TEST = 800, 200
X_train, y_train = generate_image_data(N_TRAIN, IMG_SIZE, NUM_CLASSES)
X_test, y_test = generate_image_data(N_TEST, IMG_SIZE, NUM_CLASSES)
X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

print(f"\n  Dataset: {N_TRAIN} train, {N_TEST} test")
print(f"  Image shape: {X_train.shape[1:]} ({IMG_SIZE}x{IMG_SIZE}, {IN_CHANNELS} channels)")
print(f"  Classes: {NUM_CLASSES} (stripes-H, stripes-V, diagonal, circular, checkerboard)")

# Count per class
for c in range(NUM_CLASSES):
    n_tr = (y_train == c).sum().item()
    n_te = (y_test == c).sum().item()
    names = ["H-stripes", "V-stripes", "Diagonal", "Circular", "Checker"]
    print(f"    Class {c} ({names[c]:<10}): train={n_tr}, test={n_te}")


def train_model(model, X_tr, y_tr, X_te, y_te, epochs=40, lr=0.001, batch_size=64):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = {"loss": [], "acc": []}

    n_batches = (len(X_tr) + batch_size - 1) // batch_size

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        perm = torch.randperm(len(X_tr), device=device)

        for b in range(n_batches):
            idx = perm[b*batch_size:(b+1)*batch_size]
            logits = model(X_tr[idx])
            loss = criterion(logits, y_tr[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        # Switch to inference mode for testing
        model.train(False)
        with torch.no_grad():
            test_logits = model(X_te)
            acc = (test_logits.argmax(-1) == y_te).float().mean().item()

        history["loss"].append(epoch_loss / n_batches)
        history["acc"].append(acc)

        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1:>3}: loss={epoch_loss/n_batches:.4f}, test_acc={acc:.4f}")

    return history


# Train ViT
print(f"\n--- Training Vision Transformer ---")
vit_model = VisionTransformer(
    IMG_SIZE, PATCH_SIZE, IN_CHANNELS, NUM_CLASSES,
    embed_dim=128, depth=4, num_heads=4, dropout=0.1,
).to(device)
vit_params = sum(p.numel() for p in vit_model.parameters())
print(f"  Parameters: {vit_params:,}")
vit_history = train_model(vit_model, X_train, y_train, X_test, y_test)

# Train CNN
print(f"\n--- Training CNN ---")
cnn_model = SimpleCNN(IN_CHANNELS, NUM_CLASSES, IMG_SIZE).to(device)
cnn_params = sum(p.numel() for p in cnn_model.parameters())
print(f"  Parameters: {cnn_params:,}")
cnn_history = train_model(cnn_model, X_train, y_train, X_test, y_test)


# ─────────────────────────────────────────────────────────────────────
# Step 7: Attention visualization
# ─────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 70}")
print("ATTENTION VISUALIZATION: What Does the ViT Look At?")
print("=" * 70)

vit_model.train(False)
test_img = X_test[:1]  # single image

with torch.no_grad():
    _ = vit_model(test_img)

# Extract attention weights from each layer
print(f"\n  Attention weights from {DEPTH} transformer layers:")
print(f"  (CLS token's attention over {num_patches} patches)\n")

grid_size = IMG_SIZE // PATCH_SIZE

for layer_idx, block in enumerate(vit_model.blocks):
    attn_weights = block.attn.attn_weights  # (1, heads, seq, seq)
    # CLS token (position 0) attention over patches (positions 1:)
    cls_attn = attn_weights[0, :, 0, 1:]  # (heads, num_patches)
    avg_attn = cls_attn.mean(dim=0)  # Average over heads
    attn_grid = avg_attn.reshape(grid_size, grid_size).cpu()

    # Normalize for display
    attn_min = attn_grid.min()
    attn_max = attn_grid.max()
    attn_norm = (attn_grid - attn_min) / (attn_max - attn_min + 1e-8)

    # ASCII visualization
    chars = " .:-=+*#@"
    print(f"  Layer {layer_idx + 1} (CLS attention map, averaged over {NUM_HEADS} heads):")
    for row in range(grid_size):
        line = "    "
        for col in range(grid_size):
            idx = int(attn_norm[row, col].item() * (len(chars) - 1))
            line += chars[idx] * 2
        print(line)
    print()


# ─────────────────────────────────────────────────────────────────────
# Step 8: Inference speed comparison
# ─────────────────────────────────────────────────────────────────────

print(f"{'=' * 70}")
print("SPEED: ViT vs CNN Inference Time")
print("=" * 70)

BATCH_SIZES = [1, 8, 32, 64]
NUM_RUNS = 10

print(f"\n  {'Batch':>6} {'ViT (ms)':>12} {'CNN (ms)':>12} {'Ratio':>10}")
print(f"  {'-' * 44}")

vit_model.train(False)
cnn_model.train(False)

for bs in BATCH_SIZES:
    imgs = torch.randn(bs, IN_CHANNELS, IMG_SIZE, IMG_SIZE, device=device)

    # Warmup
    with torch.no_grad():
        _ = vit_model(imgs)
        _ = cnn_model(imgs)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Time ViT
    vit_times = []
    for _ in range(NUM_RUNS):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = vit_model(imgs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        vit_times.append((time.perf_counter() - t0) * 1000)
    vit_ms = sum(vit_times) / len(vit_times)

    # Time CNN
    cnn_times = []
    for _ in range(NUM_RUNS):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = cnn_model(imgs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        cnn_times.append((time.perf_counter() - t0) * 1000)
    cnn_ms = sum(cnn_times) / len(cnn_times)

    ratio = vit_ms / cnn_ms if cnn_ms > 0 else 0
    print(f"  {bs:>6} {vit_ms:>11.2f} {cnn_ms:>11.2f} {ratio:>9.2f}x")


# ─────────────────────────────────────────────────────────────────────
# Final comparison and summary
# ─────────────────────────────────────────────────────────────────────

vit_acc = vit_history["acc"][-1]
cnn_acc = cnn_history["acc"][-1]

print(f"""

{'=' * 70}
FINAL COMPARISON: ViT vs CNN
{'=' * 70}

  Model          Parameters      Final Accuracy
  ─────────────────────────────────────────────
  ViT (ours)     {vit_params:>10,}      {vit_acc:>10.4f}
  CNN (simple)   {cnn_params:>10,}      {cnn_acc:>10.4f}

ARCHITECTURE RECAP:
  1. Patch Embedding: Image ({IMG_SIZE}x{IMG_SIZE}) -> {num_patches} patches of dim {EMBED_DIM}
  2. CLS Token: Prepended learnable token for classification
  3. Position Embeddings: Encode spatial location of each patch
  4. Transformer: {DEPTH} layers of self-attention + FFN
  5. Classification: CLS token output -> linear head -> classes

KEY INSIGHT:
  The ViT processes images EXACTLY like a language model
  processes text: a sequence of embeddings + attention.
  This is why the same transformer architecture works for
  both modalities.

VIT IN PRACTICE:
  - ViT-Base (86M params) achieves ~85% on ImageNet
  - DINOv2 provides excellent general vision features
  - CLIP aligns vision + language for multimodal models
  - Most modern VLMs use a ViT as their vision backbone

NEXT: Multimodal models -- combining vision and language.
""")

# Show training curves (ASCII)
print("  Training curves (test accuracy):")
print(f"  {'Epoch':>6}  {'ViT':>8}  {'CNN':>8}")
print(f"  {'-' * 24}")
for i in range(0, len(vit_history["acc"]), 5):
    print(f"  {i+1:>6}  {vit_history['acc'][i]:>7.4f}  {cnn_history['acc'][i]:>7.4f}")
