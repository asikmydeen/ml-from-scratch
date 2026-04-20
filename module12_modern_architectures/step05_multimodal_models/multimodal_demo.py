"""
Module 12, Step 05: Multimodal Models
=======================================

Demonstrate multimodal architecture concepts:
- Vision encoder (simplified ViT)
- Projection layer (linear vs MLP)
- Language decoder processing visual + text tokens
- Image captioning and visual QA simulation
- Feature alignment analysis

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
# Step 1: Vision Encoder (simplified ViT)
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("BUILDING A MULTIMODAL ARCHITECTURE FROM SCRATCH")
print("=" * 70)


class SimpleViTEncoder(nn.Module):
    """
    Simplified Vision Transformer encoder.
    Produces a sequence of visual features from an image.
    In real VLMs, this would be CLIP or SigLIP.
    """
    def __init__(self, img_size=64, patch_size=8, in_channels=3,
                 embed_dim=256, depth=3, num_heads=4):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.embed_dim = embed_dim

        # Patch embedding
        self.patch_proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.num_patches, embed_dim) * 0.02
        )

        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, images):
        """
        Args: images (B, C, H, W)
        Returns: visual features (B, num_patches, embed_dim)
        """
        # Extract and embed patches
        x = self.patch_proj(images)  # (B, embed_dim, grid, grid)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)

        # Add position embeddings
        x = x + self.pos_embed

        # Transformer encoding
        x = self.encoder(x)
        return self.norm(x)


# ─────────────────────────────────────────────────────────────────────
# Step 2: Projection Layers (bridge vision -> language)
# ─────────────────────────────────────────────────────────────────────

class LinearProjection(nn.Module):
    """
    Simple linear projection from vision to language space.
    Used in early LLaVA. Fast but limited expressiveness.
    """
    def __init__(self, vision_dim, language_dim):
        super().__init__()
        self.proj = nn.Linear(vision_dim, language_dim)

    def forward(self, x):
        return self.proj(x)


class MLPProjection(nn.Module):
    """
    2-layer MLP projection from vision to language space.
    Used in LLaVA-1.5. Better alignment than linear.
    """
    def __init__(self, vision_dim, language_dim):
        super().__init__()
        self.fc1 = nn.Linear(vision_dim, language_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(language_dim, language_dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class CrossAttentionProjection(nn.Module):
    """
    Cross-attention projection: language queries attend to vision features.
    Used in Flamingo and some Qwen-VL variants. More expressive but slower.
    """
    def __init__(self, vision_dim, language_dim, num_queries=32, num_heads=4):
        super().__init__()
        self.num_queries = num_queries
        self.queries = nn.Parameter(torch.randn(1, num_queries, language_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=language_dim,
            num_heads=num_heads,
            kdim=vision_dim,
            vdim=vision_dim,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(language_dim)

    def forward(self, vision_features):
        B = vision_features.shape[0]
        queries = self.queries.expand(B, -1, -1)
        out, _ = self.cross_attn(queries, vision_features, vision_features)
        return self.norm(out)


# ─────────────────────────────────────────────────────────────────────
# Step 3: Language Decoder (simplified)
# ─────────────────────────────────────────────────────────────────────

class SimpleLanguageDecoder(nn.Module):
    """
    Simplified language decoder.
    Processes a sequence of visual + text tokens and predicts next tokens.
    In real VLMs, this is Llama, Gemma, Phi, etc.
    """
    def __init__(self, vocab_size=1000, embed_dim=256, depth=3,
                 num_heads=4, max_seq_len=256):
        super().__init__()
        self.embed_dim = embed_dim
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(max_seq_len, embed_dim)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, visual_tokens, text_token_ids):
        """
        Args:
            visual_tokens: (B, n_visual, embed_dim) - from projection
            text_token_ids: (B, n_text) - token IDs
        Returns:
            logits: (B, n_text, vocab_size)
        """
        B, n_text = text_token_ids.shape

        # Embed text tokens
        positions = torch.arange(n_text, device=text_token_ids.device)
        text_embeds = self.token_embed(text_token_ids) + self.pos_embed(positions)

        # Create causal mask for text tokens
        causal_mask = torch.triu(
            torch.ones(n_text, n_text, device=text_token_ids.device),
            diagonal=1
        ).bool()

        # Decode: text tokens attend to visual tokens via cross-attention
        output = self.decoder(
            text_embeds,
            visual_tokens,
            tgt_mask=causal_mask,
        )
        output = self.norm(output)
        return self.head(output)


# ─────────────────────────────────────────────────────────────────────
# Step 4: Complete Vision-Language Model
# ─────────────────────────────────────────────────────────────────────

class SimpleVLM(nn.Module):
    """
    Complete Vision-Language Model combining:
    1. Vision encoder (ViT)
    2. Projection layer (Linear or MLP)
    3. Language decoder

    This mirrors the architecture of LLaVA, PaliGemma, etc.
    """
    def __init__(self, vision_encoder, projector, language_decoder):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.projector = projector
        self.language_decoder = language_decoder

    def forward(self, images, text_token_ids):
        # Step 1: Encode image
        visual_features = self.vision_encoder(images)

        # Step 2: Project to language space
        visual_tokens = self.projector(visual_features)

        # Step 3: Decode with visual context
        logits = self.language_decoder(visual_tokens, text_token_ids)
        return logits

    def get_visual_features(self, images):
        """Get visual features after projection (for analysis)."""
        with torch.no_grad():
            raw = self.vision_encoder(images)
            projected = self.projector(raw)
        return raw, projected


# ─────────────────────────────────────────────────────────────────────
# Build and demonstrate the VLM
# ─────────────────────────────────────────────────────────────────────

print("\n--- Building Vision-Language Model ---\n")

IMG_SIZE = 64
PATCH_SIZE = 8
VISION_DIM = 256
LANGUAGE_DIM = 256
VOCAB_SIZE = 500
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2

# Build components
vision_enc = SimpleViTEncoder(
    img_size=IMG_SIZE, patch_size=PATCH_SIZE,
    embed_dim=VISION_DIM, depth=3, num_heads=4
).to(device)

mlp_proj = MLPProjection(VISION_DIM, LANGUAGE_DIM).to(device)

lang_dec = SimpleLanguageDecoder(
    vocab_size=VOCAB_SIZE, embed_dim=LANGUAGE_DIM,
    depth=3, num_heads=4
).to(device)

vlm = SimpleVLM(vision_enc, mlp_proj, lang_dec).to(device)

# Count parameters
vision_params = sum(p.numel() for p in vision_enc.parameters())
proj_params = sum(p.numel() for p in mlp_proj.parameters())
lang_params = sum(p.numel() for p in lang_dec.parameters())
total_params = sum(p.numel() for p in vlm.parameters())

print(f"  Architecture:")
print(f"    Vision Encoder: {vision_params:>10,} params (ViT, {VISION_DIM}d)")
print(f"    Projector:      {proj_params:>10,} params (MLP, {VISION_DIM}d -> {LANGUAGE_DIM}d)")
print(f"    Language Decoder:{lang_params:>10,} params (Transformer, {LANGUAGE_DIM}d)")
print(f"    Total:          {total_params:>10,} params")
print(f"\n  Visual tokens per image: {NUM_PATCHES}")
print(f"  (In LLaVA, this would be 256-576 tokens per image)")

# Forward pass demo
dummy_imgs = torch.randn(2, 3, IMG_SIZE, IMG_SIZE, device=device)
dummy_text = torch.randint(0, VOCAB_SIZE, (2, 20), device=device)

with torch.no_grad():
    logits = vlm(dummy_imgs, dummy_text)

print(f"\n  Forward pass:")
print(f"    Image input:  {dummy_imgs.shape}  (batch, channels, H, W)")
print(f"    Text input:   {dummy_text.shape}  (batch, seq_len)")
print(f"    Output:       {logits.shape}  (batch, seq_len, vocab_size)")


# ─────────────────────────────────────────────────────────────────────
# Step 5: Compare projection strategies
# ─────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 70}")
print("PROJECTION COMPARISON: Linear vs MLP vs Cross-Attention")
print("=" * 70)

# Create all three projection types
linear_proj = LinearProjection(VISION_DIM, LANGUAGE_DIM).to(device)
mlp_proj_2 = MLPProjection(VISION_DIM, LANGUAGE_DIM).to(device)
cross_proj = CrossAttentionProjection(VISION_DIM, LANGUAGE_DIM, num_queries=32).to(device)

projectors = {
    "Linear": linear_proj,
    "MLP (2-layer)": mlp_proj_2,
    "Cross-Attention": cross_proj,
}

test_images = torch.randn(4, 3, IMG_SIZE, IMG_SIZE, device=device)

print(f"\n  {'Projector':<20} {'Params':>10} {'Output Shape':>18} {'Time (ms)':>12}")
print(f"  {'-' * 62}")

with torch.no_grad():
    visual_feats = vision_enc(test_images)

for name, proj in projectors.items():
    params = sum(p.numel() for p in proj.parameters())

    # Warmup
    with torch.no_grad():
        _ = proj(visual_feats)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Time
    times = []
    for _ in range(20):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = proj(visual_feats)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    avg_ms = sum(times) / len(times)
    shape_str = str(tuple(out.shape))
    print(f"  {name:<20} {params:>10,} {shape_str:>18} {avg_ms:>11.3f}")

print(f"""
  Notes:
  - Linear: Fastest, simplest. Used in LLaVA v1.
  - MLP: Better feature transformation. Used in LLaVA-1.5+.
  - Cross-Attention: Most expressive, compresses visual tokens.
    Output has {cross_proj.num_queries} tokens (vs {NUM_PATCHES} from linear/MLP).
""")


# ─────────────────────────────────────────────────────────────────────
# Step 6: Feature alignment analysis
# ─────────────────────────────────────────────────────────────────────

print(f"{'=' * 70}")
print("FEATURE ALIGNMENT: Before and After Projection")
print("=" * 70)

torch.manual_seed(42)

# Generate images with known patterns
def make_pattern_images(pattern_type, n=8):
    """Generate images with recognizable patterns."""
    imgs = []
    for _ in range(n):
        img = torch.randn(3, IMG_SIZE, IMG_SIZE) * 0.05
        y = torch.arange(IMG_SIZE).float().unsqueeze(1).expand(IMG_SIZE, IMG_SIZE) / IMG_SIZE
        x = torch.arange(IMG_SIZE).float().unsqueeze(0).expand(IMG_SIZE, IMG_SIZE) / IMG_SIZE

        if pattern_type == "bright":
            img += 1.5
        elif pattern_type == "dark":
            img -= 1.5
        elif pattern_type == "striped":
            img[0] += torch.sin(y * 10 * math.pi)
        elif pattern_type == "dotted":
            img[1] += torch.sin(x * 10 * math.pi) * torch.sin(y * 10 * math.pi)
        imgs.append(img)
    return torch.stack(imgs).to(device)


patterns = {
    "Bright": make_pattern_images("bright"),
    "Dark": make_pattern_images("dark"),
    "Striped": make_pattern_images("striped"),
    "Dotted": make_pattern_images("dotted"),
}

print(f"\n  Analyzing feature similarity across 4 image patterns:")
print(f"  (Cosine similarity between mean features of each pattern class)\n")

# Get features before and after projection
raw_means = {}
proj_means = {}

vision_enc.train(False)
mlp_proj.train(False)

with torch.no_grad():
    for name, imgs in patterns.items():
        raw = vision_enc(imgs)  # (B, patches, dim)
        projected = mlp_proj(raw)

        # Mean-pool over patches and batch
        raw_means[name] = F.normalize(raw.mean(dim=(0, 1)), dim=0)
        proj_means[name] = F.normalize(projected.mean(dim=(0, 1)), dim=0)

# Similarity matrices
pattern_names = list(patterns.keys())

print(f"  RAW vision features (before projection):")
print(f"  {'':>10}", end="")
for n in pattern_names:
    print(f"  {n:>8}", end="")
print()
for i, ni in enumerate(pattern_names):
    print(f"  {ni:>10}", end="")
    for j, nj in enumerate(pattern_names):
        sim = F.cosine_similarity(raw_means[ni].unsqueeze(0), raw_means[nj].unsqueeze(0)).item()
        print(f"  {sim:>7.3f}", end="")
    print()

print(f"\n  PROJECTED features (after MLP projection):")
print(f"  {'':>10}", end="")
for n in pattern_names:
    print(f"  {n:>8}", end="")
print()
for i, ni in enumerate(pattern_names):
    print(f"  {ni:>10}", end="")
    for j, nj in enumerate(pattern_names):
        sim = F.cosine_similarity(proj_means[ni].unsqueeze(0), proj_means[nj].unsqueeze(0)).item()
        print(f"  {sim:>7.3f}", end="")
    print()


# ─────────────────────────────────────────────────────────────────────
# Step 7: Train on a simple captioning task
# ─────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 70}")
print("TRAINING: Simple Image-Caption Matching Task")
print("=" * 70)

torch.manual_seed(42)

# Create a simple vocabulary
# Tokens: 0=PAD, 1=BOS, 2=EOS, 3=bright, 4=dark, 5=striped, 6=dotted,
#          7=image, 8=is, 9=this, 10=a, 11=pattern
SIMPLE_VOCAB = {
    0: "<pad>", 1: "<bos>", 2: "<eos>",
    3: "bright", 4: "dark", 5: "striped", 6: "dotted",
    7: "image", 8: "is", 9: "this", 10: "a", 11: "pattern"
}
VOCAB_MAP = {v: k for k, v in SIMPLE_VOCAB.items()}

# Create training data: images paired with captions
# Caption format: <bos> this is a [PATTERN] pattern <eos>
def create_caption(pattern_name):
    """Create token IDs for a caption."""
    pattern_token = VOCAB_MAP[pattern_name.lower()]
    # <bos> this is a [pattern] pattern <eos> <pad> ...
    tokens = [1, 9, 8, 10, pattern_token, 11, 2]
    # Pad to length 10
    while len(tokens) < 10:
        tokens.append(0)
    return tokens

N_PER_CLASS = 50
train_images = []
train_captions = []
train_labels = []

for pname, pattern_key in [("Bright", "bright"), ("Dark", "dark"),
                            ("Striped", "striped"), ("Dotted", "dotted")]:
    imgs = make_pattern_images(pattern_key, N_PER_CLASS)
    caption = create_caption(pname)
    for i in range(N_PER_CLASS):
        train_images.append(imgs[i])
        train_captions.append(caption)
        train_labels.append(pname)

train_images = torch.stack(train_images).to(device)
train_captions = torch.tensor(train_captions, device=device)

print(f"\n  Training data: {len(train_images)} image-caption pairs")
print(f"  4 classes: Bright, Dark, Striped, Dotted")
print(f"  Caption example: '<bos> this is a bright pattern <eos>'")

# Build a small VLM for this task
small_vision = SimpleViTEncoder(
    img_size=IMG_SIZE, patch_size=PATCH_SIZE,
    embed_dim=128, depth=2, num_heads=4
).to(device)

small_proj = MLPProjection(128, 128).to(device)

small_lang = SimpleLanguageDecoder(
    vocab_size=len(SIMPLE_VOCAB), embed_dim=128,
    depth=2, num_heads=4, max_seq_len=20
).to(device)

small_vlm = SimpleVLM(small_vision, small_proj, small_lang).to(device)

optimizer = torch.optim.Adam(small_vlm.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore PAD tokens

print(f"\n  Training VLM ({sum(p.numel() for p in small_vlm.parameters()):,} params)...")

EPOCHS = 30
BATCH_SIZE = 32
n_batches = (len(train_images) + BATCH_SIZE - 1) // BATCH_SIZE

for epoch in range(EPOCHS):
    small_vlm.train()
    epoch_loss = 0.0
    perm = torch.randperm(len(train_images), device=device)

    for b in range(n_batches):
        idx = perm[b*BATCH_SIZE:(b+1)*BATCH_SIZE]
        imgs = train_images[idx]
        caps = train_captions[idx]

        # Teacher forcing: input is caption[:-1], target is caption[1:]
        input_caps = caps[:, :-1]
        target_caps = caps[:, 1:]

        logits = small_vlm(imgs, input_caps)
        loss = criterion(logits.reshape(-1, len(SIMPLE_VOCAB)), target_caps.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    if (epoch + 1) % 10 == 0:
        # Check accuracy on pattern word prediction
        small_vlm.train(False)
        with torch.no_grad():
            all_logits = small_vlm(train_images, train_captions[:, :-1])
            # The pattern word is at position 4 in the caption (index 3 in input)
            pattern_preds = all_logits[:, 3, :].argmax(dim=-1)
            pattern_targets = train_captions[:, 4]
            accuracy = (pattern_preds == pattern_targets).float().mean().item()
        print(f"    Epoch {epoch+1:>3}: loss={epoch_loss/n_batches:.4f}, "
              f"pattern_word_acc={accuracy:.4f}")


# ─────────────────────────────────────────────────────────────────────
# Step 8: Test the trained VLM
# ─────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 70}")
print("TESTING: Can the VLM Identify Image Patterns?")
print("=" * 70)

small_vlm.train(False)

test_patterns = {
    "Bright": make_pattern_images("bright", 5),
    "Dark": make_pattern_images("dark", 5),
    "Striped": make_pattern_images("striped", 5),
    "Dotted": make_pattern_images("dotted", 5),
}

print(f"\n  Testing pattern identification (predicting the 5th token):\n")
total_correct = 0
total_count = 0

for pname, imgs in test_patterns.items():
    prompt = torch.tensor([[1, 9, 8, 10]], device=device)  # <bos> this is a
    prompt = prompt.expand(imgs.shape[0], -1)

    with torch.no_grad():
        logits = small_vlm(imgs, prompt)
        # Predict the next word after "a" (should be the pattern name)
        predicted_ids = logits[:, -1, :].argmax(dim=-1)

    correct = 0
    for i in range(imgs.shape[0]):
        pred_word = SIMPLE_VOCAB.get(predicted_ids[i].item(), "???")
        is_correct = pred_word.lower() == pname.lower()
        correct += int(is_correct)
        total_correct += int(is_correct)
        total_count += 1

    acc = correct / imgs.shape[0]
    print(f"  {pname:>8} images: {correct}/{imgs.shape[0]} correct ({acc:.0%})")

print(f"\n  Overall accuracy: {total_correct}/{total_count} ({total_correct/total_count:.0%})")


# ─────────────────────────────────────────────────────────────────────
# Step 9: Visualize what visual tokens look like
# ─────────────────────────────────────────────────────────────────────

print(f"\n{'=' * 70}")
print("VISUAL TOKEN ANALYSIS")
print("=" * 70)

# Show how visual features differ across pattern types
print(f"\n  Visual token statistics (mean, std, max) per pattern:")
print(f"  {'Pattern':>10} {'Mean':>8} {'Std':>8} {'Max':>8} {'Min':>8}")
print(f"  {'-' * 44}")

for pname, imgs in test_patterns.items():
    with torch.no_grad():
        raw = small_vision(imgs)
        projected = small_proj(raw)

    mean_val = projected.mean().item()
    std_val = projected.std().item()
    max_val = projected.max().item()
    min_val = projected.min().item()
    print(f"  {pname:>10} {mean_val:>8.3f} {std_val:>8.3f} {max_val:>8.3f} {min_val:>8.3f}")

# Show token count comparison with real models
print(f"""
  Visual token counts in production VLMs:
  ───────────────────────────────────────────
  Our model:    {NUM_PATCHES} tokens per image ({IMG_SIZE}x{IMG_SIZE}, patch={PATCH_SIZE})
  LLaVA-1.5:    576 tokens per image (336x336, patch=14)
  PaliGemma:    256 tokens per image (224x224, patch=14)
  Qwen2-VL:     Dynamic (resized per image)
  GPT-4V:       ~170 tokens per image tile (estimated)

  More visual tokens = finer detail but slower inference.
  Reducing tokens via cross-attention pooling is a key
  optimization for production VLMs.
""")


# ─────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────

print(f"""
{'=' * 70}
SUMMARY: Multimodal Model Architecture
{'=' * 70}

WHAT WE BUILT:
  1. Vision Encoder: ViT that produces {NUM_PATCHES} visual features per image
  2. Projection Layers: Linear, MLP, and Cross-Attention variants
  3. Language Decoder: Processes visual + text tokens together
  4. Complete VLM: Trained to identify image patterns from visual input

THE MULTIMODAL PIPELINE:
  Image -> [Vision Encoder] -> raw features
        -> [Projector]      -> visual tokens (in language space)
        -> [LLM Decoder]    -> text tokens attend to visual tokens
        -> Output text

KEY INSIGHTS:
  1. The projector is the critical bridge between modalities
  2. MLP projection outperforms linear (better feature mapping)
  3. Cross-attention can compress visual tokens (fewer tokens = faster)
  4. Pre-trained vision encoders (CLIP) make training much easier
  5. The LLM processes visual tokens exactly like text tokens

PRODUCTION VLMs:
  LLaVA:     CLIP ViT + MLP + Llama = strong open VLM
  PaliGemma: SigLIP + Linear + Gemma = efficient, compact
  GPT-4V:    Custom ViT + fusion + GPT-4 = frontier quality
  Claude 3:  Custom vision + integration = strong reasoning

NEXT: Small Language Models -- the efficiency revolution.
""")
