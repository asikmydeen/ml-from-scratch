# Step 04: Vision Transformers (ViT)

## Prerequisites
- Transformer architecture and self-attention (Module 02)
- Understanding of convolutional neural networks (CNNs) for image processing
- PyTorch basics (tensors, nn.Module, training loops)
- Familiarity with image data (channels, height, width)

## The Big Idea

Vision Transformers (ViT) apply the transformer architecture -- originally designed for text -- directly to images. The key insight is simple: chop an image into fixed-size patches (e.g., 16x16 pixels), flatten each patch into a vector, and treat them exactly like tokens in a sentence. The transformer then processes these "visual tokens" using the same self-attention mechanism it uses for words. This approach turns out to work remarkably well, and ViTs now match or exceed CNNs on most vision benchmarks.

Before ViT, computer vision was dominated by CNNs: AlexNet, VGG, ResNet, EfficientNet. CNNs use local convolutional filters that slide across the image, building up hierarchical features (edges -> textures -> parts -> objects). This inductive bias -- that nearby pixels matter more than distant ones -- made CNNs efficient and effective for decades. ViT challenged this by showing that with enough data and compute, transformers can learn these spatial relationships from scratch through attention, without any built-in assumption about locality.

The practical implications are profound. ViT and its descendants (DeiT, Swin Transformer, DINOv2, SigLIP) now power the vision components of multimodal models like GPT-4V, Claude 3, Gemini, and LLaVA. When you send an image to an AI chatbot, it is almost certainly being processed by a Vision Transformer. Understanding how ViT works is essential for understanding modern multimodal AI systems.

## Key Concepts

### 1. Patch Embedding: Images as Sequences

```
Input Image (224 x 224 x 3)
      |
      v
Split into patches (14 x 14 grid of 16x16 patches)
      |
      v
Each patch: 16 x 16 x 3 = 768 values
      |
      v
Linear projection: 768 -> D (embedding dimension)
      |
      v
Result: 196 "tokens", each of dimension D

Image:   [####][####][####]...   (16x16 patches)
         [####][####][####]...
         [####][####][####]...

Sequence: [patch_1, patch_2, patch_3, ..., patch_196]
          Just like: [word_1, word_2, word_3, ..., word_n]
```

The patch embedding is implemented as a single convolution with kernel_size=patch_size and stride=patch_size. This is mathematically equivalent to flattening each patch and multiplying by a weight matrix, but more efficient on GPU.

### 2. Position Embeddings

```
Without position info, the transformer treats patches
as an unordered set (attention is permutation-equivariant).

Solution: Add learnable position embeddings.

Token:     [patch_1]  [patch_2]  [patch_3]  ... [patch_196]
Position:  [pos_1]    [pos_2]    [pos_3]    ... [pos_196]
Input:     [p1+pos1]  [p2+pos2]  [p3+pos3]  ... [p196+pos196]

Learned position embeddings capture spatial structure:
  - Nearby positions learn similar embeddings
  - Same row/column positions show correlation
  - The model discovers 2D structure from 1D positions
```

### 3. CLS Token and Classification Head

```
Prepend a special [CLS] token to the patch sequence:

Input: [CLS] [patch_1] [patch_2] ... [patch_196]
        |       |         |              |
        v       v         v              v
     ┌──────────────────────────────────────┐
     │        Transformer Encoder           │
     │   (L layers of self-attention + FFN) │
     └──────────────────────────────────────┘
        |       |         |              |
        v       v         v              v
     [CLS']  [p1']      [p2']         [p196']
        |
        v
  Classification Head (MLP)
        |
        v
    Class Prediction

The [CLS] token attends to ALL patches.
Its final representation summarizes the entire image.
```

### 4. Full ViT Architecture

```
┌─────────────────────────────────────────────┐
│ Input: Image (224 x 224 x 3)                │
├─────────────────────────────────────────────┤
│ 1. Patch Embedding (Conv2d or Linear)       │
│    -> 196 patch tokens of dim D             │
├─────────────────────────────────────────────┤
│ 2. Prepend [CLS] token -> 197 tokens        │
├─────────────────────────────────────────────┤
│ 3. Add Position Embeddings (197 x D)        │
├─────────────────────────────────────────────┤
│ 4. Transformer Encoder (repeat L times):    │
│    ├── LayerNorm                            │
│    ├── Multi-Head Self-Attention            │
│    ├── Residual Connection                  │
│    ├── LayerNorm                            │
│    ├── FFN (MLP: D -> 4D -> D)             │
│    └── Residual Connection                  │
├─────────────────────────────────────────────┤
│ 5. Take [CLS] output token                 │
├─────────────────────────────────────────────┤
│ 6. Classification Head (Linear D -> classes)│
└─────────────────────────────────────────────┘
```

### 5. ViT vs CNN Comparison

```
                     CNN (ResNet)          ViT
────────────────────────────────────────────────────
Inductive bias:      Strong (locality,    Weak (only
                     translation          sequence
                     invariance)          order)

Receptive field:     Local -> global      Global from
                     (grows with depth)   layer 1

Data efficiency:     Better with          Needs more
                     small data           data (or
                                          distillation)

Scaling:             Diminishing          Continues to
                     returns at scale     improve at scale

Computation:         O(n) in pixels       O(n^2) in patches
                     (conv is local)      (attention is global)

Features:            Hierarchical         Uniform resolution
                     (downsample)         (same throughout)

Modern result:       Good, mature         SOTA on most
                                          vision benchmarks
```

### 6. ViT Variants and Descendants

```
ViT (2020):     Original. Needs large data (ImageNet-21K or JFT).
DeiT (2021):    Data-efficient ViT. Distillation from CNN teacher.
                Made ViT practical with ImageNet-1K only.
Swin (2021):    Hierarchical ViT with shifted windows.
                Multi-scale features, O(n) attention.
BEiT (2022):    Self-supervised pre-training for ViT (masked patches).
DINOv2 (2023):  Self-supervised ViT. Excellent general features.
                No labels needed. Best general vision backbone.
SigLIP (2023):  Sigmoid loss for image-text contrastive learning.
                Used in PaliGemma, Gemini vision.

ViT Sizes:
  ViT-Tiny:   5.7M params, 192 hidden, 12 layers
  ViT-Small:  22M params, 384 hidden, 12 layers
  ViT-Base:   86M params, 768 hidden, 12 layers
  ViT-Large:  307M params, 1024 hidden, 24 layers
  ViT-Huge:   632M params, 1280 hidden, 32 layers
```

### 7. ViT in Modern Multimodal Models

```
How vision enters language models:

Image -> [ViT Encoder] -> patch features -> [Projection] -> LLM

Examples:
  LLaVA:     CLIP ViT-L/14 -> Linear projection -> Llama
  PaliGemma: SigLIP ViT    -> Linear projection -> Gemma
  GPT-4V:    Custom ViT     -> Cross-attention   -> GPT-4
  Claude 3:  Custom vision  -> Integration        -> Claude

The ViT produces a sequence of visual features.
These get projected into the LLM's embedding space.
The LLM processes visual tokens alongside text tokens.

This is why understanding ViT is essential for
understanding multimodal AI.
```

## Code Walkthrough

**Files:** `vit_from_scratch.py`

This script builds a complete Vision Transformer from scratch in PyTorch. It implements: (1) patch embedding via convolution, (2) learnable position embeddings, (3) a CLS token for classification, (4) standard transformer encoder blocks with multi-head self-attention and feed-forward networks, and (5) a classification head. The model is trained on a synthetic image classification task to demonstrate the full pipeline. Attention maps are visualized to show what the ViT looks at, and a parameter comparison with a simple CNN is included.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module12_modern_architectures/step04_vision_transformers
python vit_from_scratch.py
```

## Exercises

### Exercise 1: Patch Size
Change the patch size from 16x16 to 8x8 and to 32x32. How does this affect: (a) the number of tokens (sequence length), (b) training speed, (c) classification accuracy? Smaller patches = more tokens = more compute but finer detail.

### Exercise 2: Position Embedding Visualization
After training, extract the learned position embeddings and compute their pairwise cosine similarity. Plot as a heatmap. Do nearby positions have similar embeddings? Does the model learn 2D structure from 1D positions?

### Exercise 3: ViT vs CNN
Build a CNN with a similar parameter count (Conv2d layers + pooling + classifier). Train both on the same task and compare: (a) training curves, (b) final accuracy, (c) training speed. Does the CNN's inductive bias help with small data?

### Exercise 4: Attention Maps
After training, extract and visualize the attention weights from different layers and heads. What do early layers attend to (low-level features)? What do later layers attend to (semantic regions)?

### Exercise 5: CLS Token vs Average Pooling
Replace the CLS token with global average pooling over all patch tokens. Compare accuracy. Research suggests average pooling often works just as well or better for smaller ViTs.

## Key Takeaway

Vision Transformers treat images as sequences of patches and process them with the same attention mechanism used for text. The patch embedding converts spatial image data into a sequence of tokens, position embeddings encode spatial relationships, and the CLS token aggregates information for classification. While ViTs need more data than CNNs to train from scratch (they lack the local inductive bias of convolutions), they scale better and achieve state-of-the-art results when pre-trained on large datasets. Most importantly, ViTs are the vision backbone of modern multimodal AI -- every major vision-language model uses a ViT variant to process images before feeding visual features into a language model.
