# Step 05: Multimodal Models

## Prerequisites
- Transformer architecture and self-attention (Module 02)
- Vision Transformers and patch embeddings (Step 04)
- Familiarity with language model inference (Module 10)
- Understanding of embeddings and projection layers

## The Big Idea

Multimodal models process and reason across multiple types of data -- text, images, audio, video -- within a single model. The core challenge is bridging the "modality gap": images live in pixel space, text lives in token space, and audio lives in waveform space. These are fundamentally different representations, and the model must learn to align them into a shared understanding. When you send a photo to ChatGPT and ask "What is in this image?", the model is performing multimodal reasoning: encoding the image with a vision encoder, projecting those visual features into the language model's space, and generating text that describes what it "sees."

The dominant architecture pattern is surprisingly simple: take a strong pre-trained vision encoder (typically a ViT), take a strong pre-trained language model (typically a decoder-only transformer), and connect them with a projection layer that maps visual features into the LLM's embedding space. The LLM then processes visual tokens alongside text tokens as if they were all part of one long sequence. This "late fusion" approach -- training the connector while keeping the pre-trained components mostly frozen -- is remarkably effective. LLaVA demonstrated this in 2023 with just a linear projection layer, and the approach has been refined by PaliGemma, Qwen-VL, InternVL, and others.

The frontier is expanding beyond vision-language models. Audio-language models (Whisper for speech, AudioPaLM), video-language models (Gemini 1.5), and universal multimodal models (GPT-4o, which can process and generate text, images, and audio natively) are pushing toward general multimodal intelligence. Understanding how modalities are combined architecturally is essential for working with modern AI systems.

## Key Concepts

### 1. The Modality Gap Problem

```
Different data types live in different spaces:

  Text:   "a cat sleeping on a couch"
           -> Discrete tokens -> Embeddings (d=4096)

  Image:  [224x224x3 pixels]
           -> Continuous patches -> ViT features (d=1024)

  Audio:  [16000 samples/sec waveform]
           -> Mel spectrogram -> Whisper features (d=512)

The problem: These embeddings are not aligned.
"cat" in text space != cat visual features.

The solution: Learn a mapping between spaces.
```

### 2. Multimodal Architecture Patterns

```
Pattern 1: SEPARATE ENCODERS + PROJECTION (most common)
  Image -> [ViT] -> features -> [Projection] -> visual tokens
  Text  -> [Tokenizer] -> text tokens
  Combined: [visual tokens] + [text tokens] -> [LLM] -> output
  Examples: LLaVA, PaliGemma, Qwen-VL

Pattern 2: CROSS-ATTENTION FUSION
  Image -> [ViT] -> features (used as K, V in cross-attention)
  Text  -> [LLM with cross-attn layers] -> output
  Examples: Flamingo, early GPT-4V approaches

Pattern 3: EARLY FUSION (unified tokenizer)
  Image -> [VQ-VAE] -> discrete image tokens
  Text  -> [Tokenizer] -> text tokens
  All tokens -> [Single transformer] -> output
  Examples: Chameleon, Gemini (partially)

Pattern 4: NATIVE MULTIMODAL (end-to-end)
  All modalities -> [Single model] -> All modalities
  Text, image, audio in -> text, image, audio out
  Examples: GPT-4o, Gemini 2.0
```

### 3. The LLaVA Architecture (Canonical Example)

```
Image: "photo of a cat"     Question: "What animal is this?"

  ┌──────────┐
  │  Image   │
  │ 224x224  │
  └────┬─────┘
       v
  ┌──────────┐
  │ CLIP     │  Pre-trained, frozen (or fine-tuned)
  │ ViT-L/14 │  Output: 256 visual features, dim=1024
  └────┬─────┘
       v
  ┌──────────┐
  │ MLP      │  Learned projection (the key trainable part)
  │ Projector│  Maps: 1024 -> 4096 (LLM hidden dim)
  └────┬─────┘
       v
  [vis_1, vis_2, ..., vis_256, "What", "animal", "is", "this", "?"]
       |
       v
  ┌──────────┐
  │ Llama    │  Pre-trained LLM (frozen or LoRA fine-tuned)
  │ 7B/13B   │  Processes visual + text tokens together
  └────┬─────┘
       v
  "This is a cat sleeping on a couch."

Training:
  Stage 1: Train projector only (image-caption pairs)
  Stage 2: Fine-tune projector + LLM (instruction data)
```

### 4. Key Multimodal Models

```
Model            Vision        LLM          Projection    Release
───────────────────────────────────────────────────────────────────
LLaVA 1.5        CLIP ViT-L    Vicuna 7/13B MLP (2-layer) 2023
LLaVA-NeXT       CLIP ViT-L    Various      MLP           2024
PaliGemma        SigLIP        Gemma 2B     Linear        2024
Qwen-VL          ViT-bigG      Qwen 7B      Cross-attn    2023
Qwen2-VL         ViT (custom)  Qwen2 7B+    Cross-attn    2024
InternVL 2       InternViT-6B  InternLM2    MLP           2024
GPT-4V/4o        Custom        GPT-4        Integrated    2023/24
Claude 3/3.5     Custom        Claude       Integrated    2024
Gemini 1.5       Custom        Gemini       Integrated    2024/25
Phi-3-Vision     CLIP ViT      Phi-3 3.8B   MLP           2024
```

### 5. CLIP: The Bridge Between Vision and Language

```
CLIP (Contrastive Language-Image Pre-training):

Training: Match images with their text descriptions.

  Image: [cat photo]  -> [ViT encoder]  -> image embedding
  Text:  "a cat"      -> [Text encoder]  -> text embedding

  Loss: Maximize similarity for matching pairs,
        minimize for non-matching pairs.

  ┌──────────────────────────┐
  │   Image    Text          │
  │ Embeddings Embeddings    │
  │                          │
  │  img_1 ──── txt_1  HIGH  │  (matching pair)
  │  img_1 ──── txt_2  LOW   │  (non-matching)
  │  img_2 ──── txt_1  LOW   │  (non-matching)
  │  img_2 ──── txt_2  HIGH  │  (matching pair)
  └──────────────────────────┘

Why CLIP matters:
  - Pre-trained CLIP ViT provides vision features that are
    ALREADY aligned with language
  - This makes projection to LLM space much easier
  - Most open VLMs use CLIP as their vision encoder
```

### 6. Beyond Vision-Language

```
AUDIO + LANGUAGE:
  Whisper (OpenAI): Audio -> Mel spectrogram -> Transformer -> Text
  AudioPaLM: Audio understanding + generation
  GPT-4o: Native audio input and output (voice mode)

VIDEO + LANGUAGE:
  Gemini 1.5: Processes up to 1 hour of video (1M tokens)
  VideoChat: Frame sampling + ViT + LLM
  Challenge: Videos = many frames = many tokens = expensive

UNIVERSAL MULTIMODAL:
  ImageBind (Meta): Aligns 6 modalities in one space
    (image, text, audio, depth, thermal, IMU)
  GPT-4o: Text + image + audio input/output natively
  Gemini 2.0: Text + image + audio + video + code

The trend: From separate tools to unified models
that naturally understand all modalities together.
```

### 7. Multimodal Capabilities in Practice

```
VISUAL QUESTION ANSWERING:
  Image + "What color is the car?" -> "The car is red."

IMAGE CAPTIONING:
  Image -> "A golden retriever playing fetch in a park."

DOCUMENT UNDERSTANDING:
  Receipt image + "What is the total?" -> "$42.50"

VISUAL REASONING:
  Chart image + "What trend does this show?" -> Analysis

CREATIVE TASKS:
  Image + "Write a poem about this scene" -> Poem

GROUNDING:
  Image + "Where is the cat?" -> Bounding box coordinates

Current limits:
  - Spatial reasoning (left/right, counting) still weak
  - Hallucination (describing things not in the image)
  - Fine-grained text in images (OCR still imperfect)
  - Multi-image reasoning (comparing multiple images)
```

## Code Walkthrough

**Files:** `multimodal_demo.py`

This script demonstrates multimodal concepts from scratch. It builds: (1) a simplified vision-language architecture with a ViT encoder, projection layer, and decoder, (2) shows how image features get projected into language model space, (3) implements a mock multimodal pipeline for image captioning and visual QA, and (4) compares different projection strategies (linear vs MLP) and their effect on feature alignment. The focus is on understanding the architecture, not on generating production-quality outputs.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module12_modern_architectures/step05_multimodal_models
python multimodal_demo.py
```

## Exercises

### Exercise 1: Projection Layer Ablation
Compare three projection strategies: (a) single linear layer, (b) 2-layer MLP with GELU, (c) 3-layer MLP with residual connection. Which achieves the best alignment between visual and text features? Measure with cosine similarity.

### Exercise 2: Number of Visual Tokens
Vary the number of visual tokens passed to the language model: 16, 64, 256, 576. How does this affect: (a) quality of image understanding, (b) inference speed, (c) memory usage? What is the minimum for good performance?

### Exercise 3: Frozen vs Fine-Tuned Vision Encoder
Compare three settings: (a) frozen ViT + trainable projector, (b) frozen ViT + trainable projector + LoRA on LLM, (c) full fine-tuning of everything. Which gives the best quality? Which is most efficient to train?

### Exercise 4: Multi-Image Input
Extend the architecture to accept multiple images in one prompt. How do you handle: (a) different numbers of images per prompt, (b) keeping track of which visual tokens came from which image, (c) referring to specific images ("In the first image...")?

### Exercise 5: Modality Dropout
During training, randomly drop the image input 10% of the time (replace with zeros). Does this improve the model's ability to handle text-only queries? Does it reduce hallucination on image tasks?

## Key Takeaway

Multimodal models bridge the gap between different data types by projecting them into a shared representation space. The dominant pattern is simple and effective: use a pre-trained vision encoder (ViT/CLIP) to extract visual features, project them into the language model's embedding space with a small trainable layer, and let the LLM process visual and text tokens together. CLIP provides the crucial bridge by pre-aligning visual and textual representations. The field is rapidly evolving from separate vision-language models toward unified systems that natively handle text, images, audio, and video in a single architecture. Understanding the projection-based fusion approach is key to understanding how modern AI "sees" and reasons about the visual world.
