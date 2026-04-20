# Step 05: Vision-Language Models

## Prerequisites
- Understanding of transformers and attention (Module 2)
- Image classification concepts (Step 02)
- Embeddings and similarity (Module 9)
- Basic understanding of LLMs

## The Big Idea

For most of deep learning's history, vision and language were separate worlds. Image models classified pictures; language models processed text. But humans understand both simultaneously -- we look at a photo and describe it, read a caption and imagine the scene, answer questions about what we see. **Vision-Language Models (VLMs)** bridge this gap by learning a shared understanding of images and text.

The breakthrough came with **CLIP** (Contrastive Language-Image Pre-training) from OpenAI in 2021. CLIP was trained on 400 million image-text pairs scraped from the internet. It learned to encode images and text into the same embedding space, so that a photo of a dog and the text "a photo of a dog" produce similar vectors. This enables remarkable capabilities: zero-shot classification (classify images into categories never seen during training, just by describing the categories in text), image search (find images matching a text query), and guiding image generation (Stable Diffusion uses CLIP to understand text prompts).

Modern VLMs go further. Models like LLaVA, PaliGemma, GPT-4V, and Claude's vision capabilities take an image and a text prompt, then generate text responses. They can describe images, answer questions about visual content, read text in images (OCR), understand charts and diagrams, and reason about spatial relationships. The architecture typically combines a pre-trained vision encoder with a pre-trained LLM, connected by a learned projection layer. This modular design lets each component do what it is best at, while the projection layer learns to translate between visual and linguistic representations.

## Key Concepts

### 1. CLIP: Contrastive Language-Image Pre-training

CLIP learns a shared embedding space for images and text:

```
Training with Contrastive Learning:

  Image Encoder          Text Encoder
  (ViT or ResNet)        (Transformer)
       |                      |
  Image Embedding         Text Embedding
   [512-dim vector]       [512-dim vector]
       |                      |
       +--- Cosine Similarity --+

  Batch of N image-text pairs:

         Text 1   Text 2   Text 3  ...  Text N
  Img 1  [ HIGH    low      low    ...   low  ]
  Img 2  [ low     HIGH     low    ...   low  ]
  Img 3  [ low     low      HIGH   ...   low  ]
  ...
  Img N  [ low     low      low    ...   HIGH ]

  Diagonal = matching pairs (maximize similarity)
  Off-diagonal = non-matching (minimize similarity)

  Loss = symmetric cross-entropy on the similarity matrix
```

Training data: 400M image-text pairs from the internet (called WIT -- WebImageText). No manual annotation needed -- just captions, alt-text, and surrounding text from web pages.

### 2. Zero-Shot Classification with CLIP

CLIP can classify images into ANY categories without task-specific training:

```
Step 1: Create text embeddings for each class
  "a photo of a cat"    --> text_emb_1
  "a photo of a dog"    --> text_emb_2
  "a photo of a bird"   --> text_emb_3

Step 2: Encode the test image
  [test image]          --> image_emb

Step 3: Compute similarity
  sim(image_emb, text_emb_1) = 0.89  <-- highest = predicted class
  sim(image_emb, text_emb_2) = 0.34
  sim(image_emb, text_emb_3) = 0.21

No training on cats/dogs/birds needed!
Works for ANY text description as class label.
```

Prompt engineering matters: "a photo of a {class}" works better than just "{class}". Even better: "a centered photo of a {class}, high quality" or class-specific templates.

### 3. CLIP Embedding Space

The shared embedding space enables powerful operations:

```
Text-to-Image Search:
  Query: "sunset over mountains"  -->  text_emb
  Database: 1M image embeddings
  Result: images most similar to text_emb

Image-to-Image Search:
  Query: [photo of golden retriever]  -->  image_emb
  Result: visually similar images

Image-to-Text Search:
  Query: [photo]  -->  image_emb
  Database: text embeddings of captions
  Result: most relevant captions

Cross-modal Arithmetic:
  image_of_king - text("king") + text("queen") = ?
  (May produce embedding near images of queens)
```

### 4. Modern VLM Architecture

Full VLMs combine a vision encoder with an LLM:

```
Architecture of LLaVA / PaliGemma / similar:

  [Image]                               [Text Prompt]
     |                                       |
  [Vision Encoder]                     [Tokenizer]
  (CLIP ViT, SigLIP,                  (Text tokens)
   or similar)                              |
     |                                      |
  [Image Tokens/Patches]                    |
     |                                      |
  [Projection Layer]   -- learned bridge    |
  (Linear or MLP)                           |
     |                                      |
  [Visual Tokens]                           |
     |                                      |
     +-------------- Concatenate -----------+
                         |
                    [LLM Decoder]
                    (LLaMA, Gemma, etc.)
                         |
                   [Text Response]

The image becomes a sequence of "visual tokens" that the LLM
processes alongside text tokens using standard attention.
```

### 5. Training VLMs

VLMs are typically trained in stages:

```
Stage 1: Pre-train components separately
  - Vision encoder: pre-trained on ImageNet or with CLIP
  - LLM: pre-trained on text corpus
  - These are FROZEN initially

Stage 2: Train the projection layer
  - Image-caption pairs (e.g., LAION dataset)
  - Only projection layer weights are updated
  - Learns to translate vision features into LLM's "language"

Stage 3: Instruction fine-tuning
  - Visual question-answering datasets
  - Image description tasks
  - Multi-turn conversations about images
  - Unfreeze LLM (or use LoRA) for fine-tuning

Stage 4: RLHF/DPO alignment (optional)
  - Reduce hallucination about image content
  - Improve instruction following
  - Safety alignment for visual content
```

### 6. VLM Capabilities and Limitations

```
What VLMs CAN do well:
  + Describe image content ("What's in this image?")
  + Answer specific questions ("What color is the car?")
  + Read text in images (OCR)
  + Understand charts, diagrams, screenshots
  + Compare multiple images
  + Identify objects, people, places, activities
  + Reason about spatial relationships

What VLMs struggle with:
  - Precise counting ("How many birds?") -- often approximate
  - Exact spatial reasoning ("Is A to the left of B?")
  - Fine-grained details in small regions
  - Hallucinating objects not present in the image
  - Understanding complex 3D spatial relationships
  - Temporal reasoning (single frame, no motion)
```

### 7. Applications of Vision-Language Models

```
CLIP specifically:
  - Zero-shot image classification
  - Image search engines (text query -> images)
  - Content moderation (match images to harmful text descriptions)
  - Guiding image generation (Stable Diffusion text conditioning)
  - Measuring image-text alignment

Full VLMs:
  - Visual question answering (VQA)
  - Image captioning and description
  - Document understanding (receipts, forms, IDs)
  - Accessibility (describing images for visually impaired)
  - Medical image analysis (describe X-rays, pathology slides)
  - Autonomous driving (scene understanding)
  - Robotics (visual grounding of instructions)
  - Code generation from UI screenshots
```

## Code Walkthrough

**Files:** `vlm_demo.py`

The code demonstrates vision-language models in practice:

1. **CLIP zero-shot classification**: Loads the CLIP model, encodes sample images and text class descriptions, computes similarity scores, and classifies images without any task-specific training. Shows how prompt engineering affects results.

2. **CLIP similarity matrix**: Visualizes the similarity between multiple images and text descriptions as a heatmap, showing how the shared embedding space works.

3. **VLM inference** (if available): Loads a small VLM (PaliGemma or similar) and demonstrates image captioning and visual question answering. Falls back to CLIP-only demos if large models cannot fit in memory.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module16_computer_vision/step05_vision_language_models
python vlm_demo.py
```

The script downloads pre-trained models on first run (CLIP is ~600MB). Inference completes in seconds on GPU. No training is required.

## Exercises

### Exercise 1: Custom Zero-Shot Classifier
Use CLIP to build a classifier for a custom set of categories that ImageNet does not have (e.g., "happy person", "sad person", "angry person" or "indoor scene", "outdoor scene", "underwater scene"). How well does it work?

### Exercise 2: Prompt Engineering for CLIP
Compare classification accuracy with different prompt templates: "{class}", "a photo of a {class}", "a high-quality photo of a {class}", "a blurry photo of a {class}". Which works best and why?

### Exercise 3: Image Search Engine
Build a mini image search engine: encode a set of images with CLIP, then search them with text queries. Try queries with increasing specificity ("dog", "golden retriever", "golden retriever playing in snow").

### Exercise 4: CLIP Failure Cases
Find images where CLIP's zero-shot classification fails. Try ambiguous images, unusual viewpoints, abstract art, or adversarial examples. What patterns cause failures?

### Exercise 5: Embedding Space Visualization
Encode 100+ images from different categories with CLIP, reduce to 2D with t-SNE or UMAP, and plot. Do semantically similar images cluster together? How does the clustering compare to a supervised model?

## Key Takeaway

Vision-Language Models bridge the gap between visual and textual understanding. CLIP's contrastive learning creates a shared embedding space that enables zero-shot classification, image search, and generation guidance without task-specific training. Full VLMs combine vision encoders with LLMs to enable open-ended visual reasoning -- describing images, answering questions, and understanding visual documents. The key architectural pattern is modular: pre-trained vision encoder + projection layer + pre-trained LLM, each contributing its strengths.
