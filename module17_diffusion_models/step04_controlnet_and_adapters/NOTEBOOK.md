# Step 04: ControlNet and Adapters

## Prerequisites
- Stable Diffusion pipeline (Step 03)
- Understanding of U-Net architecture and cross-attention
- LoRA concept from fine-tuning (Module 5)

## The Big Idea

Text prompts give you semantic control ("a cat on a chair"), but they are terrible at spatial control. You cannot easily describe exact poses, compositions, or layouts in text. **ControlNet** solves this by adding spatial conditioning to Stable Diffusion -- you provide a structural guide (edge map, depth map, pose skeleton) alongside your text prompt, and the model generates an image that follows both the structure and the description.

The ControlNet architecture is elegant: it copies the encoder half of the U-Net and trains this copy to process the spatial condition (e.g., a Canny edge map). The outputs are added to the original U-Net's skip connections via zero-initialized convolutions. At the start of training, the zero initialization means the ControlNet has no effect, so the pre-trained model's quality is preserved. As training progresses, the ControlNet gradually learns to inject spatial information. This "zero convolution" trick is what makes ControlNet training stable and effective.

Beyond ControlNet, there is an ecosystem of adapter techniques for customizing diffusion models. **LoRA** (same concept as LLM LoRA) adds small trainable matrices to the U-Net's attention layers for efficient style or subject fine-tuning. **IP-Adapter** conditions on reference images instead of text. **Textual Inversion** learns new "words" (embeddings) for specific concepts from just a few images. **DreamBooth** fine-tunes the entire model for a specific subject. Each technique trades customization depth for training cost and flexibility.

## Key Concepts

### 1. ControlNet Architecture

```
                    Original U-Net (FROZEN)
Input Latent -----> [Encoder] -> [Bottleneck] -> [Decoder] -> Noise Pred
                       |              |              ^
                       |              |              |
                   (skip connections added from ControlNet)
                       |              |              |
Control Image -> [ControlNet Encoder (trainable copy)]
                  + Zero Convolutions (initially zero output)

Key details:
- ControlNet is a COPY of the U-Net encoder
- Connected via zero-initialized 1x1 convolutions
- At init: zero conv outputs all zeros -> no effect
- During training: gradually learns to inject spatial info
- Original U-Net stays frozen (preserves generation quality)
```

### 2. Types of Control Conditions

```
Condition Type     | Input                  | Use Case
-------------------|------------------------|---------------------------
Canny Edge Map     | Binary edge image      | Follow exact edges/outlines
Depth Map          | Grayscale depth        | Maintain 3D structure
Pose (OpenPose)    | Skeleton keypoints     | Control human pose
Normal Map         | Surface normal colors  | Maintain surface geometry
Segmentation Map   | Colored regions        | Define scene layout
Scribble           | Hand-drawn sketch      | Loose structural guide
Inpainting Mask    | Binary mask            | Edit specific region
Line Art           | Clean line drawing     | Follow artistic lines
Tile               | Low-res image tile     | Upscaling/detail control
```

### 3. LoRA for Diffusion Models

Same principle as LLM LoRA (Module 5) but applied to U-Net attention layers:

```
Original weight W (frozen):     W * x
LoRA adapter (trainable):       W * x + B * A * x
                                         ^   ^
                                     rank-r matrices (r = 4-64)

Applied to:
  - Cross-attention: Q, K, V projection matrices
  - Self-attention: Q, K, V projection matrices
  - Sometimes: feed-forward layers

LoRA file size: 10-200 MB (vs 2-5 GB for full model)
Training time: minutes to hours (vs days for full fine-tuning)
Combinable: stack multiple LoRAs (style + subject + quality)
```

### 4. IP-Adapter (Image Prompt Adapter)

```
Instead of (or in addition to) text conditioning:

  Reference Image -> [CLIP Image Encoder] -> image_emb
  image_emb -> [Projection] -> image_tokens
  image_tokens -> cross-attention in U-Net (parallel to text)

  This creates images that match the STYLE or CONTENT of the reference.

  Use cases:
  - Style transfer: "generate in the style of this painting"
  - Character consistency: "generate this person in a new scene"
  - Composition reference: "follow this layout"
```

### 5. Textual Inversion

```
Learn a new "word" for a specific concept using 3-5 images:

  Concept: your pet dog "Buddy"
  Training: learn a new embedding vector for token <buddy>
  Usage: "a photo of <buddy> on the beach"

  Only trains: one embedding vector (~768 floats)
  Everything else stays frozen.

  File size: ~4 KB (just one vector!)
  Training: 30 minutes to 2 hours
  Quality: limited (cannot capture fine details)
```

### 6. DreamBooth

```
Fine-tune the entire model for a specific subject:

  Input: 5-30 images of the subject
  Training: fine-tune U-Net + text encoder
  Usage: "[V] style landscape" or "photo of [V] dog"

  Prior preservation: also generate class images during training
  to prevent the model from forgetting other concepts.

  File size: full model (2-5 GB) or LoRA variant (50-200 MB)
  Training: 30 min to 2 hours
  Quality: best subject fidelity (captures fine details)
```

### 7. Comparison of Adaptation Techniques

| Technique | Trainable Params | Training Data | Training Time | File Size | Quality |
|-----------|-----------------|---------------|---------------|-----------|---------|
| ControlNet | U-Net encoder copy | Task-specific pairs | Days | ~1.5 GB | Spatial control |
| LoRA | Rank-r matrices | 20-200 images | Minutes-hours | 10-200 MB | Style/subject |
| IP-Adapter | Projection layers | Millions of pairs | Days | ~100 MB | Image conditioning |
| Textual Inversion | 1 embedding | 3-5 images | 30 min | ~4 KB | Limited |
| DreamBooth | Full U-Net | 5-30 images | 30 min-2 hr | 2-5 GB | Best fidelity |

## Code Walkthrough

**Files:** `controlnet_demo.py`

The code demonstrates ControlNet in practice:

1. Creates or extracts edge maps from sample images using Canny edge detection
2. Loads a ControlNet model (Canny or similar) with Stable Diffusion
3. Generates images conditioned on edge maps + text prompts
4. Shows the relationship between control strength and output
5. Demonstrates how different prompts with the same edges produce different images

## How to Run

```bash
cd ~/learning/ml-from-scratch/module17_diffusion_models/step04_controlnet_and_adapters
pip install diffusers controlnet-aux opencv-python  # if not installed
python controlnet_demo.py
```

Requires 6-8 GB VRAM. Generation takes 10-30 seconds per image.

## Exercises

### Exercise 1: Control Strength
Generate images with ControlNet conditioning_scale values of 0.0, 0.3, 0.5, 0.7, 1.0, 1.5. How does the output change? What happens at extreme values?

### Exercise 2: Same Edges, Different Prompts
Take one edge map and generate with three very different prompts (e.g., "a wooden cabin", "a futuristic building", "a castle"). Do they all follow the edges?

### Exercise 3: LoRA Basics
Download a small LoRA from HuggingFace and load it with `pipe.load_lora_weights()`. Generate images with and without the LoRA. What changes?

### Exercise 4: Edge Detection Comparison
Apply different edge detection methods (Canny with different thresholds, Sobel, simple thresholding) to the same image. How does the choice of edge map affect generation?

### Exercise 5: Combine Controls
If multiple ControlNet models are available, try combining two conditions (e.g., edge map + depth map). How does the model handle conflicting conditions?

## Key Takeaway

ControlNet and adapters extend Stable Diffusion with precise spatial and stylistic control. ControlNet adds spatial conditioning via a parallel encoder connected with zero convolutions, preserving the original model's quality while learning new control signals. LoRA provides efficient fine-tuning of style and subject. These techniques transform diffusion models from "text to random image" into precise creative tools where artists control composition, style, and content independently.
