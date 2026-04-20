# Step 03: Stable Diffusion

## Prerequisites
- DDPM fundamentals (Step 02): noise prediction, U-Net, sampling
- CLIP and text-image embeddings (Module 16, Step 05)
- VAE concept (Module 16, Step 04): encoding/decoding images

## The Big Idea

DDPM works, but it is painfully slow and memory-hungry. Generating a 512x512 image means the U-Net processes a 512x512x3 tensor for 1000 steps -- that is enormous. **Stable Diffusion** (Latent Diffusion Models) solves this by working in a compressed latent space instead of pixel space. First, a VAE encodes the image into a much smaller latent representation (e.g., 64x64x4 instead of 512x512x3 -- roughly 48x smaller). The diffusion process happens entirely in this latent space. After denoising, the VAE decoder converts the latent back to a full-resolution image. This single change makes diffusion ~50x more efficient in memory and compute.

The second breakthrough is **text conditioning**. A CLIP text encoder converts your text prompt into an embedding vector. This embedding is fed to the U-Net via cross-attention layers, guiding the denoising process to produce images matching the description. The U-Net learns to denoise latent representations conditioned on text, so "a cat sitting on a throne" produces exactly that.

The full pipeline is: text prompt goes through CLIP text encoder to produce embeddings. Pure noise in latent space is iteratively denoised by the U-Net (conditioned on text embeddings via cross-attention). The denoised latent is decoded by the VAE decoder into a full-resolution image. Different schedulers (DDPM, DDIM, Euler, DPM++) control the denoising strategy -- some need fewer steps, some produce higher quality.

## Key Concepts

### 1. Latent Diffusion: The Key Innovation

```
Standard Diffusion (pixel space):
  Noise (512x512x3) -> U-Net x1000 -> Image (512x512x3)
  Memory: ~24GB VRAM for 512x512
  Speed: very slow

Latent Diffusion (Stable Diffusion):
  Image (512x512x3) --[VAE Encoder]--> Latent (64x64x4)
  Noise (64x64x4) -> U-Net x50 -> Denoised Latent (64x64x4)
  Denoised Latent --[VAE Decoder]--> Image (512x512x3)

  Latent size: 64*64*4 = 16,384 values
  Pixel size: 512*512*3 = 786,432 values
  Compression ratio: ~48x smaller!
  Memory: ~4-8GB VRAM for 512x512
```

### 2. The Three Components

```
Component 1: VAE (Variational Autoencoder)
  - Encoder: Image (512x512x3) -> Latent (64x64x4)
  - Decoder: Latent (64x64x4) -> Image (512x512x3)
  - Pre-trained separately, frozen during diffusion training
  - The latent space is smooth and meaningful

Component 2: CLIP Text Encoder
  - Text prompt -> sequence of token embeddings (77x768)
  - Pre-trained CLIP model, frozen
  - Captures semantic meaning of the prompt

Component 3: U-Net (with cross-attention)
  - Input: noisy latent (64x64x4) + timestep
  - Conditioning: text embeddings via cross-attention
  - Output: predicted noise (64x64x4)
  - THIS is the part that is trained for diffusion

Full Pipeline:
  "a cat on a throne" -> [CLIP] -> text_emb
  noise_latent -> [U-Net(text_emb, t)] x 50 steps -> clean_latent
  clean_latent -> [VAE Decoder] -> final image
```

### 3. Cross-Attention for Text Conditioning

```
Inside each U-Net block, cross-attention connects image features to text:

  Image features (queries):  Q = W_q * image_features
  Text embeddings (keys):    K = W_k * text_embeddings
  Text embeddings (values):  V = W_v * text_embeddings

  Attention = softmax(Q * K^T / sqrt(d)) * V

  This allows each spatial location in the image to "attend to"
  relevant words in the prompt.

  Example: for "a red car on a green hill"
  - Pixels in the car region attend to "red" and "car"
  - Pixels in the background attend to "green" and "hill"
```

### 4. Classifier-Free Guidance (CFG)

```
Trade diversity for quality by amplifying text conditioning:

  noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

  guidance_scale (w):
    w = 1:    standard (no amplification)
    w = 7.5:  typical default (good quality-diversity balance)
    w = 15:   high guidance (very faithful to prompt, less diverse)
    w = 30+:  extreme (oversaturated, artifacts)

  During training: randomly drop text condition 10% of the time
  During inference: run U-Net twice per step (with and without text)
```

### 5. Schedulers / Samplers

```
Different strategies for the denoising process:

  DDPM:     Original. 1000 steps, stochastic. Slow but simple.
  DDIM:     Deterministic variant. Can use 20-50 steps.
  Euler:    First-order ODE solver. Fast, good quality at 20-30 steps.
  Euler a:  Euler with ancestral sampling (stochastic). More diverse.
  DPM++ 2M: Second-order solver. Great quality at 20 steps.
  LCM:      Latent Consistency Model. 4-8 steps. Very fast.

  Rule of thumb:
  - DPM++ 2M Karras: best quality per step
  - Euler: fast and reliable
  - LCM: speed priority (4 steps)
```

### 6. Stable Diffusion Versions

| Version | Year | Key Changes | Resolution |
|---------|------|-------------|-----------|
| SD 1.5 | 2022 | Original latent diffusion | 512x512 |
| SD 2.0/2.1 | 2022 | Improved text encoder, v-prediction | 768x768 |
| SDXL | 2023 | Dual text encoders, larger U-Net, refiner | 1024x1024 |
| SD 3 | 2024 | DiT architecture (transformer, not U-Net), flow matching | 1024x1024 |
| Flux | 2024 | From SD3 creators, improved DiT | 1024x1024 |

### 7. Negative Prompts

```
Tell the model what NOT to generate:

  Positive: "a beautiful landscape, detailed, 4k"
  Negative: "blurry, ugly, low quality, distorted"

  Implementation: use the negative prompt for the unconditional prediction
  in classifier-free guidance:

  noise_pred = noise_neg + w * (noise_pos - noise_neg)

  Instead of truly unconditional, the "unconditional" branch uses
  the negative prompt, steering away from those concepts.
```

## Code Walkthrough

**Files:** `stable_diffusion_demo.py`

The code uses the `diffusers` library to demonstrate Stable Diffusion:

1. Loads a Stable Diffusion pipeline (uses a small model if available)
2. Generates images from text prompts
3. Demonstrates the effect of different guidance scales
4. Shows different schedulers and their step counts
5. Demonstrates negative prompts
6. Analyzes the latent space

## How to Run

```bash
cd ~/learning/ml-from-scratch/module17_diffusion_models/step03_stable_diffusion
pip install diffusers accelerate  # if not already installed
python stable_diffusion_demo.py
```

Requires a GPU with at least 4GB VRAM for small models or 8GB for full SD 1.5. Generation takes 5-30 seconds per image depending on model and steps.

## Exercises

### Exercise 1: Guidance Scale Sweep
Generate the same prompt at guidance scales 1, 3, 5, 7.5, 10, 15, 20. How does quality and diversity change?

### Exercise 2: Scheduler Comparison
Generate the same prompt with DDPM (50 steps), Euler (20 steps), and DPM++ 2M (20 steps). Compare quality and speed.

### Exercise 3: Seed Reproducibility
Fix the random seed and generate the same prompt twice. Then change the seed. How does the seed affect the output while keeping the prompt fixed?

### Exercise 4: Negative Prompt Engineering
Take a prompt that produces low-quality results. Add increasingly specific negative prompts and measure improvement.

### Exercise 5: Latent Space Exploration
Generate an image, encode it back to latent space, add small perturbations, and decode. How much perturbation before the image changes noticeably?

## Key Takeaway

Stable Diffusion makes diffusion practical by working in a compressed latent space (48x smaller than pixel space) and conditioning on text via cross-attention. The three-component architecture (VAE + CLIP text encoder + U-Net) allows each part to specialize. Schedulers trade steps for quality, and classifier-free guidance trades diversity for prompt fidelity. This framework powers all mainstream image generation tools today.
