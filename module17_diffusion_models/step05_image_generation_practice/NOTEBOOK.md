# Step 05: Image Generation Practice

## Prerequisites
- Stable Diffusion pipeline (Step 03)
- ControlNet concepts (Step 04)
- Understanding of guidance scale, schedulers, and negative prompts

## The Big Idea

Theory is important, but image generation is ultimately a practical skill. Knowing how DDPM works mathematically is different from knowing how to craft prompts that produce the images you want. This step bridges that gap with hands-on practice: prompt engineering for images, img2img (transforming existing images), inpainting (editing regions of an image), and understanding the practical tradeoffs that affect real-world usage.

**Prompt engineering for images** is its own art form. Unlike text LLMs where you describe a task, image prompts describe a scene in terms of subject, composition, style, lighting, and quality. The order of words matters, and specific trigger words dramatically affect output quality. Understanding how CLIP tokenizes and weights your prompt gives you much finer control.

**img2img** lets you start from an existing image instead of pure noise. By adding less noise (controlled by the "strength" parameter), you preserve more of the original image's structure while allowing the model to modify details. This is how image editing, style transfer, and iterative refinement work. **Inpainting** takes this further by masking specific regions -- you keep the background unchanged and regenerate only the masked area. These practical techniques transform diffusion models from random art generators into precise creative tools.

## Key Concepts

### 1. Prompt Engineering for Images

```
Anatomy of an effective prompt:

  [Subject] [Action/State] [Setting] [Style] [Quality modifiers]

  Example:
  "a golden retriever | sitting in a field of sunflowers |
   at sunset | oil painting style | highly detailed, 4k, vivid colors"

Keyword weighting (diffusers syntax):
  "a (beautiful:1.3) landscape"     -- 1.3x weight on "beautiful"
  "a [blurry] photo"                -- reduced weight on "blurry"

Common quality boosters:
  "masterpiece, best quality, highly detailed, 4k, sharp focus"
  "professional photography, studio lighting, award-winning"
  "concept art, trending on artstation, digital painting"

Common style keywords:
  Photorealistic: "photo, DSLR, 50mm lens, f/1.8, bokeh"
  Anime: "anime style, cel-shaded, vibrant colors"
  Oil painting: "oil painting, brush strokes, canvas texture"
  Watercolor: "watercolor, soft edges, paper texture, flowing"
```

### 2. img2img (Image-to-Image)

```
Instead of starting from pure noise, start from a noisy VERSION
of an existing image:

  Original Image -> [Add noise to strength level] -> Noisy Image
  Noisy Image -> [Denoise with prompt] -> Modified Image

  Strength parameter (0 to 1):
    strength = 0.0: no change (output = input)
    strength = 0.3: subtle modifications (adjust colors, add detail)
    strength = 0.5: moderate changes (alter style, modify features)
    strength = 0.7: major changes (reshape objects, change composition)
    strength = 1.0: complete regeneration (same as text-to-image)

  Use cases:
  - Style transfer: photo -> painting
  - Enhancement: sketch -> detailed illustration
  - Variation: generate similar images
  - Iterative refinement: improve previous generation
```

### 3. Inpainting

```
Edit specific regions while preserving the rest:

  Original Image:     Mask:              Result:
  +-------------+     +-------------+    +-------------+
  |  sky   sun  |     |             |    |  sky   sun  |
  |             |     |             |    |             |
  |   [old      |     |   [#####]  |    |   [NEW      |
  |    object]  |     |   [#####]  |    |    object]  |
  |             |     |             |    |             |
  | ground      |     |             |    | ground      |
  +-------------+     +-------------+    +-------------+

  White mask = region to regenerate
  Black mask = region to keep unchanged

  The model sees the unmasked region as context and generates
  content for the masked region that blends seamlessly.
```

### 4. Upscaling and Face Restoration

```
Post-processing to improve generation quality:

  Upscaling (Real-ESRGAN, SDXL Refiner):
    512x512 -> 2048x2048 (4x upscale)
    Adds detail that the base model cannot generate

  Face Restoration (GFPGAN, CodeFormer):
    Fixes distorted faces (a common diffusion artifact)
    Specialized model trained specifically on face structure

  Typical pipeline:
    1. Generate base image (512x512)
    2. Upscale to 2048x2048
    3. Apply face restoration if faces present
    4. Optional: img2img pass at high res for detail refinement
```

### 5. Practical Generation Pipeline

```
Step 1: Draft (fast, low quality)
  - Low steps (10-15), low resolution
  - Try many prompts quickly
  - Find the composition you want

Step 2: Refine (medium quality)
  - Medium steps (20-30), target resolution
  - Fine-tune prompt based on drafts
  - Add negative prompts to fix issues

Step 3: Polish (high quality)
  - High steps (30-50), best scheduler
  - img2img pass for detail
  - Upscale + face restoration

Step 4: Edit (targeted fixes)
  - Inpaint specific regions
  - ControlNet for structural adjustments
  - Manual touchup if needed
```

### 6. Ethical Considerations

```
Important considerations for responsible use:

  Deepfakes and Consent:
  - Never generate realistic images of real people without consent
  - Particularly harmful: non-consensual intimate imagery
  - Some models refuse to generate specific public figures

  Copyright:
  - Training data may include copyrighted images
  - Legal status of AI-generated images is evolving
  - Some jurisdictions do not grant copyright to AI art
  - "In the style of [living artist]" is ethically questionable

  Misinformation:
  - Realistic images can be used to create fake evidence
  - Watermarking (C2PA, SynthID) helps but is imperfect
  - Context and source matter more than the image itself

  Bias:
  - Models reflect biases in training data
  - "A CEO" may default to certain demographics
  - "Beautiful" has culturally biased interpretations
  - Awareness is the first step; debiasing is ongoing work
```

### 7. Prompt Engineering Tips

```
DO:
  + Be specific about subject, style, and composition
  + Use quality modifiers ("detailed", "high quality", "sharp")
  + Specify artistic medium ("oil painting", "photograph")
  + Describe lighting ("golden hour", "studio lighting")
  + Use negative prompts for common issues

DON'T:
  - Use contradictory terms ("realistic anime photo")
  - Write paragraphs (CLIP only uses 77 tokens)
  - Expect exact spatial control from text alone
  - Assume the model understands complex spatial relationships
  - Forget negative prompts (they make a huge difference)
```

## Code Walkthrough

**Files:** `image_gen_practice.py`

The code provides a practical hands-on session:

1. **Prompt comparison**: generates the same concept with different prompt styles and quality modifiers to show how prompt engineering affects output.

2. **img2img**: takes a generated or synthetic image and transforms it with different strength values and prompts.

3. **Inpainting**: creates a masked region on an image and regenerates content within the mask.

4. **A complete pipeline**: demonstrates the draft-refine-polish workflow.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module17_diffusion_models/step05_image_generation_practice
python image_gen_practice.py
```

Requires diffusers library and 6-8 GB VRAM. Falls back to concept explanations if models are unavailable.

## Exercises

### Exercise 1: Prompt Engineering Challenge
Generate "a cat in a library" using 5 different prompt styles: photorealistic, anime, oil painting, watercolor, and pixel art. Which quality modifiers work best for each style?

### Exercise 2: img2img Strength Exploration
Take one generated image and run img2img with strengths 0.1, 0.3, 0.5, 0.7, 0.9. At what strength does the original become unrecognizable?

### Exercise 3: Inpainting Precision
Generate an image of a room. Mask just one object (e.g., a chair) and replace it with something else. How well does the model blend the new object with the existing scene?

### Exercise 4: Iterative Refinement
Start with a rough generation. Use img2img to refine it 3 times, adjusting the prompt each time. Does iterative refinement produce better results than a single high-step generation?

### Exercise 5: Negative Prompt Engineering
Take a prompt that consistently produces low-quality results. Develop a negative prompt that fixes the issues. Document which negative keywords address which artifacts.

## Key Takeaway

Image generation in practice requires both technical understanding and creative skill. Prompt engineering determines what the model generates, while img2img and inpainting provide fine-grained control over editing and refinement. The practical workflow is iterative: draft quickly, refine prompts, polish with post-processing, and edit specific regions as needed. Combined with ControlNet for spatial control and LoRA for stylistic customization, these techniques make diffusion models powerful creative tools with responsible use requiring awareness of ethical implications.
