"""
Image Generation Practice

This script demonstrates practical image generation techniques:
1. Prompt engineering comparison
2. img2img (image-to-image transformation)
3. Inpainting (editing regions of an image)
4. Complete generation pipeline
5. Falls back to detailed explanations if models unavailable

Requirements: torch, diffusers (optional), PIL, numpy
"""

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import os
import time


# ==============================================================================
# PART 1: Prompt Engineering
# ==============================================================================

def demonstrate_prompt_engineering(pipe, device):
    """Show how different prompts affect the same concept."""
    print("=" * 70)
    print("PART 1: Prompt Engineering Comparison")
    print("=" * 70)

    os.makedirs('./practice_outputs', exist_ok=True)

    concept = "a cat sitting on a windowsill"

    prompt_styles = {
        "basic": concept,
        "detailed": f"{concept}, golden hour sunlight, cozy room, plants on windowsill, warm colors",
        "photo": f"{concept}, professional photograph, DSLR, 50mm lens, shallow depth of field, bokeh",
        "painting": f"{concept}, oil painting, impressionist style, brush strokes, canvas texture, Monet",
        "quality_boost": f"{concept}, masterpiece, best quality, highly detailed, 4k, sharp focus, vivid",
    }

    negative = "blurry, low quality, ugly, distorted, deformed, bad anatomy"

    if pipe is None:
        print("\n  Pipeline not available. Showing prompt analysis.")
        for name, prompt in prompt_styles.items():
            words = prompt.split(', ')
            print(f"\n  [{name}] ({len(words)} segments):")
            print(f"    \"{prompt}\"")
        print(f"\n  Negative prompt: \"{negative}\"")
        explain_prompt_tips()
        return

    print(f"\n  Concept: \"{concept}\"")
    print(f"  Negative: \"{negative}\"")
    print(f"  Testing {len(prompt_styles)} prompt styles:")
    print("-" * 60)

    for name, prompt in prompt_styles.items():
        print(f"\n  [{name}]: \"{prompt[:60]}...\"" if len(prompt) > 60 else f"\n  [{name}]: \"{prompt}\"")
        start_time = time.time()

        with torch.no_grad():
            result = pipe(
                prompt,
                negative_prompt=negative,
                num_inference_steps=20,
                guidance_scale=7.5,
                generator=torch.Generator(device=device).manual_seed(42),
            )

        elapsed = time.time() - start_time
        output_path = f'./practice_outputs/prompt_{name}.png'
        result.images[0].save(output_path)
        print(f"  Generated in {elapsed:.1f}s -> {output_path}")


def explain_prompt_tips():
    """Explain prompt engineering without a model."""
    print("""
    Prompt Engineering Tips:

    STRUCTURE: [Subject] [Details] [Setting] [Style] [Quality]

    EFFECTIVE KEYWORDS by category:
      Quality: "masterpiece, best quality, highly detailed, 4k, sharp"
      Photo:   "photograph, DSLR, 50mm, f/1.8, bokeh, studio lighting"
      Art:     "oil painting, watercolor, digital art, concept art"
      Mood:    "warm colors, dramatic lighting, golden hour, moody"

    NEGATIVE PROMPT (what to avoid):
      "blurry, low quality, ugly, distorted, bad anatomy, watermark"

    TOKEN LIMIT: CLIP uses max 77 tokens. Front-load important words.

    ORDER MATTERS: earlier words have slightly more influence.

    GUIDANCE SCALE:
      7.5 = default (balanced)
      3-5 = more creative/diverse
      10-15 = very literal interpretation
    """)


# ==============================================================================
# PART 2: Image-to-Image (img2img)
# ==============================================================================

def demonstrate_img2img(pipe, device):
    """Show img2img transformation with different strengths."""
    print("\n" + "=" * 70)
    print("PART 2: Image-to-Image Transformation")
    print("=" * 70)

    # Create a simple input image
    input_img = Image.new('RGB', (512, 512), (135, 206, 235))
    draw = ImageDraw.Draw(input_img)
    # Simple landscape: sky, mountains, lake
    draw.polygon([(0, 300), (150, 200), (256, 250), (350, 180), (512, 280), (512, 350), (0, 350)],
                 fill=(100, 130, 100))
    draw.rectangle([0, 350, 512, 512], fill=(70, 130, 180))
    # Sun
    draw.ellipse([380, 50, 450, 120], fill=(255, 220, 100))
    input_img.save('./practice_outputs/img2img_input.png')
    print(f"\n  Input image saved: ./practice_outputs/img2img_input.png")

    if pipe is None:
        explain_img2img()
        return

    try:
        from diffusers import StableDiffusionImg2ImgPipeline
        img2img_pipe = StableDiffusionImg2ImgPipeline(**pipe.components)
    except Exception as e:
        print(f"  Could not create img2img pipeline: {e}")
        explain_img2img()
        return

    prompt = "a beautiful mountain landscape with a crystal clear lake, photorealistic, 4k"
    strengths = [0.3, 0.5, 0.7, 0.9]

    print(f"  Prompt: \"{prompt}\"")
    print(f"  Testing strengths: {strengths}")
    print("-" * 60)

    for strength in strengths:
        start_time = time.time()
        with torch.no_grad():
            result = img2img_pipe(
                prompt=prompt,
                image=input_img,
                strength=strength,
                num_inference_steps=20,
                guidance_scale=7.5,
                generator=torch.Generator(device=device).manual_seed(42),
            )
        elapsed = time.time() - start_time
        output_path = f'./practice_outputs/img2img_strength_{strength:.1f}.png'
        result.images[0].save(output_path)
        print(f"  Strength {strength:.1f}: {elapsed:.1f}s -> {output_path}")

    print("""
    Lower strength = preserve more of original structure
    Higher strength = allow more creative freedom
    Strength 1.0 = equivalent to text-to-image (ignore input)
    """)


def explain_img2img():
    """Explain img2img without a model."""
    print("""
    Image-to-Image (img2img):

    Instead of starting from pure noise, start from a noisy version
    of an existing image.

    STRENGTH parameter (0.0 to 1.0):
      0.0-0.3: Subtle changes (adjust colors, lighting, minor details)
      0.3-0.5: Moderate changes (alter textures, add/remove elements)
      0.5-0.7: Significant changes (reshape objects, change composition)
      0.7-1.0: Major transformation (original barely recognizable)
      1.0: Complete regeneration (same as text-to-image)

    How it works:
      1. Encode input image to latent space
      2. Add noise proportional to strength
      3. Denoise with text prompt conditioning
      4. Decode back to pixel space

    Practical uses:
      - Style transfer (photo -> painting)
      - Sketch to detailed illustration
      - Photo enhancement and modification
      - Generating variations of a base image
    """)


# ==============================================================================
# PART 3: Inpainting
# ==============================================================================

def demonstrate_inpainting(pipe, device):
    """Show inpainting (editing specific regions)."""
    print("\n" + "=" * 70)
    print("PART 3: Inpainting (Region-Specific Editing)")
    print("=" * 70)

    # Create a scene with something to replace
    scene = Image.new('RGB', (512, 512), (135, 206, 235))
    draw = ImageDraw.Draw(scene)
    draw.rectangle([0, 350, 512, 512], fill=(34, 139, 34))  # Ground
    draw.rectangle([100, 200, 250, 350], fill=(150, 100, 60))  # Object to replace
    draw.rectangle([350, 250, 450, 350], fill=(80, 80, 80))  # Another object
    scene.save('./practice_outputs/inpaint_original.png')

    # Create mask (white = edit, black = keep)
    mask = Image.new('L', (512, 512), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rectangle([90, 190, 260, 360], fill=255)  # Mask the object
    mask.save('./practice_outputs/inpaint_mask.png')

    print(f"  Original scene: ./practice_outputs/inpaint_original.png")
    print(f"  Mask: ./practice_outputs/inpaint_mask.png")
    print(f"  (White region in mask = area to regenerate)")

    if pipe is None:
        explain_inpainting()
        return

    try:
        from diffusers import StableDiffusionInpaintPipeline
        inpaint_pipe = StableDiffusionInpaintPipeline.from_pretrained(
            "runwayml/stable-diffusion-inpainting",
            torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32,
        ).to(device)
    except Exception as e:
        print(f"\n  Could not load inpainting model: {str(e)[:80]}")
        explain_inpainting()
        return

    inpaint_prompts = [
        "a red brick house with a chimney",
        "a tall oak tree with green leaves",
        "a blue sports car",
    ]

    print(f"\n  Replacing masked region with different prompts:")
    print("-" * 60)

    for i, prompt in enumerate(inpaint_prompts):
        print(f"  Prompt: \"{prompt}\"")
        start_time = time.time()

        with torch.no_grad():
            result = inpaint_pipe(
                prompt=prompt,
                image=scene,
                mask_image=mask,
                num_inference_steps=20,
                guidance_scale=7.5,
                generator=torch.Generator(device=device).manual_seed(42),
            )

        elapsed = time.time() - start_time
        output_path = f'./practice_outputs/inpaint_{i+1}.png'
        result.images[0].save(output_path)
        print(f"  Generated in {elapsed:.1f}s -> {output_path}")


def explain_inpainting():
    """Explain inpainting without a model."""
    print("""
    Inpainting: edit specific regions of an image

    Components:
      1. Original image: the image to edit
      2. Mask: white = regenerate, black = keep unchanged
      3. Prompt: what to generate in the masked region

    How it works:
      - Unmasked regions are kept as-is (or lightly blended)
      - Masked regions are generated fresh, conditioned on:
        a. The text prompt (what to generate)
        b. The surrounding context (for seamless blending)

    Best practices:
      - Make masks slightly larger than the region to edit
      - Use soft mask edges for better blending
      - The prompt should describe what goes IN the mask
      - Surrounding context helps the model match style/perspective
    """)


# ==============================================================================
# PART 4: Complete Pipeline
# ==============================================================================

def complete_pipeline_demo():
    """Show the full practical workflow."""
    print("\n" + "=" * 70)
    print("PART 4: Complete Practical Pipeline")
    print("=" * 70)

    print("""
    Real-world image generation workflow:

    Phase 1: EXPLORATION (5-10 minutes)
    +-------------------------------------------------+
    |  - Try 10-20 prompts with low steps (10-15)     |
    |  - Low guidance (5-7) for variety                |
    |  - Different seeds for the best composition      |
    |  - Goal: find the right prompt + seed            |
    +-------------------------------------------------+

    Phase 2: REFINEMENT (2-5 minutes)
    +-------------------------------------------------+
    |  - Use the best prompt + seed from Phase 1       |
    |  - Increase steps (25-50)                        |
    |  - Tune guidance scale (7-12)                    |
    |  - Add/refine negative prompts                   |
    |  - Try different schedulers                      |
    +-------------------------------------------------+

    Phase 3: EDITING (5-15 minutes)
    +-------------------------------------------------+
    |  - img2img for global adjustments (strength 0.3) |
    |  - Inpaint specific regions that need fixing     |
    |  - ControlNet for structural corrections          |
    |  - Multiple passes if needed                     |
    +-------------------------------------------------+

    Phase 4: POST-PROCESSING (1-2 minutes)
    +-------------------------------------------------+
    |  - Upscale (Real-ESRGAN: 2x or 4x)             |
    |  - Face restoration (if faces present)           |
    |  - Color correction / final adjustments          |
    +-------------------------------------------------+

    Tips for consistency across images:
    - Same seed = same composition (with same prompt)
    - LoRA for consistent style across multiple images
    - IP-Adapter for character consistency
    - ControlNet for pose/composition consistency
    """)


# ==============================================================================
# PART 5: Generation Settings Reference
# ==============================================================================

def settings_reference():
    """Print a reference guide for common generation settings."""
    print("\n" + "=" * 70)
    print("PART 5: Settings Reference Guide")
    print("=" * 70)

    print("""
    SCHEDULER RECOMMENDATIONS:
    +-------------------+-------+---------+----------------------------------+
    | Scheduler         | Steps | Quality | Notes                            |
    +-------------------+-------+---------+----------------------------------+
    | DPM++ 2M Karras   | 20-30 | Best    | Default recommendation           |
    | Euler             | 20-30 | Good    | Fast, reliable                   |
    | Euler Ancestral   | 25-35 | Good    | More diverse, slight randomness  |
    | DDIM              | 25-50 | Good    | Deterministic, good for img2img  |
    | LCM               |  4-8  | OK      | Speed priority                   |
    +-------------------+-------+---------+----------------------------------+

    GUIDANCE SCALE:
    +-------+---------------------------+
    | Scale | Effect                    |
    +-------+---------------------------+
    | 1-3   | Very creative, loose      |
    | 3-5   | Creative, somewhat guided |
    | 5-7   | Balanced                  |
    | 7-10  | Strong guidance (default) |
    | 10-15 | Very literal              |
    | 15+   | Risk of oversaturation    |
    +-------+---------------------------+

    IMG2IMG STRENGTH:
    +----------+-----------------------------+
    | Strength | Effect                      |
    +----------+-----------------------------+
    | 0.1-0.3  | Minor adjustments           |
    | 0.3-0.5  | Moderate transformation     |
    | 0.5-0.7  | Significant changes         |
    | 0.7-0.9  | Major reconstruction        |
    | 0.9-1.0  | Near-total regeneration     |
    +----------+-----------------------------+

    RESOLUTION (SD 1.5):
    +----------+------+-----------------------------+
    | Size     | Ratio| Notes                       |
    +----------+------+-----------------------------+
    | 512x512  | 1:1  | Default, fastest            |
    | 512x768  | 2:3  | Portrait                    |
    | 768x512  | 3:2  | Landscape                   |
    | 640x640  | 1:1  | Slightly better than 512    |
    +----------+------+-----------------------------+

    RESOLUTION (SDXL):
    +----------+------+-----------------------------+
    | 1024x1024| 1:1  | Default                     |
    | 896x1152 | ~3:4 | Portrait                    |
    | 1152x896 | ~4:3 | Landscape                   |
    +----------+------+-----------------------------+
    """)


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print("IMAGE GENERATION PRACTICE")
    print("=" * 70)
    print("Hands-on techniques for practical image generation")
    print()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Try to load pipeline
    pipe = None
    try:
        from diffusers import StableDiffusionPipeline
        pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32,
        ).to(device)
        print("Stable Diffusion pipeline loaded!")
    except Exception as e:
        print(f"Could not load pipeline: {str(e)[:80]}")
        print("Running in explanation mode (no image generation).")

    os.makedirs('./practice_outputs', exist_ok=True)

    # Part 1: Prompt engineering
    demonstrate_prompt_engineering(pipe, device)

    # Part 2: img2img
    demonstrate_img2img(pipe, device)

    # Part 3: Inpainting
    demonstrate_inpainting(pipe, device)

    # Part 4: Complete pipeline
    complete_pipeline_demo()

    # Part 5: Settings reference
    settings_reference()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
    Key takeaways:

    1. PROMPT ENGINEERING: structure matters. Subject + details + style
       + quality modifiers. Negative prompts fix common issues.

    2. IMG2IMG: transform existing images. Strength controls how much
       to preserve (0.3 = subtle, 0.7 = major changes).

    3. INPAINTING: edit specific regions with a mask. The model matches
       context for seamless blending.

    4. WORKFLOW: explore (many quick drafts) -> refine (best prompt) ->
       edit (fix details) -> post-process (upscale, restore).

    5. SETTINGS: DPM++ 2M at 20-30 steps, guidance 7.5 is a solid default.
       Adjust based on the specific need (speed vs quality vs creativity).
    """)
