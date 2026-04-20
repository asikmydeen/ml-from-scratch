"""
Stable Diffusion Demo

This script demonstrates:
1. Loading and running Stable Diffusion (or a small variant)
2. Text-to-image generation
3. Effect of guidance scales and schedulers
4. Negative prompts
5. Pipeline internals exploration

Requirements: torch, diffusers, transformers, accelerate
"""

import torch
import time
import os


def check_dependencies():
    """Check if required libraries are available."""
    available = {}
    try:
        import diffusers
        available['diffusers'] = diffusers.__version__
    except ImportError:
        available['diffusers'] = None
    try:
        import transformers
        available['transformers'] = transformers.__version__
    except ImportError:
        available['transformers'] = None
    return available


# ==============================================================================
# PART 1: Load Pipeline
# ==============================================================================

def load_pipeline(device):
    """Load a Stable Diffusion pipeline."""
    print("=" * 70)
    print("PART 1: Loading Stable Diffusion Pipeline")
    print("=" * 70)

    deps = check_dependencies()
    print(f"\n  diffusers: {deps['diffusers'] or 'NOT INSTALLED'}")
    print(f"  transformers: {deps['transformers'] or 'NOT INSTALLED'}")

    if not deps['diffusers']:
        print("\n  diffusers library not installed.")
        print("  Install with: pip install diffusers accelerate transformers")
        return None

    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

    # Try loading a small model first
    model_options = [
        "stabilityai/stable-diffusion-2-1-base",
        "runwayml/stable-diffusion-v1-5",
        "CompVis/stable-diffusion-v1-4",
    ]

    pipe = None
    for model_id in model_options:
        try:
            print(f"\n  Trying to load: {model_id}")
            pipe = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32,
            )
            pipe = pipe.to(device)
            print(f"  Successfully loaded: {model_id}")
            break
        except Exception as e:
            print(f"  Could not load {model_id}: {str(e)[:80]}")
            continue

    if pipe is None:
        print("\n  Could not load any Stable Diffusion model.")
        print("  This may be due to network issues or insufficient disk space.")
        return None

    # Show pipeline components
    print(f"\n  Pipeline Components:")
    print(f"    Text Encoder: {type(pipe.text_encoder).__name__}")
    print(f"    U-Net: {type(pipe.unet).__name__}")
    print(f"    VAE: {type(pipe.vae).__name__}")
    print(f"    Scheduler: {type(pipe.scheduler).__name__}")

    # Parameter counts
    unet_params = sum(p.numel() for p in pipe.unet.parameters())
    vae_params = sum(p.numel() for p in pipe.vae.parameters())
    text_params = sum(p.numel() for p in pipe.text_encoder.parameters())
    print(f"\n  Parameter counts:")
    print(f"    U-Net: {unet_params/1e6:.0f}M")
    print(f"    VAE: {vae_params/1e6:.0f}M")
    print(f"    Text Encoder: {text_params/1e6:.0f}M")
    print(f"    Total: {(unet_params + vae_params + text_params)/1e6:.0f}M")

    return pipe


# ==============================================================================
# PART 2: Text-to-Image Generation
# ==============================================================================

def generate_images(pipe, device):
    """Generate images from text prompts."""
    print("\n" + "=" * 70)
    print("PART 2: Text-to-Image Generation")
    print("=" * 70)

    if pipe is None:
        print("  Pipeline not available. Skipping generation.")
        return

    os.makedirs('./outputs', exist_ok=True)

    prompts = [
        "a beautiful sunset over mountains, digital art",
        "a robot reading a book in a library, concept art",
        "a cat wearing a tiny hat, photorealistic",
    ]

    print(f"\nGenerating {len(prompts)} images (20 steps, guidance=7.5)...")
    print("-" * 60)

    for i, prompt in enumerate(prompts):
        print(f"\n  Prompt {i+1}: \"{prompt}\"")
        start_time = time.time()

        with torch.no_grad():
            result = pipe(
                prompt,
                num_inference_steps=20,
                guidance_scale=7.5,
                generator=torch.Generator(device=device).manual_seed(42),
            )

        elapsed = time.time() - start_time
        image = result.images[0]

        output_path = f'./outputs/generated_{i+1}.png'
        image.save(output_path)

        print(f"  Size: {image.size}")
        print(f"  Time: {elapsed:.1f}s")
        print(f"  Saved: {output_path}")


# ==============================================================================
# PART 3: Guidance Scale Comparison
# ==============================================================================

def guidance_scale_comparison(pipe, device):
    """Show effect of different guidance scales."""
    print("\n" + "=" * 70)
    print("PART 3: Classifier-Free Guidance Scale Comparison")
    print("=" * 70)

    if pipe is None:
        print("  Pipeline not available. Showing concept explanation.")
        explain_guidance_concept()
        return

    prompt = "a castle on a floating island, fantasy art"
    scales = [1.0, 3.0, 7.5, 15.0]

    print(f"\n  Prompt: \"{prompt}\"")
    print(f"  Testing guidance scales: {scales}")
    print("-" * 60)

    for scale in scales:
        start_time = time.time()
        with torch.no_grad():
            result = pipe(
                prompt,
                num_inference_steps=20,
                guidance_scale=scale,
                generator=torch.Generator(device=device).manual_seed(42),
            )
        elapsed = time.time() - start_time
        image = result.images[0]

        output_path = f'./outputs/guidance_{scale:.1f}.png'
        image.save(output_path)

        print(f"  Scale {scale:5.1f}: {elapsed:.1f}s, saved {output_path}")

    print("""
    Expected observations:
    - Scale 1.0: diverse but may not match prompt well
    - Scale 3.0: balanced, good diversity and relevance
    - Scale 7.5: default, strong prompt adherence
    - Scale 15.0: very literal, may be oversaturated
    """)


def explain_guidance_concept():
    """Explain guidance scale without running the model."""
    print("""
    Classifier-Free Guidance (CFG):

    noise_pred = noise_uncond + scale * (noise_cond - noise_uncond)

    Scale 1.0: no amplification (same as unconditioned + conditioned)
    Scale 7.5: standard (good balance of quality and diversity)
    Scale 15+: extreme (very literal interpretation, risk of artifacts)

    Higher scale = stronger text influence on generation.
    The model runs TWICE per step: once with text, once without.
    The difference is amplified by the guidance scale.
    """)


# ==============================================================================
# PART 4: Scheduler Comparison
# ==============================================================================

def scheduler_comparison(pipe, device):
    """Compare different schedulers/samplers."""
    print("\n" + "=" * 70)
    print("PART 4: Scheduler Comparison")
    print("=" * 70)

    if pipe is None:
        explain_schedulers()
        return

    from diffusers import (
        DDPMScheduler,
        DDIMScheduler,
        EulerDiscreteScheduler,
        DPMSolverMultistepScheduler,
    )

    prompt = "a peaceful garden with a fountain, watercolor"

    schedulers = {
        'DDPM (50 steps)': (DDPMScheduler, 50),
        'DDIM (20 steps)': (DDIMScheduler, 20),
        'Euler (20 steps)': (EulerDiscreteScheduler, 20),
        'DPM++ 2M (20 steps)': (DPMSolverMultistepScheduler, 20),
    }

    print(f"\n  Prompt: \"{prompt}\"")
    print(f"  Comparing {len(schedulers)} schedulers")
    print("-" * 60)

    original_scheduler = pipe.scheduler

    for name, (sched_cls, steps) in schedulers.items():
        try:
            pipe.scheduler = sched_cls.from_config(pipe.scheduler.config)

            start_time = time.time()
            with torch.no_grad():
                result = pipe(
                    prompt,
                    num_inference_steps=steps,
                    guidance_scale=7.5,
                    generator=torch.Generator(device=device).manual_seed(42),
                )
            elapsed = time.time() - start_time

            safe_name = name.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'plus')
            output_path = f'./outputs/scheduler_{safe_name}.png'
            result.images[0].save(output_path)

            print(f"  {name:25s}: {elapsed:.1f}s, saved {output_path}")
        except Exception as e:
            print(f"  {name:25s}: Failed ({str(e)[:50]})")

    pipe.scheduler = original_scheduler


def explain_schedulers():
    """Explain scheduler concepts without running models."""
    print("""
    Schedulers control HOW the denoising happens:

    DDPM (Denoising Diffusion Probabilistic Models):
      - Original method. Stochastic. Typically 1000 steps.
      - Slow but theoretically well-grounded.

    DDIM (Denoising Diffusion Implicit Models):
      - Deterministic variant. Same image from same seed.
      - Can skip steps: 50-100 steps instead of 1000.

    Euler:
      - First-order ODE solver. Fast and simple.
      - Good quality at 20-30 steps.

    DPM++ 2M (Karras):
      - Second-order solver. Best quality per step.
      - 20 steps often sufficient for great results.

    LCM (Latent Consistency Model):
      - Distilled from diffusion model. 4-8 steps.
      - Fastest, slight quality tradeoff.
    """)


# ==============================================================================
# PART 5: Negative Prompts
# ==============================================================================

def negative_prompt_demo(pipe, device):
    """Demonstrate negative prompts."""
    print("\n" + "=" * 70)
    print("PART 5: Negative Prompts")
    print("=" * 70)

    if pipe is None:
        print("""
    Negative prompts tell the model what to AVOID:

    Positive: "a portrait of a person, professional photo"
    Negative: "blurry, low quality, distorted, ugly"

    Implementation: the negative prompt replaces the unconditional
    prediction in classifier-free guidance:

    noise = noise_neg + scale * (noise_pos - noise_neg)

    Common negative prompts:
    - Quality: "blurry, low quality, jpeg artifacts, pixelated"
    - Style: "cartoon, anime, painting" (if you want realism)
    - Content: "text, watermark, signature, border"
        """)
        return

    prompt = "a portrait photograph of a woman"

    neg_prompts = {
        'none': "",
        'quality': "blurry, low quality, ugly, distorted",
        'detailed': "blurry, low quality, ugly, distorted, deformed, bad anatomy, watermark",
    }

    print(f"\n  Positive prompt: \"{prompt}\"")
    print("-" * 60)

    for label, neg_prompt in neg_prompts.items():
        neg_display = neg_prompt if neg_prompt else "(empty)"
        print(f"\n  Negative [{label}]: {neg_display}")

        start_time = time.time()
        with torch.no_grad():
            result = pipe(
                prompt,
                negative_prompt=neg_prompt if neg_prompt else None,
                num_inference_steps=20,
                guidance_scale=7.5,
                generator=torch.Generator(device=device).manual_seed(42),
            )
        elapsed = time.time() - start_time

        output_path = f'./outputs/negative_{label}.png'
        result.images[0].save(output_path)
        print(f"  Time: {elapsed:.1f}s, saved {output_path}")


# ==============================================================================
# PART 6: Pipeline Internals
# ==============================================================================

def explore_internals(pipe, device):
    """Explore the internals of the Stable Diffusion pipeline."""
    print("\n" + "=" * 70)
    print("PART 6: Pipeline Internals")
    print("=" * 70)

    if pipe is None:
        explain_internals()
        return

    prompt = "a cat"

    # Step 1: Text encoding
    print("\n  Step 1: Text Encoding")
    text_inputs = pipe.tokenizer(
        prompt, return_tensors="pt", padding="max_length",
        max_length=pipe.tokenizer.model_max_length, truncation=True
    )
    text_input_ids = text_inputs.input_ids.to(device)

    with torch.no_grad():
        text_embeddings = pipe.text_encoder(text_input_ids)[0]

    print(f"    Tokenized prompt: {text_input_ids.shape} (token IDs)")
    print(f"    Text embeddings: {text_embeddings.shape}")
    print(f"    (77 tokens max, each embedded as {text_embeddings.shape[-1]}-dim vector)")

    # Step 2: Latent space dimensions
    print(f"\n  Step 2: Latent Space")
    latent_channels = pipe.unet.config.in_channels
    print(f"    U-Net input channels: {latent_channels}")
    print(f"    For 512x512 image: latent is 64x64x{latent_channels} = {64*64*latent_channels:,} values")
    print(f"    Pixel space equivalent: 512x512x3 = {512*512*3:,} values")
    print(f"    Compression ratio: {512*512*3 / (64*64*latent_channels):.1f}x")

    # Step 3: Generate a random latent and decode it
    print(f"\n  Step 3: Decoding a Random Latent")
    random_latent = torch.randn(1, latent_channels, 64, 64, device=device, dtype=text_embeddings.dtype)
    with torch.no_grad():
        random_image = pipe.vae.decode(random_latent / pipe.vae.config.scaling_factor).sample

    random_image = (random_image / 2 + 0.5).clamp(0, 1)
    print(f"    Random latent: {random_latent.shape}")
    print(f"    Decoded image: {random_image.shape}")
    print(f"    (Random latent = random noise image -- diffusion's job is to denoise it)")


def explain_internals():
    """Explain pipeline internals without a loaded model."""
    print("""
    Stable Diffusion Pipeline Internals:

    Step 1: TEXT ENCODING
      "a cat sitting on a mat" -> [Tokenizer] -> token IDs (77 max)
      token IDs -> [CLIP Text Encoder] -> embeddings (77 x 768)

    Step 2: LATENT SPACE
      512x512x3 image -> [VAE Encoder] -> 64x64x4 latent
      Compression: 786K values -> 16K values (48x smaller)

    Step 3: DIFFUSION (in latent space)
      noise (64x64x4) -> [U-Net + cross-attention] x N steps -> clean latent
      U-Net receives: noisy latent + timestep + text embeddings
      Cross-attention connects image features to text at each layer

    Step 4: DECODING
      clean latent (64x64x4) -> [VAE Decoder] -> image (512x512x3)
    """)


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print("STABLE DIFFUSION DEMO")
    print("=" * 70)
    print("Exploring latent diffusion models for text-to-image generation")
    print()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_mem / 1e9
        print(f"VRAM: {vram:.1f} GB")

    # Load pipeline
    pipe = load_pipeline(device)

    # Generate images
    generate_images(pipe, device)

    # Guidance scale comparison
    guidance_scale_comparison(pipe, device)

    # Scheduler comparison
    scheduler_comparison(pipe, device)

    # Negative prompts
    negative_prompt_demo(pipe, device)

    # Pipeline internals
    explore_internals(pipe, device)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
    Key takeaways:

    1. LATENT DIFFUSION: work in compressed latent space (48x smaller),
       making diffusion practical for high-resolution images.

    2. THREE COMPONENTS: VAE (compress/decompress), CLIP text encoder
       (understand prompts), U-Net (denoise conditioned on text).

    3. GUIDANCE SCALE: amplifies text conditioning. Default 7.5.
       Higher = more literal, lower = more creative.

    4. SCHEDULERS: different denoising strategies. DPM++ 2M and Euler
       are fast (20 steps). DDPM is slow but foundational.

    5. NEGATIVE PROMPTS: steer away from undesired attributes by
       replacing unconditional prediction with negative text.
    """)
