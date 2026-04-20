"""
ControlNet and Adapters Demo

This script demonstrates:
1. Edge detection for ControlNet input
2. ControlNet-guided image generation (if models available)
3. Control strength parameter effects
4. Concept explanations for LoRA, IP-Adapter, DreamBooth

Requirements: torch, diffusers, PIL, numpy
Optional: controlnet-aux, opencv-python
"""

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import os
import time


# ==============================================================================
# PART 1: Edge Detection (ControlNet Input)
# ==============================================================================

def simple_canny_edges(image, low_threshold=50, high_threshold=150):
    """
    Simple edge detection using PIL (no OpenCV required).
    For real usage, use cv2.Canny or controlnet_aux processors.
    """
    # Convert to grayscale
    gray = image.convert('L')

    # Apply edge detection via PIL filters
    edges = gray.filter(ImageFilter.FIND_EDGES)

    # Threshold to binary
    edge_array = np.array(edges)
    binary = np.zeros_like(edge_array)
    binary[edge_array > low_threshold] = 255

    return Image.fromarray(binary).convert('RGB')


def create_edge_maps():
    """Create sample images and extract their edge maps."""
    print("=" * 70)
    print("PART 1: Creating Edge Maps for ControlNet")
    print("=" * 70)

    os.makedirs('./controlnet_outputs', exist_ok=True)

    # Create a simple scene image
    print("\n  Creating sample images and edge maps...")

    # Image 1: Simple house scene
    img1 = Image.new('RGB', (512, 512), (135, 206, 235))
    draw = ImageDraw.Draw(img1)
    # Ground
    draw.rectangle([0, 380, 512, 512], fill=(34, 139, 34))
    # House body
    draw.rectangle([150, 250, 350, 380], fill=(200, 150, 100))
    # Roof (triangle approximated as polygon)
    draw.polygon([(130, 250), (250, 150), (370, 250)], fill=(150, 50, 50))
    # Door
    draw.rectangle([220, 310, 280, 380], fill=(100, 60, 30))
    # Windows
    draw.rectangle([170, 280, 210, 320], fill=(200, 220, 255))
    draw.rectangle([290, 280, 330, 320], fill=(200, 220, 255))
    # Sun
    draw.ellipse([400, 40, 470, 110], fill=(255, 255, 0))

    img1.save('./controlnet_outputs/scene_original.png')
    edges1 = simple_canny_edges(img1)
    edges1.save('./controlnet_outputs/scene_edges.png')
    print(f"    Scene: saved original and edge map")

    # Image 2: Portrait-like composition
    img2 = Image.new('RGB', (512, 512), (200, 200, 200))
    draw2 = ImageDraw.Draw(img2)
    # Head (oval)
    draw2.ellipse([180, 80, 330, 280], fill=(220, 180, 160))
    # Body
    draw2.rectangle([170, 280, 340, 500], fill=(50, 50, 150))
    # Eyes
    draw2.ellipse([210, 160, 240, 185], fill=(50, 50, 50))
    draw2.ellipse([270, 160, 300, 185], fill=(50, 50, 50))
    # Mouth
    draw2.arc([230, 200, 280, 240], start=0, end=180, fill=(200, 50, 50), width=2)

    img2.save('./controlnet_outputs/portrait_original.png')
    edges2 = simple_canny_edges(img2)
    edges2.save('./controlnet_outputs/portrait_edges.png')
    print(f"    Portrait: saved original and edge map")

    print("""
    Edge maps serve as spatial conditioning for ControlNet:
    - White pixels = edges (where the model should place boundaries)
    - Black pixels = no constraint (model fills freely)

    The TEXT prompt determines WHAT to generate.
    The EDGE MAP determines WHERE to place it.
    """)

    return [(img1, edges1, "house scene"), (img2, edges2, "portrait")]


# ==============================================================================
# PART 2: ControlNet Generation
# ==============================================================================

def run_controlnet(images_and_edges, device):
    """Run ControlNet-guided generation if models are available."""
    print("\n" + "=" * 70)
    print("PART 2: ControlNet-Guided Generation")
    print("=" * 70)

    try:
        from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
        from diffusers import UniPCMultistepScheduler
    except ImportError:
        print("\n  diffusers library not available.")
        print("  Install: pip install diffusers accelerate transformers")
        explain_controlnet_concept()
        return

    # Try loading ControlNet
    print("\n  Loading ControlNet (Canny edge) model...")
    try:
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/sd-controlnet-canny",
            torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32,
        )
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            controlnet=controlnet,
            torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32,
        )
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        pipe = pipe.to(device)
        print("  ControlNet pipeline loaded successfully!")
    except Exception as e:
        print(f"  Could not load ControlNet: {str(e)[:100]}")
        explain_controlnet_concept()
        return

    # Generate with ControlNet
    prompts = {
        "house scene": [
            "a cozy wooden cabin in autumn, warm lighting, detailed",
            "a futuristic glass house, sci-fi, neon lights",
            "a medieval castle, stone walls, fantasy art",
        ],
        "portrait": [
            "a portrait of a young woman, professional photography",
            "a robot face, metallic, sci-fi concept art",
            "an oil painting portrait, renaissance style",
        ]
    }

    for original, edges, name in images_and_edges:
        if name not in prompts:
            continue

        print(f"\n  --- {name} (same edges, different prompts) ---")

        for i, prompt in enumerate(prompts[name]):
            print(f"    Prompt: \"{prompt}\"")
            start_time = time.time()

            try:
                with torch.no_grad():
                    result = pipe(
                        prompt,
                        image=edges,
                        num_inference_steps=20,
                        guidance_scale=7.5,
                        controlnet_conditioning_scale=0.8,
                        generator=torch.Generator(device=device).manual_seed(42 + i),
                    )

                elapsed = time.time() - start_time
                output_path = f'./controlnet_outputs/{name.replace(" ", "_")}_{i+1}.png'
                result.images[0].save(output_path)
                print(f"    Generated in {elapsed:.1f}s, saved: {output_path}")
            except Exception as e:
                print(f"    Generation failed: {str(e)[:80]}")

    # Control strength comparison
    print(f"\n  --- Control Strength Comparison ---")
    _, edges, _ = images_and_edges[0]
    prompt = "a beautiful house in a garden, detailed, high quality"

    for strength in [0.0, 0.3, 0.5, 0.8, 1.0, 1.5]:
        try:
            with torch.no_grad():
                result = pipe(
                    prompt,
                    image=edges,
                    num_inference_steps=20,
                    guidance_scale=7.5,
                    controlnet_conditioning_scale=strength,
                    generator=torch.Generator(device=device).manual_seed(42),
                )
            output_path = f'./controlnet_outputs/strength_{strength:.1f}.png'
            result.images[0].save(output_path)
            print(f"    Strength {strength:.1f}: saved {output_path}")
        except Exception as e:
            print(f"    Strength {strength:.1f}: failed")


def explain_controlnet_concept():
    """Explain ControlNet without running models."""
    print("""
    ControlNet Architecture:

    1. COPIES the U-Net encoder (trainable copy)
    2. Takes spatial condition (edge map, depth, pose) as input
    3. Connected to original U-Net via ZERO CONVOLUTIONS
       (initialized to output zeros, so no effect at start)
    4. Original U-Net stays FROZEN

    Zero Convolution Trick:
    - At initialization: ControlNet output = 0 (no effect)
    - Training gradually increases influence
    - Preserves pre-trained model quality throughout training

    Usage:
    - conditioning_scale = 0.0: ignore control (text only)
    - conditioning_scale = 0.5: moderate spatial guidance
    - conditioning_scale = 1.0: strong spatial guidance
    - conditioning_scale > 1.0: extreme (may cause artifacts)
    """)


# ==============================================================================
# PART 3: Adapter Concepts
# ==============================================================================

def explain_adapters():
    """Explain LoRA, IP-Adapter, Textual Inversion, DreamBooth."""
    print("\n" + "=" * 70)
    print("PART 3: Adapter Techniques for Diffusion Models")
    print("=" * 70)

    print("""
    --- LoRA (Low-Rank Adaptation) ---

    Same concept as LLM LoRA, applied to U-Net attention layers:
      W' = W + B * A    (W frozen, B and A trainable, rank r = 4-64)

    Applied to: self-attention and cross-attention Q, K, V matrices
    Training data: 20-200 images of target style/subject
    File size: 10-200 MB
    Training time: minutes to hours on consumer GPU

    Loading in code:
      pipe.load_lora_weights("path/to/lora.safetensors")
      pipe.fuse_lora(lora_scale=0.8)  # control influence

    Common LoRA types:
    - Style LoRA: train on art style (e.g., watercolor, pixel art)
    - Character LoRA: train on specific character
    - Concept LoRA: train on specific object type

    --- IP-Adapter (Image Prompt Adapter) ---

    Use a reference IMAGE instead of (or alongside) text:
      Reference Image -> [CLIP Image Encoder] -> image_emb
      image_emb -> [Learned Projection] -> additional cross-attention tokens

    Use cases: style transfer, character consistency, composition reference
    File size: ~100 MB (projection weights only)

    Code:
      pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models")
      pipe(prompt, ip_adapter_image=reference_img)

    --- Textual Inversion ---

    Learn a new embedding vector for a concept (3-5 images):
      Concept "my dog" -> new token <mydog> with learned embedding
      Usage: "a photo of <mydog> at the beach"

    Only trains: ONE embedding vector (~768 floats, ~4 KB)
    Everything else frozen.
    Quality: limited (cannot capture fine details)

    --- DreamBooth ---

    Fine-tune the ENTIRE model for a specific subject:
      Input: 5-30 images + regularization images
      Training: update U-Net + text encoder
      Output: full model or LoRA weights

    Prior preservation loss: also generates class images during training
    to prevent catastrophic forgetting.
    Best quality for specific subjects, most expensive to train.

    --- Comparison ---

    Technique         | Params Trained | Images Needed | Quality   | Size
    ------------------|---------------|---------------|-----------|--------
    Textual Inversion | 768 floats    | 3-5           | Basic     | 4 KB
    LoRA              | ~1-50M        | 20-200        | Good      | 10-200MB
    IP-Adapter        | ~50M          | 0 (runtime)   | Style     | 100 MB
    DreamBooth        | All (~860M)   | 5-30          | Best      | 2-5 GB
    DreamBooth+LoRA   | ~1-50M        | 5-30          | Very good | 50-200MB
    ControlNet        | ~360M         | Task pairs    | Spatial   | 1.5 GB
    """)


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print("CONTROLNET AND ADAPTERS DEMO")
    print("=" * 70)
    print("Controlling image generation with spatial and stylistic conditioning")
    print()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Part 1: Create edge maps
    images_and_edges = create_edge_maps()

    # Part 2: ControlNet generation
    run_controlnet(images_and_edges, device)

    # Part 3: Adapter concepts
    explain_adapters()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
    Key takeaways:

    1. CONTROLNET adds spatial conditioning (edges, depth, pose) to
       Stable Diffusion via a copied encoder with zero convolutions.

    2. ZERO CONVOLUTIONS ensure ControlNet starts with no effect,
       preserving the pre-trained model's quality during training.

    3. LORA efficiently fine-tunes style/subject with small adapter
       matrices in attention layers (10-200 MB vs 2-5 GB full model).

    4. IP-ADAPTER conditions on reference images for style transfer
       and character consistency.

    5. DREAMBOOTH gives best subject fidelity by fine-tuning the
       entire model on 5-30 images.

    6. These techniques are COMBINABLE: ControlNet for spatial control
       + LoRA for style + text prompt for content.
    """)
