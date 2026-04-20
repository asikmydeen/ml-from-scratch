"""
Vision-Language Models Demo

This script demonstrates:
1. CLIP for zero-shot image classification
2. CLIP similarity matrix between images and text descriptions
3. CLIP embedding space analysis
4. Image search with text queries

Requirements: torch, torchvision, transformers, PIL, numpy
"""

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import numpy as np
from PIL import Image, ImageDraw
import time
import os

# ==============================================================================
# PART 1: Load CLIP Model
# ==============================================================================

def load_clip_model(device):
    """Load CLIP model from transformers library."""
    print("=" * 70)
    print("PART 1: Loading CLIP Model")
    print("=" * 70)

    try:
        from transformers import CLIPModel, CLIPProcessor

        print("\nLoading CLIP (openai/clip-vit-base-patch32)...")
        model_name = "openai/clip-vit-base-patch32"
        model = CLIPModel.from_pretrained(model_name).to(device)
        processor = CLIPProcessor.from_pretrained(model_name)

        total_params = sum(p.numel() for p in model.parameters())
        print(f"Model loaded successfully!")
        print(f"Total parameters: {total_params:,}")
        print(f"Embedding dimension: {model.config.projection_dim}")

        print("""
    How CLIP works:
    1. Image Encoder (ViT-B/32): converts images to 512-dim vectors
    2. Text Encoder (Transformer): converts text to 512-dim vectors
    3. Both encoders produce vectors in the SAME embedding space
    4. Similar images and texts have high cosine similarity

    CLIP was trained on 400M image-text pairs from the internet.
    It learned to match images with their descriptions.
        """)

        return model, processor, True

    except ImportError:
        print("\ntransformers library not available.")
        print("Falling back to torchvision CLIP-like features.")
        return None, None, False


# ==============================================================================
# PART 2: Create Test Images
# ==============================================================================

def create_test_images():
    """Create synthetic test images and also load CIFAR-10 samples."""
    print("\n" + "=" * 70)
    print("PART 2: Preparing Test Images")
    print("=" * 70)

    os.makedirs('./test_images', exist_ok=True)
    images = {}

    # Create synthetic images with clear visual content
    # Image 1: Red circle (like an apple or ball)
    img = Image.new('RGB', (224, 224), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([50, 50, 174, 174], fill=(255, 0, 0))
    images['red_circle'] = img

    # Image 2: Blue rectangle (like a book or screen)
    img = Image.new('RGB', (224, 224), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 60, 184, 164], fill=(0, 0, 200))
    images['blue_rectangle'] = img

    # Image 3: Green triangle-ish (like a tree)
    img = Image.new('RGB', (224, 224), (135, 206, 235))
    draw = ImageDraw.Draw(img)
    draw.polygon([(112, 30), (30, 180), (194, 180)], fill=(34, 139, 34))
    draw.rectangle([95, 180, 130, 210], fill=(139, 69, 19))  # trunk
    images['tree'] = img

    # Image 4: Night sky (dark with dots)
    img = Image.new('RGB', (224, 224), (10, 10, 40))
    draw = ImageDraw.Draw(img)
    np.random.seed(42)
    for _ in range(30):
        x, y = np.random.randint(10, 214), np.random.randint(10, 214)
        size = np.random.randint(1, 4)
        draw.ellipse([x, y, x+size, y+size], fill=(255, 255, 200))
    draw.ellipse([150, 30, 200, 80], fill=(255, 255, 200))  # moon
    images['night_sky'] = img

    # Image 5: Sunset (gradient)
    img = Image.new('RGB', (224, 224), (0, 0, 0))
    pixels = img.load()
    for y in range(224):
        r = int(255 * max(0, 1 - y / 112))
        g = int(140 * max(0, 1 - y / 150))
        b = int(80 * max(0, 0.5 - y / 224))
        for x in range(224):
            pixels[x, y] = (r, g, max(b, 30))
    images['sunset'] = img

    # Save images
    for name, img in images.items():
        img.save(f'./test_images/{name}.png')

    print(f"Created {len(images)} test images:")
    for name in images:
        print(f"  - {name} (224x224)")

    # Also load some CIFAR-10 images
    print("\nLoading CIFAR-10 samples for real-image testing...")
    try:
        testset = torchvision.datasets.CIFAR10(
            root='./data', train=False, download=True,
            transform=transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ])
        )
        cifar_classes = ('airplane', 'automobile', 'bird', 'cat', 'deer',
                         'dog', 'frog', 'horse', 'ship', 'truck')

        # Get one image per class
        for img_tensor, label in testset:
            cls_name = cifar_classes[label]
            if f'cifar_{cls_name}' not in images:
                # Convert tensor to PIL
                pil_img = transforms.ToPILImage()(img_tensor)
                images[f'cifar_{cls_name}'] = pil_img
            if len(images) >= len(cifar_classes) + 5:
                break

        print(f"Added {len(images) - 5} CIFAR-10 samples")
    except Exception as e:
        print(f"Could not load CIFAR-10: {e}")

    return images


# ==============================================================================
# PART 3: Zero-Shot Classification with CLIP
# ==============================================================================

def zero_shot_classification(model, processor, images, device):
    """Use CLIP for zero-shot image classification."""
    print("\n" + "=" * 70)
    print("PART 3: Zero-Shot Classification with CLIP")
    print("=" * 70)

    print("""
    Zero-shot classification: classify images into categories the model
    was NEVER specifically trained on. We just describe the categories
    in text and let CLIP match images to descriptions.
    """)

    # Define text labels (prompts)
    categories = [
        "a photo of a red ball",
        "a photo of a blue rectangle",
        "a photo of a green tree",
        "a photo of a night sky with stars",
        "a photo of a sunset",
        "a photo of an airplane",
        "a photo of a car",
        "a photo of a bird",
        "a photo of a cat",
        "a photo of a dog",
    ]

    # Select a subset of images to classify
    test_images = {}
    for key in ['red_circle', 'tree', 'night_sky', 'sunset']:
        if key in images:
            test_images[key] = images[key]
    for key in images:
        if key.startswith('cifar_') and len(test_images) < 8:
            test_images[key] = images[key]

    print(f"Classifying {len(test_images)} images into {len(categories)} categories")
    print("-" * 60)

    for img_name, image in test_images.items():
        # Process image and text
        inputs = processor(
            text=categories,
            images=image,
            return_tensors="pt",
            padding=True
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Get CLIP similarity scores
        with torch.no_grad():
            outputs = model(**inputs)
            # logits_per_image has shape (1, num_categories)
            logits = outputs.logits_per_image
            probs = logits.softmax(dim=1)

        probs_np = probs[0].cpu().numpy()

        # Get top 3 predictions
        top_indices = probs_np.argsort()[-3:][::-1]

        print(f"\n  Image: {img_name}")
        for rank, idx in enumerate(top_indices):
            bar = "#" * int(probs_np[idx] * 40)
            print(f"    {rank+1}. {categories[idx]:40s} {probs_np[idx]:.3f} {bar}")


# ==============================================================================
# PART 4: CLIP Similarity Matrix
# ==============================================================================

def clip_similarity_matrix(model, processor, images, device):
    """Visualize similarity between images and text descriptions."""
    print("\n" + "=" * 70)
    print("PART 4: Image-Text Similarity Matrix")
    print("=" * 70)

    # Select images and texts
    img_names = [k for k in ['red_circle', 'blue_rectangle', 'tree', 'night_sky', 'sunset']
                 if k in images]
    texts = [
        "a red circle on white background",
        "a blue rectangle",
        "a green tree",
        "night sky with moon and stars",
        "an orange sunset",
    ]

    img_list = [images[name] for name in img_names]

    print(f"\nComputing similarity between {len(img_list)} images and {len(texts)} texts")

    # Encode all images
    image_features = []
    for img in img_list:
        inputs = processor(images=img, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            img_feat = model.get_image_features(**inputs)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        image_features.append(img_feat)
    image_features = torch.cat(image_features, dim=0)

    # Encode all texts
    text_inputs = processor(text=texts, return_tensors="pt", padding=True)
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    with torch.no_grad():
        text_features = model.get_text_features(**text_inputs)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    # Compute similarity matrix
    similarity = (image_features @ text_features.T).cpu().numpy()

    # Print matrix
    print("\nSimilarity Matrix (rows=images, cols=texts):")
    print("  (Higher values = more similar)")
    print()

    # Header
    header = "                 "
    for i, text in enumerate(texts):
        header += f" T{i+1:d}   "
    print(header)
    print("                 " + "-" * (7 * len(texts)))

    for i, name in enumerate(img_names):
        row = f"  {name:15s}|"
        for j in range(len(texts)):
            val = similarity[i][j]
            # Highlight diagonal (expected matches)
            marker = " *" if i == j else "  "
            row += f" {val:.2f}{marker}"
        print(row)

    print("\n  * = expected match (diagonal)")
    print("\n  Text descriptions:")
    for i, text in enumerate(texts):
        print(f"    T{i+1}: {text}")

    # Check if diagonal is the highest in each row
    print("\n  Match accuracy:")
    correct = 0
    for i in range(min(len(img_names), len(texts))):
        best_match = similarity[i].argmax()
        is_correct = best_match == i
        correct += int(is_correct)
        status = "CORRECT" if is_correct else f"WRONG (matched T{best_match+1})"
        print(f"    {img_names[i]:15s} -> {status}")

    accuracy = correct / min(len(img_names), len(texts)) * 100
    print(f"\n  Overall: {correct}/{min(len(img_names), len(texts))} correct ({accuracy:.0f}%)")


# ==============================================================================
# PART 5: Prompt Engineering for CLIP
# ==============================================================================

def prompt_engineering_demo(model, processor, images, device):
    """Show how different prompt templates affect classification."""
    print("\n" + "=" * 70)
    print("PART 5: Prompt Engineering for CLIP")
    print("=" * 70)

    print("""
    The way you describe categories in text affects CLIP's accuracy.
    Different prompt templates can significantly change results.
    """)

    # Use CIFAR-10 images
    cifar_images = {k: v for k, v in images.items() if k.startswith('cifar_')}
    if not cifar_images:
        print("  No CIFAR-10 images available. Skipping.")
        return

    base_classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                    'dog', 'frog', 'horse', 'ship', 'truck']

    # Different prompt templates
    templates = {
        "bare": "{cls}",
        "a_photo_of": "a photo of a {cls}",
        "detailed": "a centered photograph of a {cls}, high quality",
        "negative": "a blurry photo of a {cls}",
    }

    print(f"\nTesting {len(templates)} prompt templates on CIFAR-10 images:")
    print("-" * 60)

    for template_name, template in templates.items():
        prompts = [template.format(cls=c) for c in base_classes]

        correct = 0
        total = 0

        for img_key, image in list(cifar_images.items())[:5]:
            true_class = img_key.replace('cifar_', '')

            inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                probs = outputs.logits_per_image.softmax(dim=1)

            pred_idx = probs[0].argmax().item()
            pred_class = base_classes[pred_idx]

            if pred_class == true_class:
                correct += 1
            total += 1

        accuracy = correct / total * 100 if total > 0 else 0
        print(f"  Template: '{template}' -> Accuracy: {accuracy:.0f}% ({correct}/{total})")

    print("""
    Key insight: "a photo of a {class}" typically works much better than
    just "{class}" because CLIP was trained on image-caption pairs that
    usually follow natural language patterns like "a photo of..."
    """)


# ==============================================================================
# PART 6: Embedding Space Analysis
# ==============================================================================

def embedding_space_analysis(model, processor, device):
    """Analyze the CLIP embedding space structure."""
    print("\n" + "=" * 70)
    print("PART 6: CLIP Embedding Space Analysis")
    print("=" * 70)

    # Encode various concepts as text
    concepts = [
        # Animals
        "a photo of a cat", "a photo of a dog", "a photo of a bird",
        "a photo of a fish", "a photo of a horse",
        # Vehicles
        "a photo of a car", "a photo of a truck", "a photo of an airplane",
        "a photo of a ship", "a photo of a bicycle",
        # Nature
        "a photo of a mountain", "a photo of an ocean", "a photo of a forest",
        "a photo of a desert", "a photo of a river",
    ]

    categories = ["animal"] * 5 + ["vehicle"] * 5 + ["nature"] * 5

    print(f"\nEncoding {len(concepts)} text concepts...")

    text_inputs = processor(text=concepts, return_tensors="pt", padding=True)
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}

    with torch.no_grad():
        text_features = model.get_text_features(**text_inputs)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    embeddings = text_features.cpu().numpy()

    # Compute pairwise similarities
    sim_matrix = embeddings @ embeddings.T

    # Analyze within-category vs between-category similarity
    print("\nWithin-category similarity (should be HIGH):")
    for cat in ["animal", "vehicle", "nature"]:
        indices = [i for i, c in enumerate(categories) if c == cat]
        sims = []
        for i in indices:
            for j in indices:
                if i != j:
                    sims.append(sim_matrix[i][j])
        avg_sim = np.mean(sims)
        print(f"  {cat:>8s}: avg similarity = {avg_sim:.3f}")

    print("\nBetween-category similarity (should be LOWER):")
    cat_pairs = [("animal", "vehicle"), ("animal", "nature"), ("vehicle", "nature")]
    for cat1, cat2 in cat_pairs:
        indices1 = [i for i, c in enumerate(categories) if c == cat1]
        indices2 = [i for i, c in enumerate(categories) if c == cat2]
        sims = []
        for i in indices1:
            for j in indices2:
                sims.append(sim_matrix[i][j])
        avg_sim = np.mean(sims)
        print(f"  {cat1:>8s} vs {cat2:<8s}: avg similarity = {avg_sim:.3f}")

    # Show most similar and dissimilar pairs
    print("\nMost similar concept pairs:")
    flat_sims = []
    for i in range(len(concepts)):
        for j in range(i+1, len(concepts)):
            flat_sims.append((sim_matrix[i][j], concepts[i], concepts[j]))

    flat_sims.sort(reverse=True)
    for sim, c1, c2 in flat_sims[:5]:
        c1_short = c1.replace("a photo of a ", "").replace("a photo of an ", "")
        c2_short = c2.replace("a photo of a ", "").replace("a photo of an ", "")
        print(f"  {sim:.3f}: {c1_short:>10s} <-> {c2_short}")

    print("\nMost dissimilar concept pairs:")
    for sim, c1, c2 in flat_sims[-5:]:
        c1_short = c1.replace("a photo of a ", "").replace("a photo of an ", "")
        c2_short = c2.replace("a photo of a ", "").replace("a photo of an ", "")
        print(f"  {sim:.3f}: {c1_short:>10s} <-> {c2_short}")

    print("""
    Observations:
    - CLIP groups semantically similar concepts close together
    - Animals are closer to other animals than to vehicles
    - The embedding space reflects real-world semantic relationships
    - This structure enables zero-shot classification and image search
    """)


# ==============================================================================
# PART 7: Simple Image Search
# ==============================================================================

def image_search_demo(model, processor, images, device):
    """Build a mini image search engine with CLIP."""
    print("\n" + "=" * 70)
    print("PART 7: Text-to-Image Search with CLIP")
    print("=" * 70)

    print("\nBuilding a mini image search engine...")
    print("We encode all images, then search with text queries.\n")

    # Encode all images
    image_names = list(images.keys())
    image_features = []

    for name in image_names:
        inputs = processor(images=images[name], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            feat = model.get_image_features(**inputs)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        image_features.append(feat)

    image_features = torch.cat(image_features, dim=0)
    print(f"Indexed {len(image_names)} images ({image_features.shape[1]}-dim embeddings)")

    # Search queries
    queries = [
        "something red and round",
        "an animal",
        "the night sky",
        "a vehicle",
        "something green in nature",
    ]

    print("\nSearch Results:")
    print("-" * 60)

    for query in queries:
        text_inputs = processor(text=[query], return_tensors="pt", padding=True)
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}

        with torch.no_grad():
            text_feat = model.get_text_features(**text_inputs)
            text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)

        # Compute similarity to all images
        similarities = (text_feat @ image_features.T)[0].cpu().numpy()

        # Get top 3 results
        top_indices = similarities.argsort()[-3:][::-1]

        print(f"\n  Query: \"{query}\"")
        for rank, idx in enumerate(top_indices):
            print(f"    {rank+1}. {image_names[idx]:20s} (similarity: {similarities[idx]:.3f})")


# ==============================================================================
# Fallback: Demonstrate VLM Concepts Without CLIP
# ==============================================================================

def demonstrate_concepts_without_clip():
    """Explain VLM concepts when models cannot be loaded."""
    print("\n" + "=" * 70)
    print("Vision-Language Model Concepts (Demonstration)")
    print("=" * 70)

    print("""
    CLIP (Contrastive Language-Image Pre-training):

    1. ARCHITECTURE:
       - Image Encoder (ViT or ResNet) -> 512-dim vector
       - Text Encoder (Transformer) -> 512-dim vector
       - Both outputs live in the same embedding space

    2. TRAINING:
       - 400M image-text pairs from the internet
       - Contrastive loss: matching pairs close, non-matching pairs far
       - No manual annotation needed

    3. ZERO-SHOT CLASSIFICATION:
       - Create text embeddings for class descriptions
       - Compute similarity between image and each class text
       - Predict the class with highest similarity
       - Works for ANY set of categories without retraining

    4. MODERN VLMs (LLaVA, PaliGemma, GPT-4V, Claude Vision):
       - Vision Encoder (CLIP/SigLIP) produces visual tokens
       - Projection layer maps visual tokens to LLM's embedding space
       - LLM processes visual + text tokens together
       - Generates text responses about the image

    To run the full demo, ensure the transformers library is installed:
        pip install transformers
    """)


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print("VISION-LANGUAGE MODELS DEMO")
    print("=" * 70)
    print("Exploring CLIP and the bridge between vision and language")
    print()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Part 1: Load CLIP
    model, processor, clip_available = load_clip_model(device)

    # Part 2: Create test images
    images = create_test_images()

    if clip_available:
        # Part 3: Zero-shot classification
        zero_shot_classification(model, processor, images, device)

        # Part 4: Similarity matrix
        clip_similarity_matrix(model, processor, images, device)

        # Part 5: Prompt engineering
        prompt_engineering_demo(model, processor, images, device)

        # Part 6: Embedding space analysis
        embedding_space_analysis(model, processor, device)

        # Part 7: Image search
        image_search_demo(model, processor, images, device)
    else:
        demonstrate_concepts_without_clip()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
    Key takeaways:

    1. CLIP learns a shared embedding space for images and text
       using contrastive learning on 400M image-text pairs.

    2. ZERO-SHOT CLASSIFICATION: describe categories in text, match to
       images. No task-specific training needed.

    3. PROMPT ENGINEERING matters: "a photo of a cat" works better than
       just "cat" because it matches CLIP's training distribution.

    4. The shared embedding space enables IMAGE SEARCH (text query ->
       find matching images) and cross-modal understanding.

    5. Modern VLMs (LLaVA, PaliGemma) combine vision encoders with LLMs
       for open-ended visual reasoning and conversation.

    6. Architecture: Vision Encoder + Projection Layer + LLM.
       Each component is pre-trained, then connected and fine-tuned.
    """)
