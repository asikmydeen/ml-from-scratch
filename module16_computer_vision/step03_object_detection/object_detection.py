"""
Object Detection Demo

This script demonstrates:
1. Loading a pre-trained object detection model (Faster R-CNN from torchvision)
2. Running inference on sample images
3. Drawing bounding boxes with class labels and confidence scores
4. Understanding IoU and Non-Maximum Suppression
5. Analyzing detection results

Requirements: torch, torchvision, numpy, PIL
"""

import torch
import torchvision
from torchvision import transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
import numpy as np
from PIL import Image, ImageDraw
import time
import os

# COCO class names (80 classes that the pre-trained model recognizes)
COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A',
    'N/A', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
    'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
    'surfboard', 'tennis racket', 'bottle', 'N/A', 'wine glass', 'cup', 'fork',
    'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli',
    'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'N/A', 'dining table', 'N/A', 'N/A', 'toilet', 'N/A',
    'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book', 'clock', 'vase',
    'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
    (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
]


# ==============================================================================
# PART 1: IoU and NMS from Scratch
# ==============================================================================

def compute_iou(box1, box2):
    """
    Compute Intersection over Union (IoU) between two bounding boxes.
    Each box is [x_min, y_min, x_max, y_max].
    Returns IoU value between 0 and 1.
    """
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection = (x_right - x_left) * (y_bottom - y_top)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def non_maximum_suppression(boxes, scores, iou_threshold=0.5):
    """
    Apply Non-Maximum Suppression to remove duplicate detections.

    1. Sort boxes by confidence score (descending)
    2. Pick the highest-scoring box
    3. Remove all boxes that overlap with it above the IoU threshold
    4. Repeat until no boxes remain
    """
    if len(boxes) == 0:
        return []

    sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    keep = []

    while sorted_indices:
        best_idx = sorted_indices[0]
        keep.append(best_idx)

        remaining = []
        for idx in sorted_indices[1:]:
            iou = compute_iou(boxes[best_idx], boxes[idx])
            if iou < iou_threshold:
                remaining.append(idx)

        sorted_indices = remaining

    return keep


def demonstrate_iou_and_nms():
    """Show IoU and NMS with concrete examples."""
    print("=" * 70)
    print("PART 1: Understanding IoU and Non-Maximum Suppression")
    print("=" * 70)

    print("\n--- IoU (Intersection over Union) ---")
    print("IoU measures how much two boxes overlap (0 = no overlap, 1 = identical)")

    box_a = [10, 10, 50, 50]
    box_b = [30, 30, 70, 70]
    box_c = [60, 60, 100, 100]
    box_d = [10, 10, 50, 50]

    print(f"\n  Box A: {box_a}")
    print(f"  Box B: {box_b} (partial overlap with A)")
    print(f"  Box C: {box_c} (no overlap with A)")
    print(f"  Box D: {box_d} (identical to A)")

    print(f"\n  IoU(A, B) = {compute_iou(box_a, box_b):.4f}  (partial overlap)")
    print(f"  IoU(A, C) = {compute_iou(box_a, box_c):.4f}  (no overlap)")
    print(f"  IoU(A, D) = {compute_iou(box_a, box_d):.4f}  (identical)")

    print("\n--- Non-Maximum Suppression (NMS) ---")
    print("NMS removes duplicate detections of the same object")

    boxes = [
        [100, 100, 200, 200],
        [105, 95, 210, 205],
        [110, 100, 215, 200],
        [300, 300, 400, 400],
        [305, 295, 405, 395],
    ]
    scores = [0.95, 0.88, 0.82, 0.90, 0.75]

    print(f"\n  Before NMS ({len(boxes)} detections):")
    for i, (box, score) in enumerate(zip(boxes, scores)):
        print(f"    Box {i}: {box}, confidence: {score:.2f}")

    kept = non_maximum_suppression(boxes, scores, iou_threshold=0.5)

    print(f"\n  After NMS ({len(kept)} detections, IoU threshold=0.5):")
    for idx in kept:
        print(f"    Box {idx}: {boxes[idx]}, confidence: {scores[idx]:.2f}")

    print("\n  Effect of IoU threshold on NMS:")
    for threshold in [0.3, 0.5, 0.7, 0.9]:
        kept = non_maximum_suppression(boxes, scores, iou_threshold=threshold)
        print(f"    Threshold {threshold}: {len(kept)} boxes kept")


# ==============================================================================
# PART 2: Create Synthetic Test Images
# ==============================================================================

def create_synthetic_images():
    """Create simple synthetic images with shapes for testing."""
    print("\n" + "=" * 70)
    print("PART 2: Creating Test Images")
    print("=" * 70)

    images = []

    # Image 1: Colored rectangles
    img1 = Image.new('RGB', (640, 480), color=(200, 200, 200))
    draw = ImageDraw.Draw(img1)
    draw.rectangle([50, 50, 200, 300], fill=(255, 0, 0), outline=(0, 0, 0))
    draw.rectangle([250, 100, 450, 350], fill=(0, 0, 255), outline=(0, 0, 0))
    draw.ellipse([400, 200, 600, 400], fill=(0, 200, 0), outline=(0, 0, 0))
    images.append(img1)
    print("  Created synthetic image 1 (geometric shapes)")

    # Image 2: Scene-like composition
    img2 = Image.new('RGB', (640, 480), color=(135, 206, 235))
    draw2 = ImageDraw.Draw(img2)
    draw2.rectangle([0, 350, 640, 480], fill=(34, 139, 34))
    draw2.rectangle([50, 200, 150, 350], fill=(139, 69, 19))
    draw2.rectangle([200, 150, 350, 350], fill=(105, 105, 105))
    draw2.rectangle([400, 250, 500, 350], fill=(160, 82, 45))
    draw2.ellipse([500, 30, 580, 110], fill=(255, 255, 0))
    images.append(img2)
    print("  Created synthetic image 2 (city scene)")

    os.makedirs('./test_images', exist_ok=True)
    for i, img in enumerate(images):
        path = f'./test_images/synthetic_{i+1}.png'
        img.save(path)
        print(f"  Saved: {path}")

    return images


# ==============================================================================
# PART 3: Load and Run Detection Model
# ==============================================================================

def load_detection_model(device):
    """Load a pre-trained Faster R-CNN model."""
    print("\n" + "=" * 70)
    print("PART 3: Loading Pre-trained Object Detection Model")
    print("=" * 70)

    print("\nLoading Faster R-CNN with ResNet-50-FPN v2 backbone...")
    print("(Pre-trained on COCO dataset: 80 object classes)")

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights)
    model = model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel loaded successfully!")
    print(f"Total parameters: {total_params:,}")

    print(f"\nThe model can detect these object classes:")
    valid_classes = [c for c in COCO_CLASSES[1:] if c != 'N/A']
    for i in range(0, len(valid_classes), 5):
        row = "  "
        for cls in valid_classes[i:i+5]:
            row += f"{cls:>15s}"
        print(row)

    print("""
    How Faster R-CNN works:
    1. ResNet-50 backbone extracts features from the image
    2. Feature Pyramid Network (FPN) creates multi-scale features
    3. Region Proposal Network (RPN) proposes candidate regions
    4. RoI Align pools features for each proposal
    5. Classification head predicts class + refines bounding box
    6. NMS removes duplicate detections
    """)

    return model, weights.transforms()


def run_detection(model, preprocess, images, device, confidence_threshold=0.5):
    """Run object detection on images and display results."""
    print("\n" + "=" * 70)
    print("PART 4: Running Object Detection")
    print("=" * 70)
    print(f"\nConfidence threshold: {confidence_threshold}")

    all_results = []

    for img_idx, image in enumerate(images):
        print(f"\n--- Image {img_idx + 1} ({image.size[0]}x{image.size[1]}) ---")

        img_tensor = preprocess(image).to(device)

        start_time = time.time()
        with torch.no_grad():
            predictions = model([img_tensor])
        inference_time = time.time() - start_time

        pred = predictions[0]
        boxes = pred['boxes'].cpu().numpy()
        labels = pred['labels'].cpu().numpy()
        scores = pred['scores'].cpu().numpy()

        print(f"  Inference time: {inference_time:.3f}s")
        print(f"  Raw detections (before filtering): {len(boxes)}")

        mask = scores >= confidence_threshold
        boxes = boxes[mask]
        labels = labels[mask]
        scores = scores[mask]

        print(f"  Detections above {confidence_threshold} confidence: {len(boxes)}")

        if len(boxes) > 0:
            print(f"\n  Detected objects:")
            for i in range(len(boxes)):
                class_name = COCO_CLASSES[labels[i]] if labels[i] < len(COCO_CLASSES) else f"class_{labels[i]}"
                box = boxes[i]
                print(f"    {i+1}. {class_name:>15s} | "
                      f"confidence: {scores[i]:.3f} | "
                      f"box: [{box[0]:.0f}, {box[1]:.0f}, {box[2]:.0f}, {box[3]:.0f}] | "
                      f"size: {box[2]-box[0]:.0f}x{box[3]-box[1]:.0f}")
        else:
            print("  No objects detected above confidence threshold.")
            print("  (Expected for synthetic images -- model trained on real photos)")

        all_results.append({
            'boxes': boxes, 'labels': labels, 'scores': scores, 'time': inference_time,
        })

    return all_results


# ==============================================================================
# PART 4: Draw Detections
# ==============================================================================

def draw_detections(images, results):
    """Draw bounding boxes and labels on images."""
    print("\n" + "=" * 70)
    print("PART 5: Visualizing Detections")
    print("=" * 70)

    for img_idx, (image, result) in enumerate(zip(images, results)):
        boxes = result['boxes']
        labels = result['labels']
        scores = result['scores']

        img_draw = image.copy()
        draw = ImageDraw.Draw(img_draw)

        for i in range(len(boxes)):
            box = boxes[i]
            class_name = COCO_CLASSES[labels[i]] if labels[i] < len(COCO_CLASSES) else f"class_{labels[i]}"
            score = scores[i]
            color = COLORS[labels[i] % len(COLORS)]

            draw.rectangle([box[0], box[1], box[2], box[3]], outline=color, width=3)
            label_text = f"{class_name}: {score:.2f}"
            draw.text((box[0], box[1] - 12), label_text, fill=color)

        output_path = f'./test_images/detected_{img_idx + 1}.png'
        img_draw.save(output_path)
        print(f"  Saved annotated image: {output_path}")


# ==============================================================================
# PART 5: Detection on CIFAR-10 Images (Real Photos)
# ==============================================================================

def detect_on_cifar(device):
    """Run detection on CIFAR-10 images to show real detections."""
    print("\n" + "=" * 70)
    print("PART 6: Detection on Real Images (CIFAR-10 samples)")
    print("=" * 70)

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights)
    model = model.to(device)
    model.eval()

    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True,
        transform=transforms.ToTensor()
    )

    cifar_classes = ('airplane', 'automobile', 'bird', 'cat', 'deer',
                     'dog', 'frog', 'horse', 'ship', 'truck')

    print("\nRunning detection on 10 CIFAR-10 images (one per class)...")
    print("Note: CIFAR-10 images are only 32x32 -- detection is harder on tiny images!")
    print()

    class_examples = {}
    for img, label in testset:
        if label not in class_examples:
            class_examples[label] = img
        if len(class_examples) == 10:
            break

    for label in range(10):
        img = class_examples[label]
        img_upscaled = torch.nn.functional.interpolate(
            img.unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False
        ).squeeze(0)

        with torch.no_grad():
            predictions = model([img_upscaled.to(device)])

        pred = predictions[0]
        high_conf = pred['scores'] > 0.3
        num_detections = high_conf.sum().item()

        if num_detections > 0:
            detected_classes = [
                COCO_CLASSES[l.item()]
                for l, s in zip(pred['labels'][high_conf], pred['scores'][high_conf])
                if l.item() < len(COCO_CLASSES)
            ]
            top_scores = pred['scores'][high_conf][:3].cpu().numpy()
            print(f"  {cifar_classes[label]:>12s} -> Detected: {detected_classes[:3]} "
                  f"(scores: {[f'{s:.2f}' for s in top_scores]})")
        else:
            all_scores = pred['scores'].cpu().numpy()
            best = all_scores[0] if len(all_scores) > 0 else 0.0
            print(f"  {cifar_classes[label]:>12s} -> No confident detections "
                  f"(best score: {best:.2f})")


# ==============================================================================
# PART 6: Confidence Threshold Analysis
# ==============================================================================

def threshold_analysis(model, preprocess, image, device):
    """Show how confidence threshold affects detection results."""
    print("\n" + "=" * 70)
    print("PART 7: Confidence Threshold Analysis")
    print("=" * 70)

    img_tensor = preprocess(image).to(device)

    with torch.no_grad():
        predictions = model([img_tensor])

    pred = predictions[0]
    scores = pred['scores'].cpu().numpy()

    print(f"\n  Total raw detections: {len(scores)}")
    if len(scores) > 0:
        print(f"  Score distribution:")
        print(f"    Min: {scores.min():.4f}")
        print(f"    Max: {scores.max():.4f}")
        print(f"    Mean: {scores.mean():.4f}")

    print(f"\n  Effect of confidence threshold:")
    for threshold in [0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
        n_above = (scores >= threshold).sum()
        print(f"    Threshold {threshold:.2f}: {n_above:3d} detections kept")

    print("""
    Choosing the right threshold is a precision-recall tradeoff:
    - Low threshold (0.1-0.3): More detections but more false positives
    - Medium threshold (0.5): Balanced (common default)
    - High threshold (0.7-0.9): Fewer detections but more confident
    """)


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print("OBJECT DETECTION DEMO")
    print("=" * 70)
    print("Demonstrating object detection with pre-trained Faster R-CNN")
    print()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Part 1: Understand IoU and NMS
    demonstrate_iou_and_nms()

    # Part 2: Create test images
    images = create_synthetic_images()

    # Part 3: Load model
    model, preprocess = load_detection_model(device)

    # Part 4: Run detection
    results = run_detection(model, preprocess, images, device, confidence_threshold=0.3)

    # Part 5: Draw detections
    draw_detections(images, results)

    # Part 6: Detection on real images
    detect_on_cifar(device)

    # Part 7: Threshold analysis
    threshold_analysis(model, preprocess, images[0], device)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
    Key takeaways:

    1. OBJECT DETECTION = classification + localization.
       Each detection: bounding box + class label + confidence score.

    2. IoU measures box overlap (0 to 1). Used for matching predictions
       to ground truth and for NMS.

    3. NMS removes duplicate detections by keeping only the highest-scoring
       box among overlapping boxes.

    4. CONFIDENCE THRESHOLD is a precision-recall tradeoff.

    5. PRE-TRAINED MODELS detect 80+ COCO classes out of the box.
       Fine-tuning enables custom object detection.

    6. Modern detectors run in real-time (YOLO) to near-real-time
       (Faster R-CNN), making them practical for many applications.
    """)
