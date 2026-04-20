# Step 03: Object Detection

## Prerequisites
- Understanding of CNNs and image classification (Steps 01-02)
- Concept of bounding boxes (x, y, width, height)
- PyTorch basics

## The Big Idea

Image classification answers "what is in the image?" Object detection answers "what is in the image AND where is it?" Instead of producing a single label, an object detector outputs a list of bounding boxes, each with a class label and confidence score. A single image might contain three dogs, two cars, and a bicycle -- the detector finds all of them and draws a box around each.

This is fundamentally harder than classification. The model must simultaneously decide how many objects exist, where each one is, and what class each one belongs to. Early approaches (R-CNN family) solved this in two stages: first propose candidate regions, then classify each one. This was accurate but slow. The breakthrough came with one-stage detectors like YOLO ("You Only Look Once"), which predict boxes and classes in a single forward pass, enabling real-time detection. Modern YOLO variants (v8, v11) achieve both high accuracy and real-time speed.

The field has recently been transformed by **DETR** (Detection Transformer), which frames detection as a set prediction problem using transformers. No anchor boxes, no non-max suppression, no hand-designed components -- just a transformer that directly predicts a set of bounding boxes. This elegance comes at the cost of longer training, but the simplicity is compelling.

## Key Concepts

### 1. Bounding Box Representation

Objects are localized with rectangular boxes, represented in two common formats:

```
Format 1: (x_min, y_min, x_max, y_max)  -- corner format
  Top-left and bottom-right corners

Format 2: (x_center, y_center, width, height)  -- center format (YOLO)
  Center point and dimensions

  (x_min, y_min)
       +------------------+
       |                  |
       |    [Object]      |  height
       |                  |
       +------------------+
                          (x_max, y_max)
            width

Usually normalized to [0, 1] relative to image dimensions.
```

### 2. Two-Stage Detectors (R-CNN Family)

The original approach: first find candidate regions, then classify each one.

```
R-CNN (2014):
  Image --> [Selective Search: ~2000 region proposals]
    --> [CNN classifies each region independently]
    --> SLOW: 2000 forward passes per image

Fast R-CNN (2015):
  Image --> [CNN: one feature map for entire image]
    --> [RoI Pooling: crop feature map at each proposal]
    --> [Classify each region from shared features]
    --> Much faster, but still need external proposals

Faster R-CNN (2016):
  Image --> [CNN backbone: shared feature map]
    --> [Region Proposal Network (RPN): learned proposals]
    --> [RoI Pooling + Classification]
    --> Everything is learned end-to-end!
```

### 3. One-Stage Detectors (YOLO, SSD)

Predict boxes and classes simultaneously in a single pass:

```
YOLO divides the image into a grid:

+-------+-------+-------+
|       |       |       |
|  cell |  cell |  cell |   Each grid cell predicts:
|       |       |       |   - B bounding boxes (x, y, w, h)
+-------+-------+-------+   - Confidence score per box
|       |  DOG  |       |   - Class probabilities
|  cell | [box] |  cell |
|       |       |       |   The cell containing an object's
+-------+-------+-------+   center is responsible for detecting it
|       |       |       |
|  cell |  cell |  cell |
|       |       |       |
+-------+-------+-------+

Single forward pass: image -> grid of predictions -> filter by confidence
```

YOLO evolution:
| Version | Year | Key Innovation |
|---------|------|----------------|
| YOLOv1 | 2016 | Single-pass detection concept |
| YOLOv2 | 2017 | Anchor boxes, batch normalization |
| YOLOv3 | 2018 | Multi-scale detection, Darknet-53 |
| YOLOv4 | 2020 | Bag of tricks (Mish, CIoU, mosaic augmentation) |
| YOLOv5 | 2020 | PyTorch native, great engineering |
| YOLOv8 | 2023 | Anchor-free, decoupled head |
| YOLOv11 | 2024 | C3k2 blocks, improved efficiency |

### 4. Anchor Boxes

Pre-defined box shapes that the model refines (used in most detectors before YOLOv8):

```
Anchor boxes at each grid position:
  +----+   +--------+   +--+
  |    |   |        |   |  |   Different aspect ratios
  |    |   |        |   |  |   to match different object shapes
  +----+   +--------+   |  |   (car = wide, person = tall)
                         +--+

The model predicts OFFSETS from anchors:
  dx, dy = shift center
  dw, dh = scale width/height

  predicted_box = anchor + learned_offsets
```

Modern anchor-free detectors (YOLOv8, FCOS) skip this step and predict boxes directly, simplifying the pipeline.

### 5. Non-Maximum Suppression (NMS)

Multiple grid cells may detect the same object. NMS removes duplicate detections:

```
Before NMS:              After NMS:
+---+                    
| +---+                  +-----+
| | +-+---+              |     |
| | | |   |    -->       | DOG |
| | +-+   |              |     |
| +---|   |              +-----+
+---+ +---+

Algorithm:
1. Sort all boxes by confidence score (descending)
2. Take the highest-scoring box, add to final list
3. Remove all other boxes that overlap with it above IoU threshold
4. Repeat from step 2 until no boxes remain
```

**IoU (Intersection over Union)**:
```
IoU = Area of Overlap / Area of Union

  +--------+
  |  A     |
  |    +---+----+
  |    |///|    |     IoU = area of /// / area of (A + B - ///)
  +----+---+    |
       |     B  |     IoU > 0.5 typically means "same object"
       +--------+     IoU > 0.7 means "very overlapping"
```

### 6. Evaluation: mAP (Mean Average Precision)

The standard detection metric:

```
For each class:
  1. Rank all detections by confidence
  2. For each detection, check if it matches a ground truth box (IoU > 0.5)
  3. Compute precision and recall at each threshold
  4. Plot Precision-Recall curve
  5. AP (Average Precision) = area under the PR curve

mAP = mean of AP across all classes

mAP@0.5   = IoU threshold of 0.5 (lenient)
mAP@0.75  = IoU threshold of 0.75 (strict)
mAP@[.5:.95] = average across IoU thresholds 0.5, 0.55, ..., 0.95 (COCO standard)
```

### 7. DETR: Transformer-Based Detection

DETR (DEtection TRansformer) reimagines detection as set prediction:

```
Image --> [CNN backbone] --> [Transformer Encoder] --> [Transformer Decoder]
                                                            |
                                                    N object queries
                                                    (learned embeddings)
                                                            |
                                                    N predictions:
                                                    (class, box) or "no object"

No anchors. No NMS. No hand-designed components.
Trained with Hungarian matching loss (bipartite matching between
predictions and ground truth).
```

## Code Walkthrough

**Files:** `object_detection.py`

The code demonstrates object detection in practice:
1. Loads a pre-trained YOLOv8 model from the `ultralytics` library (or falls back to torchvision Faster R-CNN)
2. Downloads sample images (or generates synthetic scenes with shapes)
3. Runs inference and draws bounding boxes with class labels and confidence scores
4. Demonstrates NMS by showing raw vs filtered detections
5. Prints detection results in a structured format

## How to Run

```bash
cd ~/learning/ml-from-scratch/module16_computer_vision/step03_object_detection
pip install ultralytics  # if not already installed
python object_detection.py
```

The script runs inference only (no training), so it completes in seconds. Output images are saved to the current directory.

## Exercises

### Exercise 1: Confidence Threshold
Experiment with different confidence thresholds (0.1, 0.25, 0.5, 0.8). How does the number of detections change? What is the tradeoff between precision and recall?

### Exercise 2: IoU Threshold for NMS
Change the NMS IoU threshold. A lower threshold (0.3) is more aggressive at removing duplicates. A higher threshold (0.8) keeps more boxes. When would you prefer each?

### Exercise 3: Compare Models
Load YOLOv8n (nano), YOLOv8s (small), and YOLOv8m (medium). Compare their speed and accuracy on the same images. What is the size-accuracy tradeoff?

### Exercise 4: Custom Detection
Try detecting objects in your own images. What classes does the model recognize? (COCO has 80 classes.) What does it miss?

### Exercise 5: Implement IoU from Scratch
Write a function that computes IoU between two bounding boxes using only NumPy. Then implement simple NMS. Compare your results with the library implementation.

## Key Takeaway

Object detection extends classification to localization -- finding what objects are in an image and where they are. Modern detectors like YOLO achieve real-time performance by predicting boxes and classes in a single forward pass. The key components are anchor boxes (or anchor-free prediction), non-maximum suppression to remove duplicates, and evaluation via mAP. Pre-trained models make detection accessible without training, and transfer learning enables adaptation to custom object classes with modest datasets.
