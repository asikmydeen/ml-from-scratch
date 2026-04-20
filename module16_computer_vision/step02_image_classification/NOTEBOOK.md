# Step 02: Image Classification

## Prerequisites
- Understanding of CNNs (Step 01)
- PyTorch basics (DataLoader, training loops)
- Concept of overfitting and generalization

## The Big Idea

Image classification is the foundational computer vision task: given an image, assign it a class label. "Is this a cat or a dog?" "What digit is this?" "Which of 1,000 object categories is this?" It sounds simple, but solving it well required decades of research and led to the deep learning revolution. In 2012, AlexNet -- a deep CNN -- crushed the competition on ImageNet (a dataset of 1.2 million images in 1,000 classes), beating hand-crafted feature methods by a huge margin. This single result sparked the modern AI era.

The key insight of modern image classification is that you almost never train from scratch. **Transfer learning** means taking a model pre-trained on millions of images (typically ImageNet) and adapting it to your specific task. The pre-trained model already knows how to detect edges, textures, and common object parts. You just need to teach it your specific classes. This works even when your dataset is tiny -- a few hundred images can be enough.

The other critical technique is **data augmentation**. Instead of showing the network the same image every epoch, you randomly flip, crop, rotate, and color-shift it. This dramatically increases the effective dataset size and teaches the model invariance to these transformations. A cat flipped horizontally is still a cat. Combined with transfer learning, data augmentation makes it possible to build accurate classifiers with remarkably little data.

## Key Concepts

### 1. The Classification Pipeline

```
Raw Image
    |
[Resize to fixed size, e.g., 224x224]
    |
[Normalize pixel values (mean/std of training set)]
    |
[Feed through CNN backbone]  -- feature extraction
    |
[Global Average Pooling]     -- spatial dimensions -> single vector
    |
[Fully Connected + Softmax]  -- vector -> class probabilities
    |
Predicted Class (argmax of probabilities)
```

### 2. Famous Architectures (Evolution)

| Year | Architecture | Key Innovation | Top-5 Error (ImageNet) |
|------|-------------|----------------|----------------------|
| 1998 | LeNet-5 | First practical CNN (digits) | N/A |
| 2012 | AlexNet | Deep CNN + GPU training + ReLU + Dropout | 16.4% |
| 2014 | VGG-16/19 | Very deep (16-19 layers), all 3x3 filters | 7.3% |
| 2014 | GoogLeNet | Inception modules (parallel filter sizes) | 6.7% |
| 2015 | ResNet | Skip connections (train 152+ layers!) | 3.6% |
| 2019 | EfficientNet | Neural architecture search, compound scaling | 2.9% |
| 2020 | ViT | Pure transformer (no convolutions!) | 2.0% |

The trend: deeper networks with clever connectivity patterns, then transformers.

### 3. ResNet and Skip Connections

The breakthrough idea: instead of learning a mapping H(x), learn the **residual** F(x) = H(x) - x:

```
         +------ Identity (skip connection) ------+
         |                                          |
Input x  +---> [Conv] -> [BN] -> [ReLU] -> [Conv] -> [BN] -> (+) -> [ReLU] -> Output
                                                      ^
                                                      |
                                              F(x) + x = H(x)
```

Why this works: if the optimal mapping is close to identity (doing nothing), learning F(x) = 0 is much easier than learning H(x) = x. This solved the degradation problem -- very deep networks (100+ layers) could finally be trained effectively.

### 4. Transfer Learning

Pre-trained models are powerful feature extractors. Two approaches:

```
Approach 1: Feature Extraction (freeze backbone)
  [Pre-trained ResNet (frozen)] -> [New FC head (trainable)]
  - Fast to train (only head has gradients)
  - Good when: small dataset, similar domain to ImageNet

Approach 2: Fine-tuning (unfreeze some/all layers)
  [Pre-trained ResNet (unfrozen, low lr)] -> [New FC head (higher lr)]
  - Adapts features to new domain
  - Good when: medium dataset, different domain
  - Risk: overfitting if dataset too small

Common strategy: start with feature extraction, then fine-tune
```

### 5. Data Augmentation

Random transformations applied during training (NOT at test time):

```
Original Image
    |
    +---> Random Horizontal Flip (50% chance)
    +---> Random Crop (e.g., resize to 256, crop to 224)
    +---> Random Rotation (-15 to +15 degrees)
    +---> Color Jitter (brightness, contrast, saturation, hue)
    +---> Random Erasing (mask random rectangle)
    +---> Normalize (always applied, at test time too)

Each epoch, the network sees a DIFFERENT augmented version.
Effectively multiplies dataset size by infinity.
```

Modern augmentation techniques:
- **Mixup**: blend two images and their labels (40% cat + 60% dog)
- **CutMix**: paste a rectangle from one image onto another
- **RandAugment**: randomly select N augmentations from a pool

### 6. Modern Best Practice

Today, image classification rarely starts from scratch:

```
Step 1: Choose a pre-trained backbone
  - EfficientNet-B0 to B7 (good accuracy/speed tradeoff)
  - ResNet-50/101 (well-understood, reliable)
  - ViT-B/16 or ViT-L/14 (best accuracy, needs more data)

Step 2: Replace the classification head
  model.fc = nn.Linear(backbone_features, num_your_classes)

Step 3: Set up augmentation pipeline
  - Resize, crop, flip, color jitter at minimum
  - Add Mixup/CutMix for better generalization

Step 4: Train with appropriate learning rate
  - Backbone: 1e-5 to 1e-4 (small, preserve learned features)
  - Head: 1e-3 to 1e-2 (larger, learn new classes fast)
  - Use cosine annealing or one-cycle LR schedule

Step 5: Evaluate properly
  - Hold out test set (NEVER augment test data, except resize+normalize)
  - Report accuracy, per-class precision/recall, confusion matrix
```

### 7. Evaluation Metrics for Classification

```
Accuracy = correct predictions / total predictions
  - Misleading when classes are imbalanced
  - 99% accuracy on 99% cats / 1% dogs = useless

Per-class metrics:
  Precision = TP / (TP + FP)  -- "of predicted cats, how many are cats?"
  Recall    = TP / (TP + FN)  -- "of actual cats, how many did we find?"
  F1        = 2 * P * R / (P + R)

Confusion Matrix:
              Predicted
              Cat  Dog
  Actual Cat [ 45   5 ]   <-- 5 cats misclassified as dogs
  Actual Dog [  3  47 ]   <-- 3 dogs misclassified as cats

Top-5 Accuracy (ImageNet standard):
  Correct if true label is in top 5 predictions
  (Because distinguishing 1,000 classes is hard)
```

## Code Walkthrough

**Files:** `image_classification.py`

The code demonstrates the full modern classification pipeline:
1. Loads a pre-trained EfficientNet-B0 from torchvision
2. Replaces the classification head for a smaller number of classes
3. Sets up data augmentation transforms
4. Downloads a small dataset (CIFAR-10 used as stand-in for a custom dataset)
5. Trains with differential learning rates (lower for backbone, higher for head)
6. Evaluates accuracy and shows a confusion matrix
7. Visualizes sample predictions with confidence scores

## How to Run

```bash
cd ~/learning/ml-from-scratch/module16_computer_vision/step02_image_classification
python image_classification.py
```

Training takes roughly 5-10 minutes on GPU. The script outputs per-epoch metrics and final evaluation results.

## Exercises

### Exercise 1: Compare Architectures
Swap EfficientNet-B0 for ResNet-18 and ResNet-50. Compare accuracy and training speed. Which is better for this dataset size?

### Exercise 2: Augmentation Ablation
Remove data augmentation entirely. How much does accuracy drop? Then add augmentations one at a time (just flips, then add crops, then add color jitter) and measure the improvement of each.

### Exercise 3: Feature Extraction vs Fine-Tuning
Freeze the backbone entirely (set `requires_grad = False` for all backbone parameters). Compare accuracy to fine-tuning. When would you prefer each approach?

### Exercise 4: Learning Rate Experiment
Try training the backbone and head with the same learning rate (1e-3). What happens? Then try backbone at 1e-5. Why does differential learning rate help?

### Exercise 5: Visualize Learned Features
Use `torch.nn.functional.interpolate` to upsample intermediate feature maps and overlay them on the input image. What features does the model focus on for each class?

## Key Takeaway

Modern image classification is dominated by transfer learning: start with a model pre-trained on millions of images, replace the classification head, fine-tune with appropriate augmentation and learning rates. This approach can achieve high accuracy even with small datasets (hundreds of images) and trains in minutes rather than days. The key decisions are choosing the right backbone, augmentation strategy, and learning rate schedule.
