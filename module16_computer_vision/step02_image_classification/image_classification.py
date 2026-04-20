"""
Image Classification with Transfer Learning

This script demonstrates:
1. Loading a pre-trained EfficientNet-B0 from torchvision
2. Replacing the classification head for a new task
3. Data augmentation transforms
4. Fine-tuning with differential learning rates
5. Evaluation with per-class accuracy and confusion matrix
6. Visualizing predictions with confidence scores

Requirements: torch, torchvision, numpy
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision import models
import numpy as np
import time

# ==============================================================================
# PART 1: Setup and Data Augmentation
# ==============================================================================

def create_data_loaders():
    """Create training and test data loaders with augmentation."""
    print("=" * 70)
    print("PART 1: Data Loading with Augmentation")
    print("=" * 70)

    # Training transforms with augmentation
    transform_train = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Test transforms: only resize + center crop + normalize (NO augmentation)
    transform_test = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print("\nDownloading CIFAR-10...")
    data_dir = './data'

    trainset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train
    )
    testset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test
    )

    # Use a subset for faster training (simulating a small custom dataset)
    subset_size = 5000
    train_indices = torch.randperm(len(trainset))[:subset_size]
    trainset_small = torch.utils.data.Subset(trainset, train_indices)

    trainloader = torch.utils.data.DataLoader(
        trainset_small, batch_size=32, shuffle=True, num_workers=2
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=32, shuffle=False, num_workers=2
    )

    classes = ('airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck')

    print(f"Training samples (subset): {len(trainset_small):,}")
    print(f"Test samples: {len(testset):,}")
    print(f"Number of classes: {len(classes)}")
    print(f"Classes: {classes}")

    print("\nAugmentation transforms applied during training:")
    print("  1. RandomResizedCrop(224): random crop and resize")
    print("  2. RandomHorizontalFlip: 50% chance to flip")
    print("  3. ColorJitter: random brightness/contrast/saturation/hue")
    print("  4. RandomRotation(15): rotate up to 15 degrees")
    print("  5. Normalize: ImageNet mean/std normalization")
    print("\nAt test time: only Resize(256) + CenterCrop(224) + Normalize")

    return trainloader, testloader, classes


# ==============================================================================
# PART 2: Transfer Learning Model Setup
# ==============================================================================

def create_transfer_model(num_classes, device):
    """Load a pre-trained EfficientNet-B0 and replace its classification head."""
    print("\n" + "=" * 70)
    print("PART 2: Transfer Learning Model Setup")
    print("=" * 70)

    print("\nLoading pre-trained EfficientNet-B0...")
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

    print(f"\nOriginal classifier (ImageNet, 1000 classes):")
    print(f"  {model.classifier}")

    num_features = model.classifier[1].in_features
    print(f"\nBackbone output features: {num_features}")

    # Replace the classifier head for our number of classes
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(num_features, num_classes)
    )

    print(f"\nNew classifier ({num_classes} classes):")
    print(f"  {model.classifier}")

    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    print("""
    Transfer Learning Concept:

    Pre-trained on ImageNet (1.2M images, 1000 classes):
    [Features (learned)] -> [Classifier (1000 classes)]

    Adapted to our task:
    [Features (fine-tuned)] -> [Classifier (10 classes)]
                                This part is NEW

    The features already know how to detect edges, textures, shapes,
    and common visual patterns. We just teach it OUR specific classes.
    """)

    return model


def setup_differential_lr(model, lr_backbone=1e-4, lr_head=1e-3):
    """Set up optimizer with different learning rates for backbone and head."""
    print("Setting up differential learning rates:")
    print(f"  Backbone learning rate: {lr_backbone}")
    print(f"  Head learning rate:     {lr_head}")
    print(f"  Ratio: head is {lr_head/lr_backbone:.0f}x faster than backbone")

    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if 'classifier' in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    print(f"\n  Backbone parameters: {sum(p.numel() for p in backbone_params):,}")
    print(f"  Head parameters:     {sum(p.numel() for p in head_params):,}")

    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': lr_backbone},
        {'params': head_params, 'lr': lr_head},
    ], weight_decay=0.01)

    return optimizer


# ==============================================================================
# PART 3: Training Loop
# ==============================================================================

def train_model(model, trainloader, testloader, optimizer, device, num_epochs=10):
    """Train the model and track metrics."""
    print("\n" + "=" * 70)
    print("PART 3: Training with Fine-Tuning")
    print("=" * 70)

    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    print(f"\nTraining for {num_epochs} epochs with cosine annealing LR schedule")
    print("-" * 70)

    history = {'train_loss': [], 'train_acc': [], 'test_acc': []}
    best_test_acc = 0.0

    for epoch in range(num_epochs):
        # --- Training Phase ---
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        start_time = time.time()

        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        scheduler.step()

        train_loss = running_loss / len(trainloader)
        train_acc = 100.0 * correct / total

        # --- Test Phase ---
        model.eval()
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for inputs, labels in testloader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()

        test_acc = 100.0 * test_correct / test_total
        elapsed = time.time() - start_time
        lrs = [group['lr'] for group in optimizer.param_groups]

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)

        if test_acc > best_test_acc:
            best_test_acc = test_acc

        print(f"Epoch {epoch+1:2d}/{num_epochs} | "
              f"Loss: {train_loss:.4f} | "
              f"Train: {train_acc:.1f}% | "
              f"Test: {test_acc:.1f}% | "
              f"LR: {lrs[0]:.2e}/{lrs[1]:.2e} | "
              f"Time: {elapsed:.1f}s")

    print("-" * 70)
    print(f"Best Test Accuracy: {best_test_acc:.1f}%")

    return history


# ==============================================================================
# PART 4: Detailed Evaluation
# ==============================================================================

def detailed_evaluation(model, testloader, classes, device):
    """Evaluate with per-class accuracy, confusion matrix, and sample predictions."""
    print("\n" + "=" * 70)
    print("PART 4: Detailed Evaluation")
    print("=" * 70)

    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Overall accuracy
    overall_acc = (all_preds == all_labels).mean() * 100
    print(f"\nOverall Test Accuracy: {overall_acc:.1f}%")

    # Per-class metrics
    print("\nPer-Class Metrics:")
    print("-" * 60)
    print(f"{'Class':>12s} | {'Accuracy':>8s} | {'Precision':>9s} | {'Recall':>6s} | {'Count':>5s}")
    print("-" * 60)

    for i, cls_name in enumerate(classes):
        mask = all_labels == i
        if mask.sum() == 0:
            continue

        cls_acc = (all_preds[mask] == i).mean() * 100
        pred_mask = all_preds == i
        if pred_mask.sum() > 0:
            precision = (all_labels[pred_mask] == i).mean() * 100
        else:
            precision = 0.0
        recall = cls_acc

        print(f"{cls_name:>12s} | {cls_acc:7.1f}% | {precision:8.1f}% | {recall:5.1f}% | {mask.sum():5d}")

    # Confusion matrix
    print("\nConfusion Matrix (rows=actual, columns=predicted):")
    num_classes = len(classes)
    confusion = np.zeros((num_classes, num_classes), dtype=int)

    for true_label, pred_label in zip(all_labels, all_preds):
        confusion[true_label][pred_label] += 1

    header = "            "
    for cls_name in classes:
        header += f"{cls_name[:4]:>5s}"
    print(header)
    print("           " + "-" * (5 * num_classes + 1))

    for i, cls_name in enumerate(classes):
        row = f"{cls_name:>10s} | "
        for j in range(num_classes):
            if confusion[i][j] > 0:
                row += f"{confusion[i][j]:5d}"
            else:
                row += "    ."
        print(row)

    # Most confident correct predictions
    print("\n" + "-" * 50)
    print("Sample Predictions:")
    print("-" * 50)

    correct_mask = all_preds == all_labels
    correct_indices = np.where(correct_mask)[0]
    correct_confidences = all_probs[correct_indices, all_preds[correct_indices]]
    top_correct = correct_indices[np.argsort(correct_confidences)[-5:]]

    print("\nMost confident CORRECT predictions:")
    for idx in top_correct:
        pred_class = classes[all_preds[idx]]
        confidence = all_probs[idx, all_preds[idx]]
        print(f"  {pred_class:>12s} (confidence: {confidence:.3f})")

    # Most confident incorrect predictions
    wrong_mask = all_preds != all_labels
    wrong_indices = np.where(wrong_mask)[0]
    if len(wrong_indices) > 0:
        wrong_confidences = all_probs[wrong_indices, all_preds[wrong_indices]]
        top_wrong = wrong_indices[np.argsort(wrong_confidences)[-5:]]

        print("\nMost confident INCORRECT predictions (model was wrong but sure):")
        for idx in top_wrong:
            true_class = classes[all_labels[idx]]
            pred_class = classes[all_preds[idx]]
            confidence = all_probs[idx, all_preds[idx]]
            print(f"  True: {true_class:>12s} -> Predicted: {pred_class:>12s} "
                  f"(confidence: {confidence:.3f})")

    # Confidence calibration
    print("\n" + "-" * 50)
    print("Confidence Calibration:")
    print("-" * 50)

    bins = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0]
    max_probs = all_probs.max(axis=1)

    print(f"{'Confidence Range':>20s} | {'Count':>6s} | {'Accuracy':>8s} | {'Calibration':>12s}")
    print("-" * 60)

    for b_start, b_end in zip(bins[:-1], bins[1:]):
        mask = (max_probs >= b_start) & (max_probs < b_end)
        if mask.sum() == 0:
            continue

        bin_acc = (all_preds[mask] == all_labels[mask]).mean() * 100
        avg_conf = max_probs[mask].mean() * 100
        calibration = "well-calibrated" if abs(bin_acc - avg_conf) < 10 else (
            "overconfident" if avg_conf > bin_acc else "underconfident"
        )

        print(f"  [{b_start:.2f}, {b_end:.2f}) | {mask.sum():6d} | {bin_acc:7.1f}% | {calibration}")


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print("IMAGE CLASSIFICATION WITH TRANSFER LEARNING")
    print("=" * 70)
    print("Fine-tuning a pre-trained EfficientNet-B0 on CIFAR-10")
    print()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Part 1: Load data with augmentation
    trainloader, testloader, classes = create_data_loaders()

    # Part 2: Create model with transfer learning
    model = create_transfer_model(num_classes=len(classes), device=device)
    optimizer = setup_differential_lr(model, lr_backbone=1e-4, lr_head=1e-3)

    # Part 3: Train with fine-tuning
    history = train_model(model, trainloader, testloader, optimizer, device, num_epochs=10)

    # Part 4: Detailed evaluation
    detailed_evaluation(model, testloader, classes, device)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
    What we demonstrated:

    1. TRANSFER LEARNING: Used EfficientNet-B0 pre-trained on ImageNet.
       Replaced the final classifier layer for our 10 classes.

    2. DATA AUGMENTATION: Random flips, crops, rotations, color jitter.
       Each epoch the model sees different augmented versions.

    3. DIFFERENTIAL LEARNING RATES:
       - Backbone: 1e-4 (preserve pre-trained features)
       - Head: 1e-3 (learn new classes quickly)

    4. COSINE ANNEALING: Gradually reduce LR for fine-grained convergence.

    5. DETAILED EVALUATION: Per-class accuracy, confusion matrix,
       confidence calibration -- essential for real-world deployment.
    """)
