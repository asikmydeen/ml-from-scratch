"""
Module 05, Step 01: Transfer Learning Demo
============================================

This script demonstrates transfer learning in three stages:
  Stage 1: Feature Extraction (frozen base, train head only)
  Stage 2: Full Fine-tuning (unfreeze everything, small lr)
  Stage 3: Compare results

We use DistilBERT on IMDB sentiment classification.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, AutoConfig
from datasets import load_dataset
import numpy as np
import time

# =====================================================================
# Setup
# =====================================================================

print("=" * 70)
print("Transfer Learning Demo: Feature Extraction vs Fine-Tuning")
print("=" * 70)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

MODEL_NAME = "distilbert/distilbert-base-uncased"
NUM_TRAIN = 2000
NUM_TEST = 500
BATCH_SIZE = 32
MAX_LENGTH = 128

# =====================================================================
# PART 1: Load and Prepare Data
# =====================================================================

print("\n" + "=" * 70)
print("PART 1: Loading Data")
print("=" * 70)

# Load IMDB and take subsets
dataset = load_dataset("imdb")
train_data = dataset["train"].shuffle(seed=42).select(range(NUM_TRAIN))
test_data = dataset["test"].shuffle(seed=42).select(range(NUM_TEST))

print(f"Training examples: {len(train_data)}")
print(f"Test examples: {len(test_data)}")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Tokenize
def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH, padding="max_length")

print("\nTokenizing...")
train_data = train_data.map(tokenize_fn, batched=True)
test_data = test_data.map(tokenize_fn, batched=True)

# Set format for PyTorch
train_data.set_format("torch", columns=["input_ids", "attention_mask", "label"])
test_data.set_format("torch", columns=["input_ids", "attention_mask", "label"])

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE)

print(f"Batches per epoch: {len(train_loader)}")

# =====================================================================
# PART 2: Define the Model with Classification Head
# =====================================================================

print("\n" + "=" * 70)
print("PART 2: Building the Model")
print("=" * 70)

class SentimentClassifier(nn.Module):
    """
    Pre-trained transformer + classification head.

    The base model (DistilBERT) produces hidden states.
    The classification head maps those hidden states to class probabilities.
    """

    def __init__(self, model_name, num_classes=2, dropout=0.1):
        super().__init__()
        # Load the pre-trained transformer (without any task-specific head)
        self.base_model = AutoModel.from_pretrained(model_name)
        hidden_size = self.base_model.config.hidden_size

        # Classification head: hidden states -> class predictions
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, input_ids, attention_mask):
        # Get hidden states from the base model
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask)

        # Use the [CLS] token representation (first token)
        cls_output = outputs.last_hidden_state[:, 0, :]  # Shape: (batch, hidden_size)

        # Pass through classification head
        logits = self.classifier(cls_output)  # Shape: (batch, num_classes)
        return logits

    def freeze_base(self):
        """Freeze ALL parameters in the base model."""
        for param in self.base_model.parameters():
            param.requires_grad = False

    def unfreeze_base(self):
        """Unfreeze ALL parameters in the base model."""
        for param in self.base_model.parameters():
            param.requires_grad = True

    def count_params(self):
        """Count total and trainable parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


# Create the model
model = SentimentClassifier(MODEL_NAME).to(device)
total, trainable = model.count_params()
print(f"\nModel created:")
print(f"  Total parameters: {total:,}")
print(f"  Trainable parameters: {trainable:,} (100%)")
print(f"  Base model: {MODEL_NAME}")
print(f"  Classification head: 2-layer MLP")

# =====================================================================
# Helper functions
# =====================================================================

def train_one_epoch(model, loader, optimizer, criterion):
    """Train for one epoch and return average loss."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total


def run_evaluation(model, loader, criterion):
    """Run model on data and return loss, accuracy."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / len(loader), correct / total

criterion = nn.CrossEntropyLoss()

# =====================================================================
# PART 3: Baseline (random classifier)
# =====================================================================

print("\n" + "=" * 70)
print("PART 3: Baseline (Before Any Training)")
print("=" * 70)

baseline_loss, baseline_acc = run_evaluation(model, test_loader, criterion)
print(f"\n  Baseline accuracy: {baseline_acc:.4f} (expected ~0.50 for random)")
print(f"  Baseline loss: {baseline_loss:.4f}")

# =====================================================================
# STAGE 1: Feature Extraction (Frozen Base)
# =====================================================================

print("\n" + "=" * 70)
print("STAGE 1: Feature Extraction (Frozen Base, Train Head Only)")
print("=" * 70)

# Freeze the base model
model.freeze_base()
total, trainable = model.count_params()
frozen = total - trainable
print(f"\n  Total parameters: {total:,}")
print(f"  Frozen parameters: {frozen:,} ({frozen/total*100:.1f}%)")
print(f"  Trainable parameters: {trainable:,} ({trainable/total*100:.1f}%)")

# Use a HIGHER learning rate for the head (new random weights need big updates)
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3,  # High lr for randomly initialized head
    weight_decay=0.01,
)

print(f"  Learning rate: 1e-3 (high -- for randomly initialized head)")
print(f"  Epochs: 3")
print(f"\n  {'Epoch':>5s}  {'Train Loss':>11s}  {'Train Acc':>10s}  {'Test Loss':>10s}  {'Test Acc':>10s}  {'Time':>6s}")
print(f"  {'-'*5}  {'-'*11}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*6}")

stage1_start = time.time()
for epoch in range(3):
    epoch_start = time.time()
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
    test_loss, test_acc = run_evaluation(model, test_loader, criterion)
    epoch_time = time.time() - epoch_start
    print(f"  {epoch+1:5d}  {train_loss:11.4f}  {train_acc:10.4f}  {test_loss:10.4f}  {test_acc:10.4f}  {epoch_time:5.1f}s")
stage1_time = time.time() - stage1_start

stage1_loss, stage1_acc = run_evaluation(model, test_loader, criterion)
print(f"\n  Stage 1 Result: accuracy = {stage1_acc:.4f}, time = {stage1_time:.1f}s")
print(f"  Improvement over baseline: {stage1_acc - baseline_acc:+.4f}")

# =====================================================================
# STAGE 2: Full Fine-Tuning (Unfreeze Everything)
# =====================================================================

print("\n" + "=" * 70)
print("STAGE 2: Full Fine-Tuning (Unfreeze Everything, Small LR)")
print("=" * 70)

# Unfreeze all layers
model.unfreeze_base()
total, trainable = model.count_params()
print(f"\n  Total parameters: {total:,}")
print(f"  Trainable parameters: {trainable:,} (100% -- all unfrozen)")

# Use a MUCH SMALLER learning rate to avoid destroying pre-trained knowledge
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5,  # Much smaller lr for fine-tuning pre-trained weights
    weight_decay=0.01,
)

print(f"  Learning rate: 2e-5 (small -- to preserve pre-trained knowledge)")
print(f"  Epochs: 3")
print(f"\n  {'Epoch':>5s}  {'Train Loss':>11s}  {'Train Acc':>10s}  {'Test Loss':>10s}  {'Test Acc':>10s}  {'Time':>6s}")
print(f"  {'-'*5}  {'-'*11}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*6}")

stage2_start = time.time()
for epoch in range(3):
    epoch_start = time.time()
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
    test_loss, test_acc = run_evaluation(model, test_loader, criterion)
    epoch_time = time.time() - epoch_start
    print(f"  {epoch+1:5d}  {train_loss:11.4f}  {train_acc:10.4f}  {test_loss:10.4f}  {test_acc:10.4f}  {epoch_time:5.1f}s")
stage2_time = time.time() - stage2_start

stage2_loss, stage2_acc = run_evaluation(model, test_loader, criterion)
print(f"\n  Stage 2 Result: accuracy = {stage2_acc:.4f}, time = {stage2_time:.1f}s")
print(f"  Improvement over Stage 1: {stage2_acc - stage1_acc:+.4f}")

# =====================================================================
# STAGE 3: Comparison
# =====================================================================

print("\n\n" + "=" * 70)
print("COMPARISON: All Stages")
print("=" * 70)

model.freeze_base()
_, head_params = model.count_params()
model.unfreeze_base()

print(f"\n  {'Stage':<30s} {'Accuracy':>10s} {'Time':>8s} {'Trainable Params':>18s}")
print(f"  {'-'*30} {'-'*10} {'-'*8} {'-'*18}")
print(f"  {'Baseline (no training)':<30s} {baseline_acc:10.4f} {'N/A':>8s} {'N/A':>18s}")
print(f"  {'Feature extraction (frozen)':<30s} {stage1_acc:10.4f} {stage1_time:7.1f}s {head_params:>18,}")
print(f"  {'Full fine-tuning (unfrozen)':<30s} {stage2_acc:10.4f} {stage2_time:7.1f}s {total:>18,}")

print(f"""
Key observations:
  1. Baseline accuracy is ~0.50 (random chance for binary classification)
  2. Feature extraction (training only the head) already gives good accuracy
     because the pre-trained features capture sentiment-relevant information
  3. Full fine-tuning pushes accuracy higher because the base model adapts
     its representations specifically for sentiment analysis
  4. Feature extraction is FASTER because fewer parameters need gradients
  5. The learning rate difference is critical:
     - Head only: lr=1e-3 (big updates for random weights)
     - Full fine-tune: lr=2e-5 (small updates to preserve knowledge)
""")

# =====================================================================
# BONUS: Understanding the Freezing Mechanism
# =====================================================================

print("=" * 70)
print("BONUS: Understanding requires_grad (The Freezing Mechanism)")
print("=" * 70)

# Show selected parameter groups
print(f"\nSelected parameters when UNFROZEN (requires_grad=True):")
model.unfreeze_base()
for name, param in model.named_parameters():
    if "classifier" in name or "layer.5" in name or "embeddings.word_embeddings" in name:
        print(f"  {name:50s}  shape={str(list(param.shape)):20s}  grad={param.requires_grad}")

print(f"\nSelected parameters when base is FROZEN:")
model.freeze_base()
for name, param in model.named_parameters():
    if "classifier" in name or "layer.5" in name or "embeddings.word_embeddings" in name:
        print(f"  {name:50s}  shape={str(list(param.shape)):20s}  grad={param.requires_grad}")

print(f"""
When requires_grad=False:
  - No gradient is computed for that parameter
  - The optimizer does NOT update it
  - Forward pass still uses the parameter (it is not removed)
  - This is what "freezing" means

This is how transfer learning works in PyTorch:
  param.requires_grad = False  -> Freeze (keep pre-trained value)
  param.requires_grad = True   -> Unfreeze (allow training to update it)
""")

print("=" * 70)
print("DONE!")
print("=" * 70)
