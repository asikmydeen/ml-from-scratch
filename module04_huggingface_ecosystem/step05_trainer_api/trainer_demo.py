"""
Module 04, Step 05: Trainer API Demo
=====================================

Fine-tune DistilBERT for sentiment classification on IMDB reviews
using the Hugging Face Trainer API.

This demonstrates:
  1. Loading a pre-trained model for classification
  2. Tokenizing a dataset
  3. Configuring TrainingArguments
  4. Training with evaluation
  5. Computing custom metrics
  6. Saving and reloading the model
"""

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)
import os
import time

# =====================================================================
# PART 1: Setup
# =====================================================================

print("=" * 70)
print("Trainer API Demo: Fine-tuning DistilBERT on IMDB")
print("=" * 70)

# Configuration
MODEL_NAME = "distilbert/distilbert-base-uncased"
NUM_TRAIN = 2000    # Use a subset for speed (full IMDB has 25K)
NUM_EVAL = 500
MAX_LENGTH = 256
OUTPUT_DIR = "./trainer_output"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nDevice: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

# =====================================================================
# PART 2: Load and Prepare Dataset
# =====================================================================

print("\n" + "=" * 70)
print("PART 2: Loading and Preparing IMDB Dataset")
print("=" * 70)

# Load IMDB dataset
print("\nLoading IMDB dataset...")
dataset = load_dataset("imdb")
print(f"  Train examples: {len(dataset['train']):,}")
print(f"  Test examples:  {len(dataset['test']):,}")

# Take a subset for faster training
train_dataset = dataset["train"].shuffle(seed=42).select(range(NUM_TRAIN))
eval_dataset = dataset["test"].shuffle(seed=42).select(range(NUM_EVAL))
print(f"\nUsing subset:")
print(f"  Train: {len(train_dataset):,}")
print(f"  Eval:  {len(eval_dataset):,}")

# Show label distribution
train_labels = train_dataset["label"]
print(f"\nTraining label distribution:")
print(f"  Negative (0): {sum(1 for l in train_labels if l == 0)}")
print(f"  Positive (1): {sum(1 for l in train_labels if l == 1)}")

# =====================================================================
# PART 3: Tokenize the Dataset
# =====================================================================

print("\n" + "=" * 70)
print("PART 3: Tokenizing the Dataset")
print("=" * 70)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print(f"\nTokenizer: {type(tokenizer).__name__}")
print(f"Vocab size: {tokenizer.vocab_size:,}")

# Define tokenization function
def tokenize_function(examples):
    """Tokenize a batch of texts.

    We use truncation to handle long reviews and let the DataCollator
    handle dynamic padding (more efficient than padding to max_length).
    """
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

# Apply tokenization
print(f"\nTokenizing {len(train_dataset)} training examples...")
start = time.time()
tokenized_train = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
print(f"  Done in {time.time() - start:.1f}s")
print(f"  Columns: {tokenized_train.column_names}")

print(f"\nTokenizing {len(eval_dataset)} evaluation examples...")
tokenized_eval = eval_dataset.map(tokenize_function, batched=True, remove_columns=["text"])

# Show an example
print(f"\nTokenized example:")
ex = tokenized_train[0]
print(f"  input_ids length: {len(ex['input_ids'])}")
print(f"  First 10 token IDs: {ex['input_ids'][:10]}")
print(f"  Label: {ex['label']}")

# Data collator handles dynamic padding
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
print(f"\nUsing dynamic padding with DataCollatorWithPadding")

# =====================================================================
# PART 4: Load Pre-trained Model
# =====================================================================

print("\n" + "=" * 70)
print("PART 4: Loading Pre-trained Model")
print("=" * 70)

# AutoModelForSequenceClassification adds a classification head on top
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,  # Binary classification (positive/negative)
)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nModel: {MODEL_NAME}")
print(f"  Total parameters: {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")
print(f"  Classification head: 2 labels (positive/negative)")

# Look at the model architecture
print(f"\nModel structure (top level):")
for name, module in model.named_children():
    param_count = sum(p.numel() for p in module.parameters())
    print(f"  {name}: {param_count:,} params")

# =====================================================================
# PART 5: Define Metrics
# =====================================================================

print("\n" + "=" * 70)
print("PART 5: Defining Evaluation Metrics")
print("=" * 70)

def compute_metrics(pred_output):
    """
    Called by Trainer at each evaluation step.

    Args:
        pred_output: EvalPrediction with .predictions and .label_ids

    Returns:
        dict of metric_name -> value
    """
    logits = pred_output.predictions
    labels = pred_output.label_ids

    # Convert logits to predictions (take argmax)
    predictions = np.argmax(logits, axis=-1)

    # Calculate metrics
    accuracy = (predictions == labels).mean()
    true_positive = ((predictions == 1) & (labels == 1)).sum()
    false_positive = ((predictions == 1) & (labels == 0)).sum()
    false_negative = ((predictions == 0) & (labels == 1)).sum()

    precision = true_positive / (true_positive + false_positive + 1e-8)
    recall = true_positive / (true_positive + false_negative + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }

print("Metrics: accuracy, precision, recall, F1")

# =====================================================================
# PART 6: Configure Training
# =====================================================================

print("\n" + "=" * 70)
print("PART 6: Configuring Training Arguments")
print("=" * 70)

# Use bf16 on GPU if available, otherwise fp32
use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
use_fp16 = device == "cuda" and not use_bf16

training_args = TrainingArguments(
    # --- Output ---
    output_dir=OUTPUT_DIR,

    # --- Training ---
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.1,      # Warmup for first 10% of steps

    # --- Evaluation ---
    eval_strategy="epoch",  # Evaluate at end of each epoch
    logging_strategy="steps",
    logging_steps=50,

    # --- Saving ---
    save_strategy="epoch",
    save_total_limit=2,     # Keep only last 2 checkpoints
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",

    # --- Performance ---
    bf16=use_bf16,
    fp16=use_fp16,

    # --- Misc ---
    report_to="none",       # Disable wandb/tensorboard for this demo
    seed=42,
)

print(f"\nTraining configuration:")
print(f"  Epochs: {training_args.num_train_epochs}")
print(f"  Batch size: {training_args.per_device_train_batch_size}")
print(f"  Learning rate: {training_args.learning_rate}")
print(f"  Weight decay: {training_args.weight_decay}")
print(f"  Warmup ratio: {training_args.warmup_ratio}")
print(f"  Mixed precision: bf16={use_bf16}, fp16={use_fp16}")
print(f"  Output dir: {training_args.output_dir}")

# =====================================================================
# PART 7: Create Trainer and Train
# =====================================================================

print("\n" + "=" * 70)
print("PART 7: Training!")
print("=" * 70)

# Create the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# Evaluate BEFORE training (baseline)
print("\n--- Baseline evaluation (before training) ---")
baseline = trainer.evaluate()
baseline_accuracy = baseline.get("eval_accuracy", 0)
baseline_f1 = baseline.get("eval_f1", 0)
baseline_loss = baseline.get("eval_loss", 0)
print(f"  Accuracy: {baseline_accuracy:.4f}")
print(f"  F1:       {baseline_f1:.4f}")
print(f"  Loss:     {baseline_loss:.4f}")

# Train!
print("\n--- Starting training ---")
start_time = time.time()
train_result = trainer.train()
train_time = time.time() - start_time

print(f"\n--- Training complete ---")
print(f"  Total time: {train_time:.1f}s ({train_time / 60:.1f} min)")
print(f"  Training loss: {train_result.training_loss:.4f}")

# =====================================================================
# PART 8: Evaluate the Fine-Tuned Model
# =====================================================================

print("\n" + "=" * 70)
print("PART 8: Final Evaluation")
print("=" * 70)

final_metrics = trainer.evaluate()
final_accuracy = final_metrics.get("eval_accuracy", 0)
final_f1 = final_metrics.get("eval_f1", 0)
final_loss = final_metrics.get("eval_loss", 0)

print(f"\n{'Metric':<15s} {'Before':>10s} {'After':>10s} {'Change':>10s}")
print("-" * 50)

metrics_to_show = [
    ("accuracy", baseline_accuracy, final_accuracy),
    ("f1", baseline_f1, final_f1),
    ("loss", baseline_loss, final_loss),
]
for name, before, after in metrics_to_show:
    change = after - before
    print(f"  {name:<13s} {before:10.4f} {after:10.4f} {change:+10.4f}")

# =====================================================================
# PART 9: Save and Reload
# =====================================================================

print("\n" + "=" * 70)
print("PART 9: Saving and Reloading the Model")
print("=" * 70)

# Save the model
save_path = os.path.join(OUTPUT_DIR, "final_model")
trainer.save_model(save_path)
tokenizer.save_pretrained(save_path)
print(f"\nModel saved to: {save_path}")

# List saved files
print(f"\nSaved files:")
for f in sorted(os.listdir(save_path)):
    size = os.path.getsize(os.path.join(save_path, f))
    print(f"  {f:40s}  {size / 1e6:.1f} MB")

# Reload the model
print(f"\nReloading model from {save_path}...")
reloaded_model = AutoModelForSequenceClassification.from_pretrained(save_path)
reloaded_tokenizer = AutoTokenizer.from_pretrained(save_path)
print("  Model reloaded successfully!")

# Test the reloaded model
print(f"\n--- Testing reloaded model ---")
test_texts = [
    "This movie was absolutely fantastic! Best I've seen all year.",
    "Terrible waste of time. The plot made no sense at all.",
    "It was okay. Not great, not terrible, just average.",
]

reloaded_model.to(device)

for text in test_texts:
    inputs = reloaded_tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = reloaded_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        pred = probs.argmax().item()
        confidence = probs.max().item()

    label = "POSITIVE" if pred == 1 else "NEGATIVE"
    print(f"  [{label:8s} {confidence:.3f}] \"{text}\"")

# =====================================================================
# PART 10: Training History
# =====================================================================

print("\n" + "=" * 70)
print("PART 10: Training History Summary")
print("=" * 70)

# The trainer keeps a log of all training events
log_history = trainer.state.log_history
print(f"\nTotal log entries: {len(log_history)}")

# Print training loss progression
print(f"\n--- Training Loss Progression ---")
train_losses = [(entry.get("step", 0), entry["loss"])
                for entry in log_history if "loss" in entry]
for step, loss in train_losses:
    bar = "#" * int(loss * 20)
    print(f"  Step {step:4d}: loss={loss:.4f} {bar}")

# Print per-epoch metrics
print(f"\n--- Per-Epoch Metrics ---")
epoch_entries = [entry for entry in log_history if "eval_accuracy" in entry]
for entry in epoch_entries:
    epoch = entry.get("epoch", "?")
    acc = entry["eval_accuracy"]
    f1 = entry["eval_f1"]
    loss = entry["eval_loss"]
    print(f"  Epoch {epoch}: accuracy={acc:.4f}, f1={f1:.4f}, loss={loss:.4f}")

print("\n" + "=" * 70)
print("DONE!")
print("=" * 70)
print(f"""
Summary:
  - Fine-tuned {MODEL_NAME} for sentiment classification
  - Trained on {NUM_TRAIN} IMDB reviews for {int(training_args.num_train_epochs)} epochs
  - Accuracy improved from {baseline_accuracy:.4f} to {final_accuracy:.4f}
  - Model saved to {save_path}
  - Total training time: {train_time:.1f}s

Next steps:
  - Try training on the full 25K dataset (change NUM_TRAIN)
  - Experiment with learning rates and batch sizes
  - Add EarlyStoppingCallback to prevent overfitting
  - Try a larger model (bert-base-uncased, roberta-base)
""")
