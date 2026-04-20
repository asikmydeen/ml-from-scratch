# Step 05: The Trainer API

## Prerequisites
- Module 04, Steps 01-04 (Hub, Tokenizers, Datasets, Pipelines)
- Module 03, Steps 02-03 (Optimizers, Learning rate schedules)
- Understanding what fine-tuning means (training a pre-trained model on your data)

## The Big Idea

The Hugging Face `Trainer` class is a complete training framework that handles the entire training loop for you. Instead of writing your own loop with forward passes, backward passes, gradient updates, logging, checkpointing, and evaluation, you configure a `TrainingArguments` object and call `trainer.train()`. It handles mixed precision, distributed training, gradient accumulation, learning rate scheduling, early stopping, and logging to TensorBoard or Weights & Biases -- all with a few configuration lines.

The Trainer is opinionated but flexible. It makes strong assumptions about the training workflow (standard supervised learning with a train loop and periodic evaluation), but every component can be customized through callbacks, custom metrics, and overridable methods. For standard fine-tuning tasks like text classification, NER, or question answering, it eliminates hundreds of lines of boilerplate code.

The tradeoff is control. A manual training loop (the `for batch in dataloader` pattern) gives you complete flexibility: custom loss functions, unusual training schedules, complex multi-task setups. The Trainer handles 90% of use cases well. For the other 10%, you need the manual approach. Understanding both is essential.

## Key Concepts

### 1. Trainer Components

```
+---------------------------------------------------+
|                    Trainer                         |
|                                                    |
|  +-----------------+    +---------------------+    |
|  |TrainingArguments|    | Model               |    |
|  | - lr, epochs    |    | (pre-trained)       |    |
|  | - batch_size    |    +---------------------+    |
|  | - eval_strategy |                               |
|  | - logging       |    +---------------------+    |
|  | - save strategy |    | Datasets            |    |
|  +-----------------+    | (train + eval)      |    |
|                         +---------------------+    |
|  +-----------------+                               |
|  | Tokenizer       |    +---------------------+    |
|  | (for data       |    | compute_metrics()   |    |
|  |  collation)     |    | (custom evaluation) |    |
|  +-----------------+    +---------------------+    |
|                                                    |
|  +-----------------+                               |
|  | Callbacks       |                               |
|  | (custom hooks)  |                               |
|  +-----------------+                               |
+---------------------------------------------------+
```

### 2. TrainingArguments

The most important configuration object:

```python
TrainingArguments(
    # --- Output ---
    output_dir="./results",          # Where to save checkpoints

    # --- Training ---
    num_train_epochs=3,              # How many passes through the data
    per_device_train_batch_size=16,  # Batch size per GPU
    learning_rate=2e-5,              # Peak learning rate
    weight_decay=0.01,               # L2 regularization
    warmup_steps=500,                # LR warmup steps

    # --- Evaluation ---
    eval_strategy="epoch",           # When to evaluate: "epoch", "steps", "no"
    eval_steps=500,                  # Evaluate every N steps (if strategy="steps")

    # --- Saving ---
    save_strategy="epoch",           # When to save: "epoch", "steps"
    save_total_limit=2,              # Keep only last N checkpoints

    # --- Logging ---
    logging_steps=100,               # Log every N steps
    report_to="tensorboard",         # Or "wandb", "none"

    # --- Performance ---
    fp16=True,                       # Mixed precision (fp16)
    bf16=True,                       # Mixed precision (bf16, better if GPU supports it)
    gradient_accumulation_steps=4,   # Simulate larger batch size
    dataloader_num_workers=4,        # Parallel data loading
)
```

### 3. The Training Loop (What Trainer Does Internally)

```
for epoch in range(num_epochs):
    model.train()
    for batch in train_dataloader:
        |
        |-- Forward pass: outputs = model(**batch)
        |-- Compute loss: loss = outputs.loss
        |-- Backward pass: loss.backward()
        |-- (Gradient accumulation: sum gradients over N steps)
        |-- Optimizer step: optimizer.step()
        |-- LR scheduler step: scheduler.step()
        |-- Logging: log(loss, lr, etc.)
        |-- (Checkpoint: save if save_strategy matches)
        |
    if eval_strategy == "epoch":
        |-- Evaluate: compute metrics on eval dataset
        |-- Log eval metrics
```

### 4. Evaluation Strategy

| Strategy       | Behavior                              | Use When                    |
|---------------|---------------------------------------|-----------------------------|
| `"no"`        | No evaluation during training         | Quick experiments           |
| `"epoch"`     | Evaluate at end of each epoch         | Standard training           |
| `"steps"`     | Evaluate every `eval_steps` steps     | Large datasets, want more frequent feedback |

### 5. Callbacks

Callbacks let you inject custom behavior at specific points:

```
Training start -----> on_train_begin()
  |
  Epoch start ------> on_epoch_begin()
  |  |
  |  Step start ----> on_step_begin()
  |  |  Forward pass
  |  |  Backward pass
  |  Step end ------> on_step_end()
  |  |
  |  Logging -------> on_log()
  |  Evaluation ----> on_evaluate()
  |  Save ----------> on_save()
  |
  Epoch end --------> on_epoch_end()
  |
Training end -------> on_train_end()
```

Built-in callbacks: EarlyStoppingCallback, TensorBoardCallback, WandbCallback, ProgressCallback.

### 6. Trainer vs Manual Training Loop

| Feature                 | Trainer                      | Manual Loop                |
|-------------------------|------------------------------|----------------------------|
| Setup effort            | ~20 lines of config          | ~100+ lines of code        |
| Mixed precision         | One flag (`fp16=True`)       | Manual `autocast` + scaler |
| Distributed training    | Automatic                    | Manual `DistributedDataParallel` |
| Gradient accumulation   | One argument                 | Manual counter + step      |
| Checkpointing           | Built-in                     | Manual `save` + `load`     |
| Custom loss             | Override `compute_loss()`    | Direct access              |
| Complex training flows  | Limited (callbacks)          | Full flexibility           |
| Multi-task learning     | Difficult                    | Natural                    |

### 7. Computing Metrics

```python
import numpy as np
from datasets import load_metric

def compute_metrics(eval_pred):
    """Called after each evaluation pass."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = (predictions == labels).mean()
    return {"accuracy": accuracy}

# Pass to Trainer
trainer = Trainer(
    ...,
    compute_metrics=compute_metrics,
)
```

## Code Walkthrough

**Files:**
- `trainer_demo.py` -- Fine-tunes DistilBERT on the IMDB sentiment classification task using the Trainer API. Demonstrates TrainingArguments, evaluation during training, metrics computation, checkpoint saving, and model reloading.

### trainer_demo.py
This script fine-tunes DistilBERT for binary sentiment classification on a subset of IMDB. It shows the complete Trainer workflow: load pre-trained model, tokenize dataset, configure training arguments, define metrics, train, evaluate, and save. The script uses a small subset (2000 examples) so it runs in minutes even on CPU, while still producing a measurable accuracy improvement.

## How to Run

```bash
cd module04_huggingface_ecosystem/step05_trainer_api/
python trainer_demo.py
```

Training takes 3-10 minutes on GPU, 15-30 minutes on CPU (using the small subset).

## Exercises

1. **Hyperparameter Tuning**: Modify the training arguments to use a different learning rate (try 1e-4, 5e-5, 1e-5). Which gives the best validation accuracy? Plot training loss vs learning rate.

2. **Evaluation Frequency**: Change `eval_strategy` to `"steps"` with `eval_steps=100`. How does the accuracy curve look at each checkpoint? Is there a point where the model starts overfitting?

3. **Full Dataset**: Remove the subset limitation and train on the full IMDB dataset (25K examples). How much does accuracy improve compared to the 2000-example subset?

4. **Early Stopping**: Add `EarlyStoppingCallback(early_stopping_patience=3)` and set `load_best_model_at_end=True`. Does training stop before all epochs complete?

5. **Manual vs Trainer**: Write a manual training loop (using `torch.optim.AdamW` and `torch.nn.CrossEntropyLoss`) that does the same thing as the Trainer. Compare the final accuracy. How many extra lines of code did you need?

## Key Takeaway

The Trainer API abstracts away the training loop boilerplate, letting you focus on the important choices: model, data, hyperparameters, and metrics. For standard fine-tuning tasks, it saves hundreds of lines of code and handles mixed precision, distributed training, and checkpointing automatically. Learn to use TrainingArguments fluently -- it is the configuration language for most Hugging Face training. When you need more control, write a manual loop, but start with Trainer to establish a baseline.
