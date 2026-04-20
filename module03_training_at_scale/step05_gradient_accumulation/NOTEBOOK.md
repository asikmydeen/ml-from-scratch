# Step 05: Gradient Accumulation

## Prerequisites
- Understanding of mini-batch training and gradients
- Understanding of the training loop (forward, backward, update)

## The Big Idea

Larger batch sizes generally lead to more stable training -- the gradient estimate is less noisy because it averages over more examples. But larger batches need more GPU memory, and eventually you hit a wall: a batch of 64 might fit, but 256 causes an out-of-memory error.

**Gradient accumulation** solves this elegantly. Instead of processing 256 examples at once, process 4 batches of 64 and add up the gradients before updating. Mathematically, this is identical to a batch of 256 -- the gradients are the same, the parameter update is the same. The only difference is that it uses 4x less memory (at the cost of 4x more forward/backward passes).

This technique is used in virtually all large-scale training. When researchers say they trained with a batch size of 2048, they typically used gradient accumulation with a micro-batch size that fits in GPU memory.

## Key Concepts

### 1. Why Larger Batches Help

```
Batch size 1:   gradient is very noisy (one random example)
Batch size 32:  gradient is smoother (average of 32 examples)
Batch size 256: gradient is stable (average of 256 examples)
```

Larger batch = more reliable gradient estimate = smoother training. But there is a limit -- very large batches can actually hurt generalization and waste compute (diminishing returns per example).

### 2. The Memory Problem

```
Batch 64:    fits in 8GB GPU  — works
Batch 128:   fits in 16GB GPU — works
Batch 256:   needs 32GB GPU   — might not have it
Batch 2048:  needs 256GB GPU  — definitely don't have it
```

Memory scales linearly with batch size because you need to store activations for all examples in the batch (needed for the backward pass).

### 3. How Gradient Accumulation Works

```
Effective batch size = 256
Micro batch size = 64
Accumulation steps = 256 / 64 = 4

Step 1: Forward/backward on micro-batch 1 (64 examples) → accumulate gradients
Step 2: Forward/backward on micro-batch 2 (64 examples) → accumulate gradients
Step 3: Forward/backward on micro-batch 3 (64 examples) → accumulate gradients
Step 4: Forward/backward on micro-batch 4 (64 examples) → accumulate gradients
→ NOW update parameters (using accumulated gradients)
→ Zero gradients and repeat
```

The key insight: `.backward()` ADDS to existing gradients (it does not replace them). So if you call `.backward()` 4 times without calling `optimizer.zero_grad()`, the gradients accumulate -- exactly what we want.

### 4. The Code Pattern

```python
accumulation_steps = 4
optimizer.zero_grad()

for i, (X_batch, y_batch) in enumerate(dataloader):
    # Forward and backward (gradients accumulate)
    loss = criterion(model(X_batch), y_batch)
    loss = loss / accumulation_steps  # Scale loss to average over accumulated batches
    loss.backward()

    # Only update every accumulation_steps
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

The `loss / accumulation_steps` is important: since gradients accumulate by addition, we need to scale each mini-batch's loss down so the total gradient is an average, not a sum.

### 5. Mathematical Equivalence

```
Regular batch (size N):
    gradient = (1/N) * sum(grad_i for i in batch)

Accumulated (K micro-batches of size M, where N = K*M):
    gradient = (1/K) * sum(
        (1/M) * sum(grad_i for i in micro_batch_k)
        for k in range(K)
    )
    = (1/N) * sum(grad_i for all i)     ← same result!
```

The accumulated gradient is mathematically identical to the large-batch gradient.

### 6. When to Use It

| Situation | Solution |
|---|---|
| Batch of 256 fits in memory | No accumulation needed |
| Batch of 256 doesn't fit, 64 does | Accumulate 4 steps |
| Training a 7B model, micro-batch = 1 | Accumulate many steps |
| Distributed training across 8 GPUs | Each GPU accumulates its share |

### 7. Tradeoffs

**Pros:**
- Simulates any batch size with limited memory
- Mathematically identical to large batch
- Simple to implement
- Composable with mixed precision, distributed training

**Cons:**
- K times slower (K forward/backward passes per update)
- No parallelism benefit (unlike actual large batch on many GPUs)
- Batch norm statistics may differ (use gradient accumulation-aware batch norm or LayerNorm)

## Code Walkthrough

**File:** `gradient_accumulation.py`

Demonstrates that accumulating gradients over 4 mini-batches of 8 produces the same gradients as one batch of 32. Measures memory savings. Shows the complete training pattern with accumulation and compares convergence with and without accumulation.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module03_training_at_scale/step05_gradient_accumulation/
python gradient_accumulation.py
```

## Exercises

### Exercise 1: Verify Equivalence
Accumulate over 2, 4, 8, 16 steps with proportionally smaller micro-batches. Verify the final gradients are (approximately) the same.

### Exercise 2: Training Curve Comparison
Train the MNIST network with batch_size=256 vs accumulation of 4x64. Plot the loss curves. They should be nearly identical.

### Exercise 3: Memory Measurement
On a GPU, measure peak memory with batch_size=256 vs 4x64 accumulation. How much memory is saved?

### Exercise 4: Combine with AMP
Use gradient accumulation together with mixed precision (AMP). How do GradScaler and accumulation interact?

### Exercise 5: Dynamic Accumulation
Implement "adaptive" accumulation: start with small effective batch size (quick iterations), increase accumulation over training (stable convergence). Does this speed up early training?

## Key Takeaway

Gradient accumulation simulates large batch sizes by adding gradients from multiple small forward/backward passes before updating parameters. The result is mathematically identical to training with a large batch. This simple technique is essential for training large models on limited hardware -- it decouples the effective batch size from GPU memory constraints.
