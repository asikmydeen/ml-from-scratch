# Step 04: Mixed Precision Training

## Prerequisites
- Understanding of the training loop (forward, backward, update)
- Basic awareness of how computers store numbers

## The Big Idea

Every number in a neural network takes up memory. The default representation (fp32 -- 32-bit floating point) uses 4 bytes per number. A 7B parameter model uses ~28GB just for weights. During training, you also need gradients, optimizer states, and activations -- easily 100+ GB total. This limits model size and batch size on any given GPU.

**Mixed precision training** uses half-precision numbers (fp16 or bf16 -- 16 bits, 2 bytes) for most operations, cutting memory usage roughly in half and running 2-8x faster on modern GPUs with tensor cores. The "mixed" part means some critical operations stay in fp32 for numerical stability. PyTorch's Automatic Mixed Precision (AMP) handles this automatically -- you wrap your training loop in a few lines and get the speedup for free.

This is not optional for large-scale training. Every modern LLM training run uses mixed precision. Understanding why it works (and where it breaks) is essential for anyone training models at scale.

## Key Concepts

### 1. Floating Point Formats

```
fp32 (float32): 1 sign + 8 exponent + 23 mantissa = 32 bits
  Range: ~1e-38 to 3e38
  Precision: ~7 decimal digits
  Size: 4 bytes

fp16 (float16): 1 sign + 5 exponent + 10 mantissa = 16 bits
  Range: ~6e-8 to 65504
  Precision: ~3 decimal digits
  Size: 2 bytes

bf16 (bfloat16): 1 sign + 8 exponent + 7 mantissa = 16 bits
  Range: ~1e-38 to 3e38 (SAME as fp32!)
  Precision: ~2 decimal digits
  Size: 2 bytes
```

| Format | Bytes | Range | Precision | GPU Speed |
|---|---|---|---|---|
| fp32 | 4 | Huge | High | Baseline |
| fp16 | 2 | Limited | Medium | 2-8x faster |
| bf16 | 2 | Huge | Low | 2-8x faster |

### 2. Why fp16 is Faster

Modern GPUs have **Tensor Cores** -- specialized hardware that executes matrix multiplications on half-precision data 2-8x faster than fp32. Since matrix multiplication dominates transformer computation, this translates directly to training speedup.

Additionally, half-precision cuts memory usage in half:
- 2x smaller model weights
- 2x smaller gradients
- 2x smaller activations
- This means you can train larger models or use larger batches

### 3. The Problem with Pure fp16

fp16 has limited range (max ~65504) and limited precision (~3 decimal digits). This causes:

**Overflow**: Gradients or activations exceed 65504 and become infinity.
**Underflow**: Small gradients (< 6e-8) become exactly 0, stopping learning.
**Precision loss**: Parameter updates (like `w = w - 0.00001 * grad`) lose significance when `w` is large.

This is why we use MIXED precision -- not pure fp16.

### 4. bf16: The Better Half

**bf16** (bfloat16, invented by Google Brain) solves the range problem:
- Same exponent bits as fp32 (8) = same range
- Fewer mantissa bits (7 vs 23) = less precision
- No overflow issues in typical training

bf16 has become the preferred format for LLM training (used by Llama, GPT, etc.). It is simpler than fp16 because it does not need loss scaling.

### 5. Loss Scaling (for fp16)

To prevent gradient underflow in fp16:
1. **Scale the loss** by a large factor (e.g., 1024) before backward pass
2. Gradients are also scaled by 1024 -- now they are in fp16 range
3. **Unscale the gradients** before the optimizer step
4. If gradients overflow (inf/nan), skip the update and reduce the scale factor

PyTorch's `GradScaler` handles this automatically.

### 6. What Stays in fp32

Even in mixed precision, some operations stay in fp32:
- **Loss computation** (needs precision for log, exp)
- **Softmax** (numerically sensitive)
- **Layer normalization** (accumulation over many elements)
- **Optimizer state** (Adam's m and v need precision)
- **Master copy of weights** (for accurate updates)

The forward/backward pass runs in fp16/bf16, but the optimizer updates a fp32 copy of the weights.

### 7. PyTorch AMP

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for X_batch, y_batch in dataloader:
    optimizer.zero_grad()

    with autocast():  # Forward pass in fp16
        logits = model(X_batch)
        loss = criterion(logits, y_batch)

    scaler.scale(loss).backward()  # Backward pass with loss scaling
    scaler.step(optimizer)          # Unscale gradients and update
    scaler.update()                 # Adjust scale factor
```

Three lines added to the training loop. That is it.

## Code Walkthrough

**File:** `mixed_precision_demo.py`

Demonstrates the number formats (fp32, fp16, bf16), shows precision limits, trains a model with fp32 vs fp16 vs bf16, measures speed and memory differences, and shows PyTorch's AMP in action.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module03_training_at_scale/step04_mixed_precision_training/
python mixed_precision_demo.py
```

Note: Speed improvements are only visible on CUDA GPUs with tensor cores. On CPU, the script still demonstrates the concepts but without the speed benefit.

## Exercises

### Exercise 1: Precision Exploration
Create tensors with values 0.00001 in fp32, fp16, and bf16. Add 1.0. What is the result in each format? (fp16 cannot represent 1.00001 accurately.)

### Exercise 2: Overflow Demo
Create a fp16 tensor with value 60000. Multiply by 2. What happens? Try the same with bf16.

### Exercise 3: Memory Measurement
Train the MNIST model from Module 01 with fp32 vs fp16. Measure peak GPU memory usage with `torch.cuda.max_memory_allocated()`.

### Exercise 4: Training Stability
Train a deeper model (6+ layers) with pure fp16 (no GradScaler). At what point does training become unstable? Then add GradScaler -- does it fix it?

### Exercise 5: bf16 vs fp16
Compare training the same model with bf16 vs fp16+GradScaler. Do they reach the same final loss? Is one faster than the other?

## Key Takeaway

Mixed precision training uses fp16 or bf16 for most computations while keeping critical operations in fp32 for stability. This cuts memory usage roughly in half and provides 2-8x speedup on modern GPUs with tensor cores. PyTorch's AMP makes this a three-line change to your training loop. bf16 is preferred for LLM training because it matches fp32's range (no loss scaling needed). Mixed precision is not an optimization -- it is a requirement for training modern large models.
