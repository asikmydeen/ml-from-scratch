# Step 05: QLoRA

## Prerequisites
- Module 05, Steps 03-04 (LoRA theory and practice)
- Module 06, Step 01 (Number formats -- helpful but not required)
- Understanding that smaller numbers = less memory

## The Big Idea

QLoRA is the combination of two techniques: **Quantized** base model + **LoRA** adapters. The base model is loaded in 4-bit precision (using just 4 bits per parameter instead of 16 or 32), which slashes its memory footprint by 4-8x. Then LoRA adapters (in full precision) are added on top for fine-tuning. The result: you can fine-tune a 7B parameter model on a GPU with just 6GB of VRAM, or a 70B model on a single 48GB GPU.

The key innovation in QLoRA is **NormalFloat4 (NF4)** quantization. This is not naive 4-bit quantization -- it is specifically designed for neural network weights, which follow a roughly normal (bell-curve) distribution. NF4 places its 16 quantization levels at optimal points along the normal distribution, minimizing information loss. Combined with **double quantization** (quantizing the quantization constants to save more memory) and **paged optimizers** (using CPU RAM as overflow for optimizer states), QLoRA achieves quality nearly indistinguishable from full 16-bit fine-tuning.

The practical impact is enormous. Before QLoRA, fine-tuning a 7B model required a 40GB+ GPU ($10K+ hardware). After QLoRA, a $200 consumer GPU with 8GB VRAM can do it. This democratized fine-tuning in the same way that pre-trained models democratized inference.

## Key Concepts

### 1. The QLoRA Recipe

```
Step 1: Load base model in 4-bit (NF4)
  - 7B model: 28 GB (fp32) -> 3.5 GB (4-bit)
  - Frozen (not trained)

Step 2: Add LoRA adapters in fp16/bf16
  - Small additional matrices (~50 MB)
  - These ARE trained

Step 3: Train
  - Forward: 4-bit base + fp16 LoRA
  - Backward: gradients only for LoRA params
  - Optimizer: only stores states for LoRA params

Memory comparison (7B model):
  Full fine-tune (fp16): ~60 GB
  LoRA (fp16 base):      ~16 GB
  QLoRA (4-bit base):    ~6 GB    <-- Fits on consumer GPU!
```

### 2. NormalFloat4 (NF4)

```
Neural network weights follow a bell curve (normal distribution):

     *****
    *     *
   *       *
  *         *
 *           *
*             *
-3  -2  -1  0  +1  +2  +3  (standard deviations)

Regular 4-bit (16 levels evenly spaced):
  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
  Wastes levels on the tails where few weights exist

NF4 (16 levels optimally spaced for normal distribution):
  |    |  | ||| ||| |  |    |
  More levels near 0 (where most weights are)
  Fewer levels in the tails (where few weights are)

Result: NF4 loses less information than regular int4
```

### 3. BitsAndBytesConfig

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,              # Use 4-bit quantization
    bnb_4bit_quant_type="nf4",      # NormalFloat4 (best for weights)
    bnb_4bit_compute_dtype=torch.bfloat16,  # Compute in bf16
    bnb_4bit_use_double_quant=True, # Double quantization
)
```

### 4. Double Quantization

```
Regular quantization:
  Weights: 4 bits per param
  Scale factors: 32 bits per group (one scale per 64 weights)
  Overhead: 32/64 = 0.5 extra bits per weight

Double quantization:
  Weights: 4 bits per param
  Scale factors: quantized to 8 bits (then their scales are fp32)
  Overhead: 8/64 + 32/64/256 = 0.127 extra bits per weight

  Saves ~0.37 bits per parameter
  For a 7B model: 0.37 * 7B / 8 = 324 MB saved!
```

### 5. Paged Optimizers

```
Problem: Even with QLoRA, optimizer states can be large

Solution: Use paged memory (like virtual memory in operating systems)
  - Optimizer states stored in CPU RAM
  - Paged to GPU when needed
  - Prevents OOM (out of memory) errors on large models

In practice: use paged_adamw_32bit or paged_adamw_8bit optimizer
```

### 6. Memory Breakdown

```
7B model QLoRA training:

Base model (4-bit NF4):        3.5 GB
LoRA adapters (bf16):          0.05 GB
LoRA gradients:                0.05 GB
LoRA optimizer states:         0.2 GB
Activations (batch_size=1):    0.5 GB
CUDA overhead:                 ~1 GB
                              ---------
Total:                         ~5.3 GB  (fits on 6GB GPU!)

Compare with full fine-tuning:
Base model (fp16):             14 GB
Gradients (fp16):              14 GB
Optimizer states (fp32):       28 GB
Activations:                   4 GB
                              ---------
Total:                         ~60 GB (needs A100!)
```

### 7. Quality Comparison

The QLoRA paper showed that 4-bit QLoRA matches 16-bit full fine-tuning quality:

| Method           | Params Trained | Memory  | Quality (MMLU) |
|-----------------|---------------|---------|----------------|
| Full fine-tune  | 100%          | 60 GB   | Baseline       |
| LoRA (fp16)     | 0.2%          | 16 GB   | 99% of full    |
| QLoRA (4-bit)   | 0.2%          | 6 GB    | 99% of full    |
| QLoRA (4-bit)   | 0.2%          | 6 GB    | Sometimes better (regularization effect) |

## Code Walkthrough

**Files:**
- `qlora_training.py` -- Loads a model in 4-bit with BitsAndBytesConfig, applies LoRA, fine-tunes with QLoRA, shows memory usage, and compares with full fine-tuning memory requirements

### qlora_training.py
This script demonstrates the full QLoRA pipeline. It loads a model in 4-bit precision, shows the memory savings compared to fp16, applies LoRA adapters, and fine-tunes on instruction data. The key educational value is seeing the concrete memory numbers: how much GPU memory is used at each stage, and how QLoRA makes fine-tuning possible on hardware that could never handle full fine-tuning.

## How to Run

```bash
cd module05_finetuning/step05_qlora/

# Install dependencies
pip install bitsandbytes peft trl

python qlora_training.py
```

Requires a CUDA GPU (bitsandbytes requires CUDA for 4-bit quantization).

## Exercises

1. **Memory Measurement**: Load the same model in fp32, fp16, int8, and int4. Print `torch.cuda.memory_allocated()` after each. Create a bar chart of the results.

2. **NF4 vs FP4**: Try `bnb_4bit_quant_type="fp4"` vs `"nf4"`. Compare generation quality on the same prompt. Does NF4 produce noticeably better output?

3. **Double Quantization Impact**: Train with and without `bnb_4bit_use_double_quant`. Measure memory savings and compare output quality.

4. **Scaling Up**: If you have access to a 24GB+ GPU, try QLoRA on a larger model (Gemma 9B or Llama 3.1 8B). How does quality compare to QLoRA on a 2B model?

5. **Batch Size vs Memory**: With QLoRA on a 2B model, find the maximum batch size that fits in GPU memory. Then use gradient accumulation to simulate 4x that batch size. Compare training loss curves.

## Key Takeaway

QLoRA = 4-bit quantized base model + LoRA adapters. This combination reduces memory requirements by ~10x compared to full fine-tuning, making it possible to fine-tune 7B models on consumer GPUs and 70B models on a single professional GPU. The key innovations -- NF4 quantization, double quantization, and paged optimizers -- maintain quality while dramatically reducing memory. QLoRA has become the standard recipe for fine-tuning large language models in resource-constrained settings.
