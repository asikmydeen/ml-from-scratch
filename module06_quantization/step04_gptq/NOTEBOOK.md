# Step 04: GPTQ Quantization

## Prerequisites
- Module 06, Steps 01-03 (Number formats, quantization from scratch, bitsandbytes)
- Understanding of matrix multiplication and Hessian (curvature)
- CUDA GPU (GPTQ uses GPU for quantization)

## The Big Idea

GPTQ is a **post-training quantization** method that quantizes model weights to 4-bit (or 3-bit) precision with remarkably low quality loss. Unlike the simpler round-to-nearest approach, GPTQ quantizes weights **one at a time** and compensates for each rounding error by adjusting the remaining unquantized weights. This error compensation is the key insight: instead of independently rounding each weight and accepting the accumulated error, GPTQ "redistributes" each rounding error across the remaining weights so the overall output of each layer stays as close to the original as possible.

GPTQ builds on **Optimal Brain Quantization (OBQ)**, which itself extends Optimal Brain Surgeon. The core idea uses the **Hessian matrix** (second-order information about how the loss changes with respect to weights) to determine (1) which weight to quantize next and (2) how to adjust the remaining weights to minimize the increase in loss. GPTQ makes OBQ practical for billion-parameter models by quantizing all weights in a row simultaneously using the same order, avoiding the expensive per-weight reordering that OBQ requires.

The result: a 4-bit quantized model that runs **3-4x faster** than fp16 on the same GPU (because it is memory-bound, and 4-bit weights are 4x smaller to load from memory) with quality nearly indistinguishable from the original. GPTQ requires a small **calibration dataset** (128-256 samples) to compute the Hessian, but quantization itself takes only minutes even for 70B models.

## Key Concepts

### 1. The Quantization Problem

```
Goal: Minimize the difference between original and quantized layer output

For a linear layer: y = Wx

We want to find quantized weights Q such that:
  ||Wx - Qx||^2 is minimized

Naive (round-to-nearest): Quantize each weight independently
  q_i = round(w_i / scale) * scale

Problem: Each rounding error accumulates independently.
  For a matrix with millions of weights, errors add up!

GPTQ: Quantize one weight at a time, then ADJUST remaining weights
  to compensate for the rounding error we just introduced.
```

### 2. Optimal Brain Quantization (OBQ) Foundation

```
OBQ Algorithm (per row of weight matrix):
  1. Compute the Hessian: H = 2 * X * X^T  (from calibration data)
  2. For each weight w_i (in some order):
     a. Quantize: q_i = round(w_i / scale) * scale
     b. Compute error: delta_i = w_i - q_i
     c. Update remaining weights to compensate:
        w_remaining -= delta_i * (H_inv[i, remaining] / H_inv[i, i])
  3. Result: accumulated error is near-minimal

The Hessian tells us how sensitive the output is to each weight.
Adjusting other weights based on the Hessian minimizes the output change.

OBQ problem: Requires choosing the optimal ORDER to quantize weights.
  For a row of 4096 weights, there are 4096! possible orderings.
  Even greedy selection is O(d^3) per row -- very slow.
```

### 3. GPTQ's Key Innovation

```
GPTQ simplification: Use the SAME order for all rows.
  Instead of finding the optimal order for each row,
  quantize columns left-to-right (or in a fixed lazy order).

Why this works:
  - The Hessian is the same across all rows of a weight matrix
    (it depends only on the input activations, not the weights)
  - A fixed column order means we can batch the updates
  - Rows are processed independently in parallel

Speedup: O(d^2) per row instead of O(d^3)
  Makes GPTQ practical for models with d=4096 or larger.

Additional trick: Process columns in BLOCKS of 128
  - Quantize a block of 128 columns together
  - Update remaining columns with the accumulated error
  - Reduces memory bandwidth and improves GPU utilization

  Weight Matrix W (d_out x d_in):
  +--------+--------+--------+--------+--------+
  | Block 1| Block 2| Block 3| Block 4|  ...   |
  | (128)  | (128)  | (128)  | (128)  |        |
  +--------+--------+--------+--------+--------+
  Process left to right, compensating as we go
```

### 4. Calibration Data

```
GPTQ needs calibration data to compute the Hessian.

Calibration data: 128-256 samples from the training distribution
  - Used to compute H = X^T X (input covariance)
  - NOT used for training -- no gradient updates
  - Only needs to capture typical activation patterns

Common calibration datasets:
  - C4 (common crawl): General-purpose
  - WikiText-2: English Wikipedia text
  - Custom domain data: For domain-specific models

Amount needed:
  128 samples (2048 tokens each) is typical
  More samples = slightly better Hessian estimate
  Diminishing returns beyond 256 samples

Quality is more important than quantity:
  - Diverse, representative text
  - Similar distribution to intended use case
  - Not adversarial or out-of-distribution
```

### 5. GPTQ vs Other Methods

```
                   GPTQ        BnB int8      BnB NF4       AWQ
  ---------------------------------------------------------------
  Bits             4 (or 3)    8             4             4
  Needs calib?     Yes         No            No            Yes
  Quant time       Minutes     None (OTF)    None (OTF)    Minutes
  Quality (4-bit)  Excellent   N/A (8-bit)   Good          Excellent
  Speed at infer   Fast        Medium        Medium        Fast
  Memory saving    ~75%        ~50%          ~75%          ~75%
  GPU required     Yes (quant) Yes (always)  Yes (always)  Yes (quant)

  OTF = On-The-Fly (quantization happens during model loading)

  Key difference: GPTQ pre-quantizes the model (save once, load fast)
  while BitsAndBytes quantizes during loading (slower to load, no prep)
```

### 6. AutoGPTQ Library

```python
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

# Step 1: Configure quantization
quantize_config = BaseQuantizeConfig(
    bits=4,              # 4-bit quantization
    group_size=128,      # One scale per 128 weights
    desc_act=False,      # Don't reorder by activation (faster)
    damp_percent=0.1,    # Dampening for numerical stability
)

# Step 2: Load model in fp16
model = AutoGPTQForCausalLM.from_pretrained(
    "model_name", quantize_config
)

# Step 3: Quantize with calibration data
model.quantize(calibration_dataset)

# Step 4: Save quantized model
model.save_quantized("output_dir")

# Later: Load quantized model (fast!)
model = AutoGPTQForCausalLM.from_quantized("output_dir")
```

### 7. Group Size and Its Effect

```
Group size = how many weights share one scale factor

Per-tensor (group_size = -1):
  One scale for ALL weights in a row
  Lowest overhead, worst quality
  [s] [w w w w w w w w w w w w w w w w ... w w w w]

Group size 128 (default):
  One scale per 128 weights
  Good balance of quality and overhead
  [s][w...128...w] [s][w...128...w] [s][w...128...w]

Group size 32:
  One scale per 32 weights
  Best quality, more scale overhead
  [s][w..32..w] [s][w..32..w] [s][w..32..w] [s][w..32..w]

Overhead per scale: 16 bits (fp16)
  group_size=128: 16/128 = 0.125 bits/weight overhead
  group_size=32:  16/32  = 0.5 bits/weight overhead

Effective bits per weight:
  group_size=128: 4 + 0.125 = 4.125 bits/weight
  group_size=32:  4 + 0.5   = 4.5 bits/weight
```

## Code Walkthrough

**Files:**
- `gptq_quantization.py` -- Quantize a model using AutoGPTQ (or simulate the process if AutoGPTQ is not installed). Prepare calibration data, run quantization, measure perplexity before and after, and compare model sizes.

### gptq_quantization.py
This script demonstrates the full GPTQ quantization workflow: preparing calibration data from a text corpus, configuring quantization parameters (bits, group size), running the quantization process, and evaluating the result. It shows both the AutoGPTQ library approach and a simplified from-scratch simulation of the GPTQ algorithm to build intuition about how error compensation works.

## How to Run

```bash
cd module06_quantization/step04_gptq/
pip install auto-gptq
python gptq_quantization.py
```

Requires CUDA GPU. If AutoGPTQ is not installed, the script falls back to a NumPy simulation of the GPTQ algorithm.

## Exercises

1. **Calibration Sensitivity**: Try quantizing the same model with 16, 64, 128, and 512 calibration samples. At what point does adding more samples stop improving quality?

2. **Group Size Sweep**: Quantize with group sizes of 32, 64, 128, 256, and -1 (per-tensor). Plot perplexity vs effective bits per weight. Where is the sweet spot?

3. **GPTQ from Scratch**: Implement the full GPTQ algorithm for a single linear layer in NumPy. Start with a 256x256 weight matrix, generate random calibration data, and compare with round-to-nearest quantization.

4. **3-bit Quantization**: Try quantizing to 3 bits instead of 4. How much does perplexity increase? At what point does the model become unusable?

5. **Cross-Domain Calibration**: Quantize a model using calibration data from one domain (e.g., Wikipedia) and evaluate on another domain (e.g., code, medical text). How much does domain mismatch affect quantization quality?

## Key Takeaway

GPTQ achieves near-lossless 4-bit quantization by compensating for each weight's rounding error across the remaining weights in the same layer. The key insight is that quantization errors are not independent -- adjusting nearby weights based on second-order (Hessian) information can almost perfectly cancel the error from rounding any single weight. Combined with column-blocking for GPU efficiency and a small calibration dataset, GPTQ makes it practical to compress billion-parameter models to 4 bits with minimal quality loss. The result is a pre-quantized model that loads fast and runs efficiently.
