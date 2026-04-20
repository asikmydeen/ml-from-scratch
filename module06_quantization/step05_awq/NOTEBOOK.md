# Step 05: AWQ (Activation-Aware Weight Quantization)

## Prerequisites
- Module 06, Steps 01-04 (Number formats, quantization from scratch, bitsandbytes, GPTQ)
- Understanding of why some weights matter more than others
- CUDA GPU (AWQ uses GPU for quantization)

## The Big Idea

AWQ (Activation-Aware Weight Quantization) starts from a deceptively simple observation: **not all weights are equally important**. A small fraction of weight channels (about 1%) are disproportionately important for model quality -- and this importance can be determined by looking at the **activation magnitudes**, not the weights themselves. Channels that consistently produce large activations are "salient" and need to be preserved more carefully during quantization.

The naive approach would be to keep salient channels in higher precision (mixed-precision decomposition, like LLM.int8()). But AWQ does something cleverer: instead of using different precisions, it **scales up the salient weights before quantization** so they occupy more of the quantization range. This per-channel scaling reduces quantization error on the important weights at the cost of slightly more error on the unimportant ones -- a trade that dramatically improves overall model quality.

The key equation is simple: for each channel, multiply the weights by a scaling factor `s` before quantization, then divide by `s` after dequantization. The optimal `s` is found by minimizing the quantization error, and it turns out to correlate strongly with the average activation magnitude of each channel. AWQ achieves quality competitive with GPTQ while being **faster to quantize** (no Hessian computation) and **more robust** (no sensitivity to calibration data distribution).

## Key Concepts

### 1. The Salient Channel Observation

```
Typical linear layer: y = W @ x

Activation magnitudes across channels vary enormously:
  Channel 0:  avg |x_0| = 0.01   (rarely active)
  Channel 1:  avg |x_1| = 0.02
  Channel 2:  avg |x_2| = 15.7   <-- SALIENT (100x larger)
  Channel 3:  avg |x_3| = 0.03
  Channel 4:  avg |x_4| = 12.3   <-- SALIENT
  ...

Insight: If channel 2 has 100x larger activations, then the weights
in column 2 of W have 100x more impact on the output.

Quantization error in column 2 gets amplified by 100x in the output!
  output_error ~ quantization_error * activation_magnitude

Therefore: protect the weights in salient channels!
```

### 2. Why Scaling Works Better Than Mixed Precision

```
Approach 1: Mixed precision (LLM.int8())
  Keep salient channels in fp16, rest in int8.
  Problem: Hardware doesn't efficiently mix precisions.
  The fp16 path is slow and complex.

Approach 2: Per-channel scaling (AWQ)
  Before quantization, scale up salient weights:
    W_scaled[:, c] = W[:, c] * s_c

  Then quantize everything uniformly to 4-bit.

  At inference, divide by s_c after dequantization:
    y = (dequant(quantize(W * diag(s)))) * diag(1/s) @ x
    y = dequant(quantize(W * diag(s))) @ (x / s)

  Equivalent to: absorb the 1/s into the ACTIVATION instead.
  The scaling factor becomes part of the preceding layer's output.

  Result: Everything stays in 4-bit. No mixed precision needed.
  The salient weights just get more quantization levels.

Example (3-bit, 8 levels):
  Without scaling:                With scaling (s=4):
  w = 0.50 -> q = 4 -> 0.57      w*4 = 2.00 -> q = 7 -> 2.00
  error = 0.07                     error = 0.00 (after /4)

  Scaling reduced the error on the important weight!
```

### 3. Finding Optimal Scaling Factors

```
The optimization problem:
  For each channel c, find s_c that minimizes:
    ||Q(w_c * s_c) / s_c - w_c||^2 * avg(|x_c|)^2

  Where Q() is the quantization function.

  The second term (activation magnitude squared) weights the error
  by how much it matters for the output.

Simple approximation (used in practice):
  s_c = (avg |x_c|)^alpha

  Where alpha is searched over [0, 1] to find the best value.
  Typical optimal alpha: 0.5 - 0.75

  alpha = 0: no scaling (uniform quantization)
  alpha = 1: scale proportional to activation magnitude
  optimal alpha: balance between protecting salient weights
                 and not hurting non-salient weights

Search process:
  For alpha in [0.0, 0.1, 0.2, ..., 0.9, 1.0]:
    Compute s = activation_magnitudes ^ alpha
    Quantize W * diag(s)
    Measure output error
  Pick alpha with lowest error
```

### 4. AWQ vs GPTQ

```
                     AWQ                GPTQ
  --------------------------------------------------------
  Core idea          Scale salient      Error compensation
                     channels up        across columns

  Uses Hessian?      No                 Yes
  Uses activations?  Yes (magnitudes)   Yes (for Hessian)

  Quantization       Fast (per-channel  Slow (column-by-
  speed              scaling search)    column + Cholesky)

  Calibration data   Less sensitive     More sensitive
  sensitivity        (only magnitudes)  (full Hessian)

  Quality at 4-bit   Excellent          Excellent
                     (comparable)       (comparable)

  Robustness         More robust        Can be sensitive
                     (simple scaling)   (Hessian quality)

  Integration        Easy (just scale)  Needs special
                                        inference kernel

  AWQ advantage: simpler algorithm, faster quantization,
    more robust to calibration data distribution.
  GPTQ advantage: mathematically optimal (within its assumptions),
    works without activation statistics.
```

### 5. AutoAWQ Library

```python
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

# Step 1: Load model and tokenizer
model = AutoAWQForCausalLM.from_pretrained("model_name")
tokenizer = AutoTokenizer.from_pretrained("model_name")

# Step 2: Configure quantization
quant_config = {
    "zero_point": True,      # Use zero-point quantization
    "q_group_size": 128,     # Group size for quantization
    "w_bit": 4,              # 4-bit weights
    "version": "GEMM",       # Kernel version (GEMM or GEMV)
}

# Step 3: Quantize
model.quantize(
    tokenizer,
    quant_config=quant_config,
    calib_data="pileval",     # Calibration dataset
)

# Step 4: Save
model.save_quantized("output_dir")
tokenizer.save_pretrained("output_dir")

# Later: Load quantized model
model = AutoAWQForCausalLM.from_quantized("output_dir")
```

### 6. GEMM vs GEMV Kernels

```
AWQ offers two inference kernel variants:

GEMM (General Matrix Multiply):
  - Optimized for BATCHED inference (batch_size > 1)
  - Better throughput for high-traffic serving
  - Dequantize weights on-the-fly during matmul
  - Default and most commonly used

GEMV (General Matrix-Vector):
  - Optimized for SINGLE-TOKEN generation
  - Better latency for interactive use
  - Processes one token at a time more efficiently
  - Good for chat/interactive applications

Choose based on your use case:
  - API serving many users -> GEMM
  - Interactive chat app -> GEMV
  - Batch processing -> GEMM
  - Single user, low latency -> GEMV
```

### 7. Practical Quality Comparison

```
Perplexity on WikiText-2 (lower = better):

Model          fp16      GPTQ-4bit   AWQ-4bit    RTN-4bit
---------      -----     ---------   --------    --------
Llama-2 7B     5.47      5.61        5.60        6.29
Llama-2 13B    4.88      5.01        4.97        5.43
Llama-2 70B    3.32      3.41        3.41        3.75

Key observations:
  - AWQ and GPTQ achieve nearly identical quality
  - Both are dramatically better than RTN (round-to-nearest)
  - Larger models are more robust to quantization
  - The gap between fp16 and AWQ/GPTQ is ~2-3% perplexity
```

## Code Walkthrough

**Files:**
- `awq_quantization.py` -- Simulate the AWQ algorithm from scratch in NumPy, then demonstrate AutoAWQ library usage (if installed). Compare AWQ, GPTQ (simulated), and RTN on the same matrix. Benchmark and compare quality.

### awq_quantization.py
This script builds intuition for AWQ's core idea: activation-aware scaling. It starts with a NumPy simulation showing how scaling salient channels before quantization reduces output error, then searches for optimal scaling factors. If AutoAWQ is installed, it demonstrates the full library workflow on a real model.

## How to Run

```bash
cd module06_quantization/step05_awq/
pip install autoawq
python awq_quantization.py
```

Requires CUDA GPU for AutoAWQ. The NumPy simulation runs on CPU.

## Exercises

1. **Alpha Search**: Implement a finer-grained search for optimal alpha (0.01 increments instead of 0.1). Plot quantization error vs alpha. Is the relationship smooth?

2. **AWQ vs GPTQ Head-to-Head**: Using the same small model and calibration data, quantize with both AWQ and GPTQ. Compare perplexity, speed, and memory usage on 20 diverse prompts.

3. **Salient Channel Analysis**: For a real model (e.g., GPT-2), identify the top 1% most salient channels (by activation magnitude). Which layers have the most salient channels? Are they concentrated in attention or MLP layers?

4. **Robustness Test**: Quantize a model with calibration data from different domains (Wikipedia, code, legal text, social media). How much does the AWQ result vary across domains? Compare with GPTQ's sensitivity.

5. **Combined Scaling**: What if you apply AWQ scaling first, then run GPTQ on the scaled weights? Does combining the two methods improve quality beyond either alone?

## Key Takeaway

AWQ improves quantization quality by protecting the weights that matter most -- those in channels with large activation magnitudes. Rather than using mixed precision (complex, slow), AWQ scales up salient weights before quantization so they get more of the quantization range. The optimal scaling factors are found with a simple grid search over a single parameter (alpha). This achieves quality competitive with the more complex GPTQ method while being faster, simpler, and more robust to calibration data distribution. For practical use, AWQ and GPTQ are both excellent 4-bit quantization methods; choose AWQ when you want simpler quantization and GPTQ when you want mathematical optimality.
