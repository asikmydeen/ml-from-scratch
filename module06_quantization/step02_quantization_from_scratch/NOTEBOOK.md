# Step 02: Quantization from Scratch

## Prerequisites
- Module 06, Step 01 (Number formats)
- Basic NumPy (arrays, operations)
- Understanding that model weights are just matrices of numbers

## The Big Idea

Quantization is the process of mapping continuous floating-point values to a smaller set of discrete values. Think of it like converting a high-resolution photograph to a limited color palette -- you lose some detail, but the image is still recognizable and takes up much less space. For neural networks, quantization maps 32-bit or 16-bit weights to 8-bit or 4-bit integers, reducing model size by 2-8x.

The key challenge is doing this mapping in a way that minimizes information loss. Naive approaches (just rounding) can destroy model quality. Smart approaches use **calibration** (measuring the actual distribution of weights) to choose optimal scale factors that preserve the most important information. The math is straightforward: multiply weights by a scale factor, round to integers, and store the scale for later dequantization.

This step implements quantization from scratch in NumPy so you understand exactly what happens at every step. By the end, you will know what "scale factor" and "zero point" mean, why per-channel quantization is better than per-tensor, and how to measure quantization error.

## Key Concepts

### 1. Quantization and Dequantization

```
Quantization (float -> int):
  q = round(x / scale + zero_point)

Dequantization (int -> float):
  x_approx = (q - zero_point) * scale

Where:
  x:          Original float value
  q:          Quantized integer value
  scale:      Scaling factor (maps float range to int range)
  zero_point: Offset (maps float zero to an integer value)
```

### 2. Symmetric vs Asymmetric Quantization

```
Symmetric (zero_point = 0):
  float range: [-max, +max] -> int range: [-128, +127]
  scale = max(|x|) / 127
  Simpler, slightly less precise for asymmetric distributions

  Float:   -0.5     0    +0.5   +1.0
             |      |      |      |
  Int8:    -64     0    +64   +127

Asymmetric (zero_point != 0):
  float range: [min, max] -> int range: [0, 255]
  scale = (max - min) / 255
  zero_point = round(-min / scale)
  More precise for non-symmetric distributions (like ReLU outputs)

  Float:    0.0    +0.25   +0.5    +1.0
             |       |       |       |
  Int8:      0      64     128     255
```

### 3. Per-Tensor vs Per-Channel vs Per-Group

```
Per-tensor: One scale for the entire weight matrix
  Simple but imprecise (one bad outlier affects everything)

Per-channel: One scale per output channel (row)
  Better quality, standard for weight quantization

Per-group: One scale per group of values (e.g., 128 values)
  Best quality, used in GPTQ/AWQ

  Weight Matrix (4 channels x 8 values):
  Channel 0: [0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.1, 0.2]  scale_0 = 0.3/127
  Channel 1: [0.5, 0.6, 0.8, 0.9, 0.7, 0.5, 0.6, 0.8]  scale_1 = 0.9/127
  Channel 2: [0.0, 0.1, 0.0, 0.1, 0.0, 0.1, 0.0, 0.1]  scale_2 = 0.1/127
  Channel 3: [1.0, 2.0, 3.0, 2.5, 1.5, 2.0, 3.0, 2.0]  scale_3 = 3.0/127

  Per-tensor would use scale = 3.0/127 for ALL values
  Per-channel uses the right scale for each channel -> much better!
```

### 4. Calibration

```
Calibration = measuring weight distributions to choose good scales

Step 1: Collect statistics
  - min, max of each channel
  - mean, std of each channel
  - histogram of values

Step 2: Choose quantization parameters
  - scale = range / num_levels
  - zero_point = round(-min / scale)

Step 3: Apply quantization
  - q = clamp(round(x / scale + zp), 0, 255)
```

### 5. Quantization Error Measurement

```
Error metrics:
  MSE:   mean((original - dequantized)^2)
  MAE:   mean(|original - dequantized|)
  SNR:   signal_power / noise_power (higher = better)
  Cosine: cosine_similarity(original, dequantized) (1.0 = perfect)
```

## Code Walkthrough

**Files:**
- `quantize_from_scratch.py` -- Implements int8 quantization from scratch: symmetric and asymmetric, per-tensor and per-channel, error measurement, and comparison

### quantize_from_scratch.py
This script implements quantization step by step in NumPy, with no libraries to hide the details. You will see the exact math behind scale factors, zero points, clamping, and dequantization. The per-tensor vs per-channel comparison is especially illuminating -- it shows why per-channel is so much better when channels have different value ranges.

## How to Run

```bash
cd module06_quantization/step02_quantization_from_scratch/
python quantize_from_scratch.py
```

## Exercises

1. **Int4 Implementation**: Extend the script to implement int4 quantization (16 levels). How much worse is the error compared to int8?

2. **Outlier Impact**: Create a weight matrix where 99% of values are between -1 and 1, but 1% are outliers at +/- 10. Quantize with per-tensor. How badly do the outliers affect the non-outlier values?

3. **Group Size Experiment**: Implement per-group quantization with group sizes of 32, 64, 128, 256. Plot error vs group size. What is the sweet spot?

4. **Real Weights**: Load weights from a real model (DistilBERT attention layer) and quantize them. Compare the error with the synthetic weights from the script.

5. **Quantization-Aware Rounding**: Instead of simple round-to-nearest, implement "stochastic rounding" (round up with probability proportional to the fractional part). Does this reduce quantization bias?

## Key Takeaway

Quantization maps floating-point values to discrete integers using a scale factor and optional zero point. The quality depends critically on how you choose these parameters: per-channel quantization is much better than per-tensor because different channels can have very different value ranges. Implementing it from scratch reveals that quantization is just multiplication, rounding, and clamping -- simple math that produces dramatic memory savings with surprisingly small quality loss for neural networks.
