# Step 03: BitsAndBytes Quantization

## Prerequisites
- Module 06, Steps 01-02 (Number formats, quantization from scratch)
- Module 04 (Hugging Face model loading)
- CUDA GPU (bitsandbytes requires CUDA)

## The Big Idea

The bitsandbytes library brings quantization to Hugging Face models with a single configuration flag. Instead of implementing quantization yourself, you load a model with `load_in_8bit=True` or `load_in_4bit=True` and the library handles everything. It provides two key algorithms: **LLM.int8()** for 8-bit quantization and **NF4** (NormalFloat4) for 4-bit quantization.

LLM.int8() introduced a critical insight: most weights can be quantized to int8 without quality loss, but a small fraction of "outlier" features (about 0.1% of values) have unusually large magnitudes and must stay in fp16 to preserve quality. This **mixed-precision decomposition** -- doing most computation in int8 and outliers in fp16 -- achieves near-zero quality degradation while still cutting memory by ~50%.

NF4 (NormalFloat4) takes this further for 4-bit quantization. Since neural network weights follow a roughly normal (bell-curve) distribution, NF4 places its 16 quantization levels at information-theoretically optimal points for that distribution. Combined with double quantization (quantizing the quantization constants), NF4 achieves remarkably good quality at 4-bit precision. This is the format used in QLoRA.

## Key Concepts

### 1. LLM.int8() Algorithm

```
For each weight matrix W and input x:
  1. Identify outlier features (columns with max > threshold)
  2. Split into normal features and outlier features
  3. Compute normal part in int8: y_normal = quantize(W_normal) @ quantize(x_normal)
  4. Compute outlier part in fp16: y_outlier = W_outlier @ x_outlier
  5. Combine: y = dequantize(y_normal) + y_outlier

  +-------------------+     +---+
  |                   |     | N |  Normal features (99.9%)
  | Weight Matrix     | --> | O |  -> int8 computation
  |                   |     | R |
  |  *** outliers *** |     +---+
  |                   |     | O |  Outlier features (0.1%)
  +-------------------+     +---+  -> fp16 computation
```

### 2. NormalFloat4 (NF4)

```
Regular int4: 16 evenly spaced levels
  -8 -7 -6 -5 -4 -3 -2 -1  0  1  2  3  4  5  6  7

NF4: 16 levels optimally placed for normal distribution
  Levels are at quantiles of the standard normal distribution
  More levels near zero (where most weights cluster)
  Fewer levels in the tails

Normal distribution of weights:
        *****
       *     *
      *       *
     *         *
    * | | ||| ||| | | *
   NF4 levels concentrated where weights are densest
```

### 3. BitsAndBytesConfig

```python
# 8-bit quantization
config_8bit = BitsAndBytesConfig(load_in_8bit=True)

# 4-bit quantization (NF4, recommended)
config_4bit = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",          # NF4 or fp4
    bnb_4bit_compute_dtype=torch.bfloat16,  # Compute precision
    bnb_4bit_use_double_quant=True,      # Quantize the scales too
)
```

### 4. Double Quantization

Saves ~0.37 bits per parameter by quantizing the scale factors:
- Without: 4-bit weights + 32-bit scales (one per 64 weights)
- With: 4-bit weights + 8-bit scales + 32-bit meta-scales

### 5. Quality Comparison

| Method    | Memory | Speed | Quality      |
|-----------|--------|-------|-------------|
| fp16      | 2x     | 1x    | Baseline     |
| int8      | 1x     | ~0.8x | ~99.9% of fp16 |
| NF4       | 0.5x   | ~0.7x | ~99% of fp16 |
| fp4       | 0.5x   | ~0.7x | ~98% of fp16 |

### 6. When to Use Each

- **fp16/bf16**: Training, high-quality inference with enough memory
- **int8**: When you need ~50% memory savings with minimal quality loss
- **NF4**: QLoRA fine-tuning, memory-constrained inference
- **fp4**: Alternative to NF4, slightly lower quality

## Code Walkthrough

**Files:**
- `bnb_quantization.py` -- Load the same model in fp16, int8, and NF4. Compare memory usage, inference speed, and output quality.

## How to Run

```bash
cd module06_quantization/step03_bitsandbytes/
pip install bitsandbytes
python bnb_quantization.py
```

Requires CUDA GPU.

## Exercises

1. **Memory Profiling**: Load a model in fp16, int8, and 4-bit. Use `torch.cuda.memory_allocated()` to create a precise memory comparison table.

2. **Quality Benchmark**: Generate responses to 20 diverse prompts in fp16 and int8. Have someone (or another model) rate the responses. Is there a noticeable difference?

3. **Speed Test**: Time the generation of 100 tokens in each format. Plot tokens/second vs memory usage. Where is the best tradeoff?

4. **NF4 vs FP4**: Compare `bnb_4bit_quant_type="nf4"` vs `"fp4"` on the same prompts. Is NF4 noticeably better?

5. **Outlier Analysis**: Using LLM.int8(), count how many features are classified as outliers for different models. Do larger models have more outliers?

## Key Takeaway

BitsAndBytes makes quantization a one-line configuration change. LLM.int8() provides 50% memory savings with nearly zero quality loss by handling outlier features in fp16. NF4 provides 75% memory savings (vs fp16) with good quality by optimally placing quantization levels for normally-distributed weights. Use int8 when you need quality, NF4 when you need to minimize memory (especially for QLoRA fine-tuning).
