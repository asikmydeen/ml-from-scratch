# Step 01: Number Formats for Machine Learning

## Prerequisites
- Basic understanding of binary numbers (1s and 0s)
- Knowing what a "parameter" is in a neural network
- Module 01 (Neural network basics)

## The Big Idea

Every number in a computer is stored as a sequence of bits (0s and 1s). The **format** you choose -- how many bits, and how they are interpreted -- determines three things: **range** (how big/small the numbers can be), **precision** (how accurately you can represent values between integers), and **memory** (how much space each number takes). For machine learning, this choice has massive practical implications.

A 7-billion parameter model in 32-bit format requires 28 GB of memory. The same model in 16-bit requires 14 GB. In 8-bit, 7 GB. In 4-bit, just 3.5 GB. That is the difference between needing a $10,000 GPU and running on a laptop. Understanding number formats lets you make informed decisions about this tradeoff between quality and efficiency.

The key formats in ML are: **float32** (full precision, the "gold standard"), **float16** (half precision, saves memory but has limited range), **bfloat16** (brain floating point -- same range as float32 but less precision, excellent for training), **int8** (8-bit integer, 256 possible values), and **int4** (4-bit integer, just 16 possible values). Each has a role: float32 for research and debugging, bfloat16 for training, and int8/int4 for efficient inference.

## Key Concepts

### 1. IEEE 754 Float32 (Single Precision)

```
32 bits total:
+---+----------+-----------------------+
| S |  Exponent |      Mantissa         |
| 1 |  8 bits   |      23 bits          |
+---+----------+-----------------------+

S: Sign bit (0 = positive, 1 = negative)
Exponent: 8 bits -> range of 2^(-126) to 2^(127) -> HUGE range
Mantissa: 23 bits -> ~7 decimal digits of precision

Range:    +/- 3.4 x 10^38 (enormous)
Precision: ~7 decimal digits
Memory:    4 bytes per number

Example: 3.14159 in float32
  Sign:     0 (positive)
  Exponent: 10000000 (128, biased)
  Mantissa: 10010010000111111011011
```

### 2. Float16 (Half Precision)

```
16 bits total:
+---+------+------------+
| S | Exp  |  Mantissa   |
| 1 | 5 bits| 10 bits     |
+---+------+------------+

Range:    +/- 65,504 (LIMITED -- can overflow!)
Precision: ~3 decimal digits
Memory:    2 bytes per number (50% savings vs fp32)

Problem: Values larger than 65,504 become infinity (overflow)
         Values smaller than ~6e-8 become zero (underflow)
         This causes NaN errors during training!
```

### 3. BFloat16 (Brain Floating Point)

```
16 bits total:
+---+----------+--------+
| S | Exponent |Mantissa|
| 1 |  8 bits  | 7 bits |
+---+----------+--------+

Range:    +/- 3.4 x 10^38 (SAME as float32!)
Precision: ~2 decimal digits (less than fp16)
Memory:    2 bytes per number

Why bf16 is better than fp16 for training:
  - Same RANGE as float32 (no overflow during training)
  - Less precision, but that's OK (gradients are noisy anyway)
  - Invented by Google Brain specifically for ML training

            Range          Precision    Memory
  fp32:     Excellent      Excellent    4 bytes
  fp16:     LIMITED        Good         2 bytes
  bf16:     Excellent      OK           2 bytes  <-- Best for training
```

### 4. Int8 (8-bit Integer)

```
8 bits total:
+--------+
| Value  |
| 8 bits |
+--------+

Signed:   -128 to +127 (256 levels)
Unsigned: 0 to 255 (256 levels)
Memory:   1 byte per number

Used for: Inference quantization
  Map continuous weights to 256 discrete levels
  Quality loss is usually minimal
```

### 5. Int4 (4-bit Integer)

```
4 bits total:
+------+
|Value |
|4 bits|
+------+

Signed:   -8 to +7 (16 levels)
Unsigned: 0 to 15 (16 levels)
Memory:   0.5 bytes per number

Only 16 possible values! Yet neural networks are remarkably
robust to this level of quantization.
```

### 6. Memory Calculations

```
Model Size = Parameters x Bytes Per Parameter

  Model     fp32     fp16/bf16    int8     int4
  -------   ------   ---------    ------   ------
  125M      500 MB   250 MB       125 MB   63 MB
  1B        4.0 GB   2.0 GB       1.0 GB   0.5 GB
  3B        12 GB    6.0 GB       3.0 GB   1.5 GB
  7B        28 GB    14 GB        7.0 GB   3.5 GB
  13B       52 GB    26 GB        13 GB    6.5 GB
  70B       280 GB   140 GB       70 GB    35 GB
  405B      1.6 TB   810 GB       405 GB   203 GB

Rule of thumb: Each halving of bits halves the memory.
```

### 7. Range vs Precision Tradeoffs

```
Format    Bits   Range              Precision         ML Use Case
------    ----   ---------          ---------         -----------
fp32      32     +/- 3.4e38        ~7 digits         Research, debugging
tf32      19     +/- 3.4e38        ~4 digits         NVIDIA Ampere training
bf16      16     +/- 3.4e38        ~2 digits         Training (recommended)
fp16      16     +/- 65,504        ~3 digits         Inference, some training
fp8       8      +/- 448           ~2 digits         Inference (new GPUs)
int8      8      -128 to 127       exact integers    Inference quantization
int4      4      -8 to 7           exact integers    Aggressive quantization
```

## Code Walkthrough

**Files:**
- `number_formats.py` -- Shows binary representation of numbers in different formats, demonstrates overflow/underflow in fp16, compares precision loss across formats, and calculates model memory requirements

### number_formats.py
This script makes number formats tangible. It shows the actual binary representation of numbers, demonstrates what happens when fp16 overflows (spoiler: infinity), compares how precisely each format can represent the same number, and calculates real model memory requirements. The most important part is the precision comparison -- seeing that bf16 keeps the range of fp32 while sacrificing some precision.

## How to Run

```bash
cd module06_quantization/step01_number_formats/
python number_formats.py
```

No GPU required -- this runs entirely on CPU.

## Exercises

1. **Binary Explorer**: Modify the script to print the binary representation of -1.0, 0.0, and 3.14159 in all formats. How does the sign bit work?

2. **Overflow Hunt**: Find the exact value where fp16 overflows to infinity. Hint: it is between 65,504 and 65,536. What about the smallest positive non-zero fp16 value?

3. **Precision Test**: Add 1.0 + 1e-4 in fp32, fp16, and bf16. In which formats is the result exactly 1.0001? In which does the small addition get lost?

4. **Model Calculator**: Write a function that takes a model name from the Hub, loads only its config, and calculates memory requirements for all formats (fp32, fp16, bf16, int8, int4). Account for the embedding layer separately.

5. **Mixed Precision Simulation**: Simulate mixed-precision training: keep the master weights in fp32, compute gradients in bf16, then update the fp32 weights. Show that this is more stable than pure bf16 training.

## Key Takeaway

The choice of number format directly determines how much memory your model needs and whether it fits on your hardware. Float32 is the gold standard but uses 4 bytes per parameter. BFloat16 halves the memory while keeping the same range as float32 -- making it ideal for training. Int8 and int4 are for inference quantization, reducing memory by 4-8x with minimal quality loss. Always think about number formats when working with large models: the difference between fp32 and int4 is an 8x reduction in memory, which often determines whether you can run a model at all.
