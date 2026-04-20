# Step 03: LoRA Theory

## Prerequisites
- Module 01 (Neural networks, weight matrices)
- Module 05, Steps 01-02 (Transfer learning, SFT)
- Basic linear algebra (matrix multiplication, rank)

## The Big Idea

Full fine-tuning updates **every** parameter in the model. For a 7B parameter model, that means storing 7 billion gradient values, 7 billion optimizer states, and the updated 7 billion weights -- requiring ~60GB of GPU memory just for the training state. For a 70B model, it is physically impossible on any single GPU. Is there a smarter way?

LoRA (Low-Rank Adaptation) is based on a profound observation: when you fine-tune a large model, the **weight changes are low-rank**. This means the update matrix (the difference between fine-tuned weights and original weights) can be well-approximated by the product of two much smaller matrices. Instead of updating a 4096x4096 matrix (16 million parameters), you learn two matrices: 4096x16 and 16x4096 (131,072 parameters total) -- a 99% reduction.

The intuition is that fine-tuning for a specific task only needs to adjust the model along a few important "directions" in weight space, not all possible directions. It is like steering a ship: you do not redesign the entire hull, you just adjust the rudder (low-rank change) to change direction. This insight makes fine-tuning accessible on consumer hardware: you can fine-tune a 7B model on a single 24GB GPU, or even a 70B model on a single 48GB GPU (with quantization).

## Key Concepts

### 1. The Problem: Full Fine-Tuning is Expensive

```
Full fine-tuning of a 7B model:

Model weights (fp16):      14 GB
Gradients (fp16):          14 GB
Optimizer states (fp32):   28 GB   (Adam stores 2 states per param)
Activations:               ~5 GB   (depends on batch size)
                          --------
Total:                     ~60 GB   <-- Needs expensive GPU!

For 70B:                   ~600 GB  <-- Impossible on 1 GPU
```

### 2. The LoRA Insight: Weight Changes Are Low-Rank

```
Original weight:  W0    (d x d matrix, e.g., 4096 x 4096)
After fine-tuning: W0 + delta_W

Key observation: delta_W has LOW RANK
  - delta_W is d x d but most of its "information" lies in a
    much smaller space
  - We can approximate: delta_W ~ A * B
    where A is (d x r) and B is (r x d), with r << d

Original: delta_W has d*d = 16,777,216 parameters
LoRA:     A*B has d*r + r*d = 2*d*r = 2*4096*16 = 131,072 parameters
Savings:  99.2% fewer parameters!
```

### 3. Low-Rank Decomposition (The Math)

```
The fine-tuned output:    h = (W0 + delta_W) * x
                          h = W0*x + delta_W*x

With LoRA:                h = W0*x + (A*B)*x
                          h = W0*x + A*(B*x)   <-- compute B*x first (cheaper)

Where:
  W0: Original frozen weights    (d x d)    -- NOT updated
  A:  LoRA down-projection       (d x r)    -- Trained
  B:  LoRA up-projection         (r x d)    -- Trained
  r:  Rank (typically 4, 8, 16, 32)
  x:  Input                      (d x 1)
  h:  Output                     (d x 1)

Initialization:
  A: Random Gaussian (small values)
  B: Zero (so delta_W = A*B = 0 at the start)
  This means LoRA starts as an identity: h = W0*x + 0 = W0*x
```

### 4. Which Layers to Target

LoRA is typically applied to the attention layers:

```
Transformer Block:
  +--------------------+
  | Self-Attention     |
  |  Q = Wq * x       |  <-- Apply LoRA to Wq  (common)
  |  K = Wk * x       |  <-- Apply LoRA to Wk  (sometimes)
  |  V = Wv * x       |  <-- Apply LoRA to Wv  (common)
  |  O = Wo * attn     |  <-- Apply LoRA to Wo  (common)
  +--------------------+
  | Feed-Forward (MLP) |
  |  up = Wup * x     |  <-- Can apply LoRA (sometimes)
  |  down = Wdown * h  |  <-- Can apply LoRA (sometimes)
  +--------------------+

Common choices:
  - Q and V only (original LoRA paper): Good baseline
  - Q, K, V, O (QKV attention): Better results
  - All linear layers: Best results, more parameters
```

### 5. Rank (r) and Alpha (scaling factor)

```
r (rank): Controls the expressiveness of the adaptation
  r=4:   Very few parameters, limited adaptation
  r=8:   Common default, good balance
  r=16:  More expressive, slight memory increase
  r=32:  High expressiveness, approaches full fine-tuning quality
  r=64:  Diminishing returns for most tasks

alpha (scaling): Controls the magnitude of the LoRA update
  The actual update is scaled: delta_W = (alpha / r) * A * B

  alpha = r:    Scale factor of 1 (normal)
  alpha = 2*r:  Scale factor of 2 (stronger adaptation)

  Rule of thumb: set alpha = r or alpha = 2*r
```

### 6. Parameter Savings Calculation

```
Example: Llama 3.2 3B model

Attention dimensions per layer:
  hidden_size = 3072
  num_layers = 28

Full fine-tuning (Q, K, V, O per layer):
  4 * 3072 * 3072 * 28 = 1,056,964,608 parameters

LoRA with r=16 (Q, K, V, O per layer):
  4 * 2 * 3072 * 16 * 28 = 11,010,048 parameters

Savings: 99.0% fewer trainable parameters!

  Full:  1,056,964,608 params * 2 bytes = 2.01 GB (just the weights)
  LoRA:  11,010,048 params * 2 bytes    = 0.02 GB (the adapters)
  + Optimizer states for LoRA only:     = 0.08 GB
  Total LoRA overhead:                  = 0.10 GB (vs 8+ GB for full)
```

### 7. LoRA vs Other PEFT Methods

| Method        | Trainable Params | Quality  | Memory    | Concept                    |
|---------------|-----------------|----------|-----------|----------------------------|
| Full Fine-tune| 100%            | Best     | Very High | Update everything           |
| LoRA          | 0.1-1%          | Very Good| Low       | Low-rank weight updates     |
| QLoRA         | 0.1-1%          | Very Good| Very Low  | LoRA + quantized base       |
| Prefix Tuning | <0.1%          | Good     | Very Low  | Learnable prefix tokens     |
| Adapters      | 1-5%            | Good     | Low       | Small networks inserted     |
| Prompt Tuning | <0.01%         | Fair     | Very Low  | Learnable soft prompts      |

## Code Walkthrough

**Files:**
- `lora_math.py` -- Demonstrates low-rank decomposition with NumPy. Creates a weight matrix, computes its low-rank approximation, shows the parameter savings, and measures approximation quality.

### lora_math.py
This script makes the math of LoRA concrete. It creates a realistic weight matrix, computes its SVD (singular value decomposition) to show that most information concentrates in the top few singular values, and then demonstrates that a rank-16 approximation of a 768x768 matrix captures most of the information while using only 2% of the parameters. This is exactly the insight that makes LoRA work.

## How to Run

```bash
cd module05_finetuning/step03_lora_theory/
python lora_math.py
```

No GPU required -- this is pure NumPy math.

## Exercises

1. **Rank Exploration**: Modify `lora_math.py` to compute approximation error for ranks 1, 2, 4, 8, 16, 32, 64, 128. Plot the error vs rank. At what rank does the error become negligible?

2. **Real Weight Analysis**: Load the weights from a pre-trained model (e.g., DistilBERT's attention Q matrix) and compute its SVD. How quickly do the singular values decay? Does this support the low-rank hypothesis?

3. **Scaling Factor Math**: Implement the alpha scaling: `delta_W = (alpha/r) * A * B`. Try different alpha/r ratios and observe how the magnitude of updates changes. Why does this matter?

4. **Parameter Budget**: Given a 7B parameter model with hidden_size=4096, 32 layers, and Q/K/V/O attention: calculate the number of trainable parameters for r=4, 8, 16, 32, 64. At what rank does LoRA reach 1% of the total parameters?

5. **Initialization Matters**: In `lora_math.py`, change the initialization (random A, random B instead of random A, zero B). What happens to the model output at step 0? Why does zero-initialization of B matter?

## Key Takeaway

LoRA exploits the fact that fine-tuning weight changes are inherently low-rank -- you can represent them as the product of two small matrices instead of one large matrix. This reduces trainable parameters by 99%+, cuts memory requirements dramatically, and produces tiny adapter files (MBs instead of GBs). The key hyperparameters are rank (r, typically 8-16) and target modules (usually attention Q/V at minimum). LoRA makes fine-tuning large models practical on consumer hardware without significant quality loss.
