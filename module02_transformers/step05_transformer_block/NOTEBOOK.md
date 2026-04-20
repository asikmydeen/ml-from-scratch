# Step 05: The Transformer Block

## Prerequisites
- Step 03 (self-attention) and Step 04 (multi-head attention)
- Understanding of neural network layers (Module 01)

## The Big Idea

A transformer block is the repeating unit of all transformer models. GPT-2 stacks 12 blocks. GPT-3 stacks 96. Llama 3 stacks 80. Each block is identical in structure: **multi-head attention** followed by a **feed-forward network**, with **residual connections** and **layer normalization** around each.

You already understand multi-head attention (Step 04). The remaining pieces -- the feed-forward network, residual connections, and layer normalization -- are surprisingly simple but critically important. The feed-forward network acts as a "memory bank" that stores learned knowledge. Residual connections enable training deep networks by providing shortcut paths for gradients. Layer normalization stabilizes training by keeping activations in a healthy range.

Together, these four components form a transformer block that can be stacked to arbitrary depth. Understanding this block means understanding 95% of every modern language model's architecture.

## Key Concepts

### 1. The Full Transformer Block

```
Input x
    │
    ├──────────────────────┐
    │                      │ (residual connection)
    ▼                      │
 LayerNorm                 │
    │                      │
    ▼                      │
 Multi-Head Attention      │
    │                      │
    ▼                      │
    + ◄────────────────────┘  (add residual)
    │
    ├──────────────────────┐
    │                      │ (residual connection)
    ▼                      │
 LayerNorm                 │
    │                      │
    ▼                      │
 Feed-Forward Network      │
    │                      │
    ▼                      │
    + ◄────────────────────┘  (add residual)
    │
    ▼
 Output
```

Input and output have the SAME shape: `(batch, seq_len, d_model)`. This is what allows stacking.

### 2. Residual Connections (The Shortcut)

```python
output = x + sublayer(x)     # NOT just: output = sublayer(x)
```

The `+ x` part is the residual connection. Why?

**Problem**: In deep networks (96 layers), gradients must flow all the way back. Each layer's gradient is a product of all subsequent layers' gradients. If any layer's gradient is < 1, the chain product shrinks exponentially (vanishing gradients).

**Solution**: Residual connections provide a "highway" for gradients:
```
Gradient of (x + f(x)) w.r.t. x = 1 + df/dx
```
The `1` term means gradients always flow through, even if `df/dx` is small. This is why we can train networks with 100+ layers.

### 3. Layer Normalization

Layer normalization normalizes each sample independently across the feature dimension:

```
LayerNorm(x) = gamma * (x - mean) / sqrt(variance + eps) + beta
```

Where `mean` and `variance` are computed per-token (across the d_model dimension), and `gamma` and `beta` are learnable scale and shift parameters.

| Component | Shape |
|---|---|
| Input x | (batch, seq_len, d_model) |
| Mean, Var | (batch, seq_len, 1) -- computed per token |
| gamma, beta | (d_model,) -- learnable |
| Output | (batch, seq_len, d_model) |

**Why normalize?** Without it, activations can grow or shrink as they pass through layers, making training unstable. LayerNorm keeps values in a reasonable range at every layer.

**Pre-norm vs Post-norm**: The original transformer put LayerNorm after each sublayer (post-norm). Modern models (GPT-2, Llama) put it before (pre-norm), which trains more stably. Our implementation uses pre-norm.

### 4. Feed-Forward Network (FFN)

The FFN is a two-layer MLP applied to each token independently:

```
FFN(x) = Linear2(activation(Linear1(x)))

Linear1: (d_model) → (d_ff)        expand
activation: GELU or SiLU            nonlinearity
Linear2: (d_ff) → (d_model)        compress back
```

Typical sizes:
- d_model = 768, d_ff = 3072 (4x expansion, GPT-2)
- d_model = 4096, d_ff = 11008 (Llama 2)

**What does the FFN do?** Research suggests it acts as a **key-value memory**. The first layer's weights store "keys" (patterns to match) and the second layer stores "values" (information to output). This is where factual knowledge is stored -- "Paris is the capital of France" lives in the FFN weights.

### 5. Putting It Together

```python
class TransformerBlock(nn.Module):
    def forward(self, x):
        # Sub-block 1: Multi-head attention with residual
        residual = x
        x = self.norm1(x)
        x = self.attention(x)
        x = residual + x

        # Sub-block 2: FFN with residual
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x

        return x
```

### 6. Stacking Blocks

A full transformer is just N identical blocks in sequence:

```
blocks = [TransformerBlock() for _ in range(n_layers)]

x = token_embeddings + positional_encoding
for block in blocks:
    x = block(x)
output = final_norm(x)
```

Each block refines the representation. Early blocks capture local patterns (syntax). Later blocks capture global patterns (semantics, reasoning). The residual connections ensure information from early layers is still accessible in later ones.

### 7. Parameter Count per Block

For d_model=768, n_heads=12, d_ff=3072:

| Component | Parameters |
|---|---|
| Multi-head attention (W_Q, W_K, W_V, W_O) | 4 * 768^2 = 2.4M |
| FFN (Linear1 + Linear2) | 768*3072 + 3072*768 = 4.7M |
| Layer norms (2x) | 2 * 2 * 768 = 3K |
| **Total per block** | **~7.1M** |
| **12 blocks (GPT-2)** | **~85M** |

## Code Walkthrough

**File:** `transformer_block.py`

Builds a complete transformer block from individual components: LayerNorm, multi-head attention, FFN, and residual connections. Stacks multiple blocks to form a small transformer. Shows data flowing through the full pipeline with shape annotations at every step.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module02_transformers/step05_transformer_block/
python transformer_block.py
```

## Exercises

### Exercise 1: Remove Residual Connections
Comment out the residual additions (`x = residual + x`). Pass random data through 12 stacked blocks. Do the output values explode or vanish?

### Exercise 2: Remove Layer Normalization
Remove the LayerNorm calls. Pass random data through 12 blocks. Compare the mean and variance of the output to the residual-only version.

### Exercise 3: FFN Expansion Ratio
Try d_ff = 1x, 2x, 4x, 8x of d_model. How does the parameter count change? The 4x ratio is standard but not universal.

### Exercise 4: RMSNorm
Replace LayerNorm with RMSNorm (used in Llama): just normalize by root mean square, no mean subtraction. Compare stability.

### Exercise 5: Activation Functions
Replace GELU with SiLU (Swish) and ReLU in the FFN. Modern models use SiLU. Does it affect the output distribution?

## Key Takeaway

A transformer block is: multi-head attention + FFN + residual connections + layer normalization. Attention lets tokens communicate. FFN processes each token through a learned memory. Residual connections enable deep stacking. LayerNorm keeps training stable. Stack N of these blocks, add embeddings at the input and a prediction head at the output, and you have a complete language model.
