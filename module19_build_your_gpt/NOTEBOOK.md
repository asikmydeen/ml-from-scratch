# Module 19: Build Your Own GPT — From Theory to Working Model

## Prerequisites
- Module 01 (Foundations — gradients, autograd, neural nets, tensors, PyTorch)
- Module 02 (Transformers — embeddings, attention, transformer blocks, mini GPT)
- Module 03 (Training at Scale — tokenization, optimizers, LR schedules, mixed precision, gradient accumulation, distributed)
- Module 05 (Fine-tuning — transfer learning, LoRA)
- Module 06 (Quantization — number formats, bf16/fp16)
- Module 12 (Modern Architectures — MoE, small language models)
- Module 14 (Inference Optimization — KV cache, flash attention)

## The Big Idea

This is the capstone. Every concept from the previous 18 modules converges here: we build a **complete, production-style GPT language model from scratch in Rust** — not a toy tutorial model, but a real training framework capable of producing models from 50M to 2B+ parameters.

The model uses a modern Llama-style architecture (RoPE, RMSNorm, SwiGLU, weight tying) trained with AdamW, cosine LR schedule, gradient accumulation, mixed precision, and gradient clipping. Every component maps directly to something you studied in a previous module:

```
Module 01 (gradients, backprop)     → Training loop, loss computation
Module 02 (attention, embeddings)   → Self-attention, token embeddings, transformer blocks
Module 03 (BPE tokenization)        → GPT-2 tokenizer integration
Module 03 (AdamW optimizer)         → Our AdamW implementation
Module 03 (LR schedules)            → Cosine annealing with warmup
Module 03 (mixed precision)         → BF16 training
Module 03 (gradient accumulation)   → Micro-batching with accumulated gradients
Module 06 (number formats)          → BF16 vs FP32, why we cast loss to F32
Module 14 (KV cache)                → Understanding why RoPE helps with caching
```

The difference from Module 02's mini GPT: that was a ~800K parameter character-level model in Python. This is a **billion-parameter subword-level model in Rust**, using every modern technique that real LLMs use.

## Architecture Overview

```
token_ids (batch, seq_len)
    │
    ▼
┌──────────────────────┐
│   Token Embedding     │  vocab_size × d_model lookup table
│   (no positional!)    │  Position handled by RoPE in attention
└──────────┬───────────┘
           │
           ▼
┌──────────────────────────────────────────────┐
│              Transformer Block × N            │
│                                               │
│   Input ──► RMSNorm ──► Causal Attention ──+  │
│     │       (not LN!)    (with RoPE)       │  │
│     └──────────────── residual ────────────►+  │
│                                             │  │
│     +──► RMSNorm ──► SwiGLU FFN ──────────+  │
│     │    (not LN!)   (not GELU!)          │  │
│     └──────────── residual ──────────────►+  │
│                                               │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────┐
│     Final RMSNorm     │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│    LM Head (tied)     │  Reuses token embedding weights — no extra params!
│  logits = h @ E^T     │
└──────────┬───────────┘
           │
           ▼
   logits (batch, seq_len, vocab_size)
```

### What Changed From GPT-2 (Module 02) to Llama-Style (This Module)

| Component | GPT-2 (2019) | This Model (Llama-style, 2024) | Why It Changed |
|---|---|---|---|
| Position encoding | Learned absolute embeddings | RoPE (Rotary Position Embeddings) | Better length generalization, no extra parameters |
| Normalization | LayerNorm (mean + variance) | RMSNorm (just RMS) | ~15% faster, empirically equivalent |
| Feed-forward | GELU, 2 projections | SwiGLU, 3 projections | Better quality per parameter |
| Norm placement | Post-norm | Pre-norm | More stable training |
| LM Head | Separate weight matrix | Tied to token embedding | Saves vocab_size × d_model parameters |
| Bias terms | Yes | No | Small quality improvement at scale |

Every modern LLM (Llama, Gemma, Mistral, Qwen) uses this exact combination.

## Key Concepts — Mapped to What You Already Know

### 1. Token Embedding → Module 02, Step 01

You learned in Module 02 that words are mapped to dense vectors via a lookup table. This is identical — `TokenEmbedding` is a `(vocab_size, d_model)` table where each row is a token's learned representation.

The new twist: **weight tying**. Instead of having a separate output projection layer (lm_head), we reuse the embedding matrix transposed. If a token's embedding vector is `e`, then the logit for that token is `h · e` — the dot product of the hidden state with the embedding. Tokens whose embeddings are "close" to the current hidden state get high logits.

```
Forward:   token_id → embedding lookup → vector
Output:    hidden_state × embedding_table^T → logits
```

This saves `vocab_size × d_model` parameters (100M+ for large vocabularies) and often improves quality because the output space is constrained to be consistent with the input space.

**File**: `src/model/embedding.rs`

### 2. Rotary Position Embeddings (RoPE) → Module 02, Step 02

In Module 02, you learned that position matters — "the cat sat" and "sat the cat" use the same words but mean different things. GPT-2 solved this with a **learned position table**: position 0 gets one vector, position 1 gets another, etc.

RoPE encodes position differently — by **rotating** the Query and Key vectors in attention:

```
For each pair of dimensions (i, i+1) in Q and K:
  frequency = 1 / (10000^(2i/d))
  angle = position × frequency

  [q_i, q_{i+1}] is rotated by the angle:
    q_i'     = q_i × cos(angle) - q_{i+1} × sin(angle)
    q_{i+1}' = q_i × sin(angle) + q_{i+1} × cos(angle)
```

Why is this better? Two reasons:
1. **Relative position awareness**: The dot product `Q_i · K_j` depends on `(i - j)`, the distance between tokens — not their absolute positions. "The cat" at positions 0,1 gets the same attention pattern as "The cat" at positions 50,51.
2. **No extra parameters**: RoPE uses a fixed formula (no learned weights), so it adds zero parameters to the model.

The intuition: nearby tokens get similar rotations (small angle difference), so their dot products are high. Distant tokens get very different rotations, so their dot products are lower. The model learns to work with these rotation patterns during training.

**File**: `src/model/attention.rs` — `RotaryEmbedding` struct

### 3. RMSNorm → Module 02, Step 05

In Module 02, you learned LayerNorm: subtract the mean, divide by standard deviation, then scale and shift. It normalizes activations to prevent them from growing too large or too small during training.

RMSNorm simplifies this by skipping the mean subtraction — it only divides by the root mean square:

```
LayerNorm:  (x - mean(x)) / sqrt(var(x) + ε) × γ + β
RMSNorm:    x / sqrt(mean(x²) + ε) × γ
```

Why drop the mean? Empirically, the re-centering (subtracting mean) doesn't help much, but computing it costs time. RMSNorm is ~15% faster and gives the same training quality. Also, RMSNorm has no bias parameter (β), only the scale (γ) — one less thing to learn.

**File**: `src/model/block.rs` — `RmsNorm` struct

### 4. SwiGLU Feed-Forward → Module 02, Step 05

In Module 02, the FFN was simple: `up_proj → GELU → down_proj` (two matrices).

SwiGLU adds a **gating mechanism** with three matrices:

```
Simple FFN:   output = down_proj(GELU(up_proj(x)))        [2 matrices]
SwiGLU:       output = down_proj(SiLU(gate(x)) × up(x))   [3 matrices]
```

The gate projection decides "how much of each feature to let through" after the SiLU activation. The up projection provides the actual features. Their element-wise product means the gate can suppress irrelevant features — a more selective, expressive transformation.

SwiGLU uses 50% more parameters per layer (3 matrices vs 2), but consistently outperforms GELU FFN at the same total parameter budget. This is why every model since Llama uses it.

**File**: `src/model/block.rs` — `SwiGluFeedForward` struct

### 5. Causal Self-Attention → Module 02, Step 03-04

The attention mechanism is the same Q/K/V pattern from Module 02, with the causal mask ensuring each token can only attend to previous tokens (no "peeking ahead"):

```
Q, K, V = linear projections of input
scores = (Q × K^T) / sqrt(d_k)        ← scaled dot-product
scores = scores + causal_mask           ← -1e9 for future positions
weights = softmax(scores)
output = weights × V
```

The only addition is RoPE: after projecting Q and K but before computing scores, we rotate Q and K by their position-dependent angles. V is intentionally NOT rotated — it carries content, not position.

**File**: `src/model/attention.rs` — `CausalSelfAttention`

### 6. The Transformer Block → Module 02, Step 05

Pre-norm residual connections, same as Module 02 but with the modern components:

```
h = x + Dropout(Attention(RMSNorm(x)))     ← residual around attention
h = h + Dropout(SwiGLU_FFN(RMSNorm(h)))    ← residual around FFN
```

Pre-norm (normalize before the sublayer) is more stable than post-norm (normalize after) because the residual stream stays unnormalized — gradients flow cleanly through the skip connections.

**File**: `src/model/block.rs` — `TransformerBlock`

### 7. BPE Tokenization → Module 03, Step 01

In Module 02's mini GPT, each character was a token (vocab of ~65). That's simple but wasteful — common words like "the" take 3 tokens.

Here we use GPT-2's BPE tokenizer (50,257 tokens). BPE (Byte Pair Encoding) builds a vocabulary by repeatedly merging the most frequent byte pairs in the training data:

```
Starting:  "l o w e r"
Merge 1:   "lo w e r"     (l+o is most common pair)
Merge 2:   "low e r"      (lo+w is now most common)
Merge 3:   "lower"        (low+er)
```

After training, common words are single tokens while rare words are split into subword pieces. This gives a compact, fixed-size vocabulary that can represent any text.

**File**: `src/data/tokenizer.rs`

### 8. AdamW Optimizer → Module 03, Step 02

Same AdamW from Module 03: adaptive per-parameter learning rates using first (mean) and second (variance) moment estimates, plus decoupled weight decay.

```
m = β₁·m + (1-β₁)·grad           ← smoothed gradient direction
v = β₂·v + (1-β₂)·grad²          ← smoothed gradient magnitude
θ = θ - lr·m̂/√(v̂+ε)              ← adaptive step (bigger for flat dims, smaller for steep)
θ = θ - lr·λ·θ                    ← weight decay (separate from adaptive step — this is the "W" in AdamW)
```

**File**: `src/training/optimizer.rs`

### 9. Cosine LR Schedule → Module 03, Step 03

Same cosine annealing from Module 03:

```
Phase 1 (warmup):  LR rises linearly from min_lr to max_lr over warmup_steps
Phase 2 (decay):   LR follows cosine curve from max_lr down to min_lr

LR
^
|     /‾‾‾‾\
|    /       \
|   /         ‾‾‾\_____
|  /                    ‾‾‾--___
| /                              min_lr
+--+----------+--------------------> step
   warmup     peak          total_steps
```

Why warmup? Random weights produce wild gradients. A small LR at the start prevents the optimizer from taking huge, destructive steps. Once the weights stabilize, we ramp up to the full learning rate.

Why cosine decay? Late in training, we're near a good minimum. Smaller steps prevent overshooting. The cosine shape decays slowly at first (near the peak), fast in the middle, and slowly again near the end — empirically the best schedule.

**File**: `src/training/scheduler.rs`

### 10. Mixed Precision (BF16) → Module 03, Step 04

Same concept from Module 03: use 16-bit floats for speed and memory, keep critical operations in 32-bit for stability.

```
BF16: 1 sign + 8 exponent + 7 mantissa = 16 bits
FP32: 1 sign + 8 exponent + 23 mantissa = 32 bits
```

BF16 has the same range as FP32 (same exponent bits) but less precision (7 vs 23 mantissa bits). This is fine for forward/backward passes — the gradients don't need high precision. But loss values must be cast to FP32 for scalar extraction, and optimizer states (moment buffers) are kept in FP32 for numerical stability.

**Gotcha we hit**: The loss tensor comes out in BF16 when training with mixed precision. Calling `.to_scalar::<f64>()` on BF16 fails — you must cast to F32 first: `loss.to_dtype(F32)?.to_scalar::<f32>()?`.

**File**: `src/training/trainer.rs`

### 11. Gradient Accumulation → Module 03, Step 05

Same technique from Module 03: simulate a large batch by accumulating gradients across multiple small batches.

```
Config:  batch_size=8, grad_accum_steps=4 → effective batch = 32

Step 1: Forward/backward on 8 examples → gradients accumulate
Step 2: Forward/backward on 8 examples → gradients accumulate
Step 3: Forward/backward on 8 examples → gradients accumulate
Step 4: Forward/backward on 8 examples → gradients accumulate
→ NOW: divide gradients by 4, clip norm, update parameters, zero gradients
```

This is essential for large models. A 1.7B model with batch_size=8 uses ~30GB of VRAM. Doubling the batch would exceed GPU memory. Gradient accumulation gets the same training signal with no extra memory.

**File**: `src/training/trainer.rs` — the inner micro-batch loop

### 12. Text Generation → Module 02, Step 06

Same autoregressive loop from Module 02's mini GPT, but with production sampling strategies:

```
tokens = encode("Hello")

for each new token:
    logits = model.forward(tokens)     ← get predictions
    next_logits = logits[:, -1, :]     ← take the last position

    # Sampling strategy (choose one or combine):
    next_logits /= temperature         ← sharper (low T) or flatter (high T)
    top_k_filter(next_logits, k=50)    ← zero out all but top 50 tokens
    top_p_filter(next_logits, p=0.9)   ← keep tokens until cumulative prob ≥ 0.9

    probs = softmax(next_logits)
    next_token = sample(probs)
    tokens.append(next_token)
```

**File**: `src/model/generate.rs`

## Project Structure

```
gpt-forge/
├── Cargo.toml                              # Dependencies (candle, tokenizers, etc.)
├── configs/
│   └── large_1b_function_calling.toml      # Example: 1.7B model for function-calling
├── src/
│   ├── main.rs                  # Entry point: CLI → data → model → train → generate
│   ├── cli.rs                   # Interactive CLI with GPU detection
│   ├── config.rs                # GptConfig, TrainingConfig, presets (50M to 2B)
│   ├── lib.rs                   # Library root
│   ├── data/
│   │   ├── mod.rs               # Data module exports
│   │   ├── download.rs          # Dataset download (TinyStories, Glaive, etc.)
│   │   ├── prepare.rs           # Raw data → training text format
│   │   ├── tokenizer.rs         # GPT-2 BPE tokenizer (HuggingFace)
│   │   └── loader.rs            # Batched data loader with sequence packing
│   ├── model/
│   │   ├── mod.rs               # Model module exports
│   │   ├── embedding.rs         # Token embedding (+ positional for legacy)
│   │   ├── attention.rs         # Causal self-attention with RoPE
│   │   ├── block.rs             # Transformer block (RMSNorm, SwiGLU, residuals)
│   │   ├── gpt.rs               # Full GPT assembly (embed → blocks → norm → lm_head)
│   │   └── generate.rs          # Text generation (temperature, top-k, top-p)
│   └── training/
│       ├── mod.rs               # Training module exports
│       ├── optimizer.rs         # AdamW wrapper
│       ├── scheduler.rs         # Cosine LR schedule with warmup
│       ├── checkpoint.rs        # Save/load training state
│       └── trainer.rs           # Main training loop with grad accum + clipping
```

## How to Run

### Quick test (tiny model, CPU)
```bash
cd ~/learning/ml-from-scratch/module19_build_your_gpt/gpt-forge/
cargo test                    # Run all unit tests
cargo run -- --help           # See CLI options
```

### Train a model
```bash
cargo build --release         # Compile optimized binary
./target/release/gpt-forge    # Interactive mode — pick a preset
# OR
./target/release/gpt-forge --config configs/large_1b_function_calling.toml
```

### Generate text from a checkpoint
```bash
./target/release/gpt-forge --config configs/large_1b_function_calling.toml --generate
```

## Exercises

### Exercise 1: Trace a Forward Pass
Pick the Tiny (50M) preset config. On paper, trace a single token through the full model:
1. Token ID 42 → token embedding lookup → vector of shape (1, 1, 512)
2. Enter block 0: RMSNorm → Q/K/V projections → RoPE rotation → attention scores → softmax → weighted sum → output projection → residual add
3. Same block: RMSNorm → SwiGLU (gate × up → down) → residual add
4. Repeat for 8 blocks
5. Final RMSNorm → weight-tied lm_head → logits of shape (1, 1, 50257)

How many matrix multiplications happen in total? How many are in attention vs FFN?

### Exercise 2: Parameter Budget
The config says `d_model=2048, n_heads=16, n_layers=24, d_ff=8192, vocab_size=50257`.
Calculate by hand:
- Token embedding parameters
- Parameters per attention layer (Q, K, V, Out — no bias)
- Parameters per SwiGLU FFN (gate, up, down — no bias)
- Parameters per RMSNorm (just weight, no bias)
- Total parameters

Compare your answer with `Gpt::param_count()`. Where do most parameters live — embeddings, attention, or FFN?

### Exercise 3: Why RoPE Over Learned Positions?
Module 02 used learned absolute position embeddings. This module uses RoPE. Answer:
- What happens to a learned positional embedding model if you feed it a sequence longer than `max_seq_len`?
- How does RoPE handle this differently?
- Why does RoPE only rotate Q and K, not V?

### Exercise 4: The BF16 Gotcha
In the trainer, we cast loss to F32 before extracting the scalar. Why can't we just call `.to_scalar::<f64>()` on a BF16 tensor? What would happen if we used FP16 instead of BF16 — what additional problem might arise? (Hint: Module 03, Step 04 — overflow.)

### Exercise 5: Gradient Accumulation Math
With `batch_size=2, grad_accum_steps=16`:
- What's the effective batch size?
- How much VRAM does this save compared to `batch_size=32, grad_accum_steps=1`?
- Is the training mathematically identical? (What about batch normalization — does it matter here?)

### Exercise 6: Compare With Nandi-Mini-150M
Nandi-Mini-150M uses three tricks our model doesn't:
1. **Factorized embeddings** (vocab → rank 196 → hidden 832)
2. **Layer sharing** (16 physical layers run 2x = 32 effective)
3. **GQA** (16 query heads, 4 KV heads)

For each trick: how many parameters does it save? Which component of `param_count()` would change? Could you add these to gpt-forge?

### Exercise 7: Training Config Design
Design a config that fits in 8GB VRAM (consumer GPU). Use the VRAM estimation formula from `config.rs`. What's the largest model you can train? What tradeoffs do you make (fewer layers? smaller d_model? smaller batch?)?

### Exercise 8: Temperature and Sampling
Using `generate.rs`, explain:
- Why does `temperature=0.0001` produce near-deterministic output?
- What's the difference between `top_k=10` and `top_p=0.1`? Which is more adaptive?
- Can you combine top-k and top-p? What happens?

## Key Takeaway

A modern GPT is: **token embedding → N × (RMSNorm → RoPE Attention → Residual → RMSNorm → SwiGLU → Residual) → RMSNorm → weight-tied output**, trained with **AdamW + cosine LR + gradient accumulation + BF16 mixed precision + gradient clipping**.

Every piece has a reason. RoPE replaces learned positions because it generalizes better. RMSNorm replaces LayerNorm because it's faster with no quality loss. SwiGLU replaces GELU because gating is more expressive. Weight tying saves parameters and improves coherence. BF16 halves memory. Gradient accumulation simulates larger batches. Cosine decay prevents late-training overshooting.

You have now built the same architecture used by Llama, Gemma, Mistral, and Qwen — the models behind most production AI systems. The only difference is scale: your model has 50M-2B parameters trained on megabytes of data, while production models have 7B-405B parameters trained on terabytes. The architecture is identical. The training loop is identical. The math is identical. Scale changes the capability, not the fundamental structure.
