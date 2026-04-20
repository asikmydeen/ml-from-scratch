# Step 02: Speculative Decoding — Multiple Tokens Per Forward Pass

## Prerequisites
- Understanding of KV cache and autoregressive generation (Step 01)
- Understanding of token probabilities and sampling
- Basic understanding of different model sizes
- Familiarity with PyTorch generation code

## The Big Idea

Autoregressive generation is inherently sequential — you must generate token N before you can generate token N+1, because each token depends on all previous tokens. This means the large model sits idle most of the time, waiting for memory transfers rather than doing compute. Speculative decoding breaks this bottleneck by using a small, fast "draft" model to generate several candidate tokens, then verifying them all at once with the large "target" model in a single forward pass.

The key insight is that the large model can verify K candidate tokens in roughly the same time it takes to generate a single token. If the draft model's predictions match the target model's (which happens frequently for predictable text), you get K tokens for the cost of one forward pass. If the draft model is wrong, you simply discard the incorrect tokens and fall back to the target model's prediction — so you never get worse output than normal generation.

The elegance of speculative decoding is that it produces EXACTLY the same output distribution as the target model alone. It is a mathematically lossless optimization. The speedup depends on the "acceptance rate" — how often the draft model agrees with the target model. For highly predictable text (code, templates), acceptance rates can exceed 80%, giving 2-3x speedups. For creative or uncertain text, acceptance rates drop and the benefit is smaller.

## Key Concepts

### 1. Why Standard Generation Underutilizes the GPU

```
Standard generation for a 70B model:

  Each step:
    1. Load model weights from GPU HBM (~140 GB for fp16)
    2. Compute: matrix multiply for ONE token
    3. Output: ONE token's logits

  Problem: Loading 140 GB of weights to process 1 token
  is extremely memory-bandwidth-bound.

  GPU utilization: often < 5% during decode!

  The GPU can do much more computation in the same time
  it takes to load the weights. This is "arithmetic intensity"
  being too low.
```

### 2. The Speculative Decoding Algorithm

```
Setup:
  - Target model M_target (large, accurate, slow)
  - Draft model M_draft (small, fast, approximate)
  - Number of speculation steps K (typically 3-8)

Algorithm:
  1. DRAFT: Use M_draft to generate K candidate tokens
     [t1, t2, t3, t4, t5]  (K=5 speculation)
     This is fast because M_draft is small

  2. VERIFY: Run M_target on ALL K+1 positions in ONE forward pass
     Input: [context, t1, t2, t3, t4, t5]
     Output: target probabilities for each position

  3. ACCEPT/REJECT: For each candidate token:
     - Compare M_target's probability with M_draft's probability
     - Accept if M_target agrees (with probability adjustment)
     - Reject and resample from M_target if disagreement
     - Stop at first rejection

  Example:
     Draft:  [the, cat, sat, on, the]
     Target: [the, cat, sat, in, ...]
     Accept: [the, cat, sat]  (3 tokens accepted!)
     Resample position 4 from target: "in"
     Total: 4 tokens from one target forward pass!
```

### 3. Acceptance-Rejection Sampling

```
For each position i:
  q(x) = draft model probability of token x
  p(x) = target model probability of token x

  Accept draft token x with probability:
    min(1, p(x) / q(x))

  If rejected, sample from adjusted distribution:
    p'(x) = max(0, p(x) - q(x)) / sum(max(0, p(x') - q(x')))

This ensures the FINAL output distribution EXACTLY matches
what the target model would produce alone.
It is mathematically LOSSLESS.

Intuition:
  - Draft says "cat" with 40% confidence
  - Target says "cat" with 60% confidence
  - Accept probability: min(1, 0.6/0.4) = 1.0 (always accept)

  - Draft says "dog" with 30% confidence
  - Target says "dog" with 10% confidence
  - Accept probability: min(1, 0.1/0.3) = 0.33 (reject 67% of time)
```

### 4. Speedup Calculation

```
Let:
  alpha = acceptance rate (fraction of draft tokens accepted)
  K = number of speculation steps
  c = cost ratio (draft time / target time)

Expected tokens per target forward pass:
  E[tokens] = (1 - alpha^(K+1)) / (1 - alpha)  for alpha < 1

Speedup vs standard generation:
  speedup = E[tokens] / (1 + K * c)

Example (alpha=0.8, K=5, c=0.1):
  E[tokens] = (1 - 0.8^6) / (1 - 0.8) = 3.36
  speedup = 3.36 / (1 + 5*0.1) = 3.36 / 1.5 = 2.24x

When it works best:
  - High acceptance rate (predictable text)
  - Low cost ratio (very small draft model)
  - Moderate K (too large = more rejections)
```

### 5. Draft Model Selection

```
Good draft models:
  - Same architecture, fewer layers (distilled version)
  - Same tokenizer (REQUIRED for token-level comparison)
  - Trained on similar data
  - Much smaller (10-20x fewer parameters)

Common pairings:
  Target              Draft              Acceptance Rate
  LLaMA-2 70B        LLaMA-2 7B         ~70-80%
  GPT-4              GPT-3.5             ~60-75%
  Code-LLaMA 34B     Code-LLaMA 7B      ~75-85% (code)

Acceptance rate varies by task:
  Task Type           Typical Acceptance
  Code completion     75-85% (highly structured)
  Translation         70-80% (predictable patterns)
  General chat        55-70% (more creative)
  Creative writing    40-60% (least predictable)
```

### 6. HuggingFace Assisted Generation

```python
# HuggingFace supports speculative decoding natively
from transformers import AutoModelForCausalLM

# Load target and draft models
target = AutoModelForCausalLM.from_pretrained("large-model")
draft = AutoModelForCausalLM.from_pretrained("small-model")

# Generate with assisted decoding
output = target.generate(
    input_ids,
    assistant_model=draft,
    max_new_tokens=100,
    do_sample=False,  # Greedy for highest acceptance
)
```

### 7. Variations and Extensions

```
Self-Speculative Decoding:
  Use the same model with early exit as the draft
  (skip later layers for draft tokens)
  No separate draft model needed!

Medusa:
  Add multiple prediction heads to the target model
  Each head predicts a different future position
  Verify all predictions in one forward pass
  No draft model needed, but requires fine-tuning

Lookahead Decoding:
  Generate multiple candidates from the target model
  using n-gram matching from previous context
  No draft model needed

Eagle:
  Lightweight predictor on top of target model
  Achieves higher acceptance rates than separate draft
```

## Code Walkthrough

**Files:**
- `speculative_decoding.py` — Implements speculative decoding from scratch: a small draft model generates candidate tokens, the large model verifies them in one forward pass, and accepted tokens are kept. Measures tokens/second with and without speculation. Shows acceptance rates for different types of text.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module14_inference_optimization/step02_speculative_decoding/
python speculative_decoding.py
```

Expected runtime: 5-10 minutes.

## Exercises

1. **Speculation Length**: Try K=1, 3, 5, 8, 12 speculation steps. What value gives the best throughput? Is there a diminishing returns point?

2. **Task Dependence**: Run speculative decoding on three types of text: Python code, Wikipedia text, and creative fiction. Compare acceptance rates. Which type benefits most?

3. **Draft Model Size**: Try different draft model sizes (if available). How does draft quality affect acceptance rate and overall speedup?

4. **Temperature Effect**: How does sampling temperature affect acceptance rate? Try temperature 0.0, 0.3, 0.7, 1.0. Why does temperature matter?

5. **Theoretical Speedup**: Given an acceptance rate you measured, calculate the theoretical speedup using the formula. How close is the actual speedup to the theoretical maximum?

## Key Takeaway

Speculative decoding achieves multiple tokens per forward pass by using a fast draft model to propose candidates and a large target model to verify them in parallel. It is mathematically lossless — the output distribution is identical to the target model alone. Speedup depends on the acceptance rate (how often draft and target agree), which is highest for predictable text like code. This technique is now built into major serving frameworks and is one of the most important optimizations for reducing latency in LLM serving.
