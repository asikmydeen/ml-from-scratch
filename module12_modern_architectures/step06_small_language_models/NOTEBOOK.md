# Step 06: Small Language Models

## Prerequisites
- Understanding of transformer architecture and model sizes (Steps 01-02)
- Knowledge of quantization concepts (Module 06)
- Familiarity with model benchmarks (MMLU, HumanEval, GSM8K)
- HuggingFace model loading (Module 04)

## The Big Idea

The most important trend in AI (2024-2026) is not making models bigger -- it is making small models better. A 3B parameter model today can match what a 175B model could do two years ago. Phi-3.5-mini (3.8B) scores competitively with GPT-3.5 on many benchmarks. Gemma-2-2B outperforms much larger models on specific tasks. Qwen2.5-1.5B runs on a smartphone. This "small model revolution" matters because it determines who can actually deploy AI: a 3B model running on a laptop is accessible to everyone, while a 70B model requiring a GPU cluster is accessible only to well-funded organizations.

The secret is not architecture -- small models use the same transformer architecture as large ones. The breakthroughs are in three areas. First, training data quality: curating, filtering, and synthesizing high-quality training data has proven more impactful than simply adding more parameters. Phi-3 was trained on "textbook quality" data, carefully selected and generated to maximize learning per token. Second, knowledge distillation: training small models to mimic the outputs of larger models transfers knowledge efficiently. Third, training methodology: longer training (more tokens per parameter), better learning rate schedules, and curriculum learning all help small models extract more from their training data.

The practical implication is a new design principle: start small, measure, and only go bigger if you need to. For many production use cases -- classification, extraction, summarization, simple Q&A -- a quantized 3B model running locally at 100+ tokens/second is better than a 70B model running via API at 20 tokens/second with per-token costs. The question is no longer "which model is best?" but "which model is best for my specific task at my specific constraints?"

## Key Concepts

### 1. The Small Model Revolution

```
Year   Model              Params   Matched Performance Of
───────────────────────────────────────────────────────────
2023   Phi-1              1.3B     Codex (12B) on code
2023   Phi-2              2.7B     Llama-2-7B on reasoning
2024   Phi-3-mini         3.8B     GPT-3.5 on many tasks
2024   Gemma-2-2B         2.6B     Llama-2-7B on several benchmarks
2024   Qwen2.5-1.5B       1.5B     Competitive with 7B from 2023
2024   SmolLM2-1.7B       1.7B     Strong for its size
2024   TinyLlama          1.1B     Llama-2-7B on some tasks
2025   Llama-3.2-1B       1.2B     Previous 3B models

The trend: Each generation's small models match the
previous generation's medium models.
```

### 2. Why Small Models Got Good

```
FACTOR 1: BETTER DATA (biggest impact)
  Old approach: Scrape the internet, train on everything
  New approach: Filter ruthlessly, synthesize high-quality data

  Phi-3 recipe:
    - Heavily filtered web data
    - Synthetic "textbook-quality" data from GPT-4
    - Carefully curated code and math data
    - Result: 3.8B model ~ GPT-3.5 on many tasks

FACTOR 2: LONGER TRAINING (Chinchilla-optimal and beyond)
  Chinchilla rule: Tokens ~= 20 * Parameters
  1B model -> train on 20B tokens (Chinchilla-optimal)
  Modern: 1B model -> train on 1-3 TRILLION tokens
  10-100x over-training, but it works

  Llama-3.2-1B: 1.2B params trained on 15T tokens
  That's 12,500x the Chinchilla-optimal ratio!

FACTOR 3: KNOWLEDGE DISTILLATION
  Teacher: Large model (70B+) generates high-quality outputs
  Student: Small model (1-3B) learns to mimic the teacher
  Result: Small model inherits large model's capabilities

  Types:
    - Output distillation: Match the teacher's token probabilities
    - Feature distillation: Match intermediate representations
    - Synthetic data: Teacher generates training examples
```

### 3. Small Model Architecture Choices

```
                    1-3B Models         7-13B Models
──────────────────────────────────────────────────────
Hidden size:        1024-2560           4096-5120
Layers:             16-32               32-40
Attention heads:    8-20                32-40
KV heads (GQA):     2-4                 4-8
FFN multiplier:     2.5-4x             ~4x
Vocabulary:         32K-152K            32K-152K
Context length:     4K-128K             4K-128K

Key design choices for small models:
  1. GQA aggressive (2 KV heads) -> saves memory
  2. Larger vocabulary -> more info per token
  3. Longer context -> practical utility
  4. SiLU activation + RMSNorm -> standard
  5. RoPE positional encoding -> context extension
```

### 4. The Quality-Speed-Cost Tradeoff

```
Model             Params   Tokens/s*  Quality**  Monthly Cost***
────────────────────────────────────────────────────────────────
Qwen2.5-0.5B      0.5B      200+       45%        ~$0 (local)
TinyLlama-1.1B     1.1B      150+       52%        ~$0 (local)
Qwen2.5-1.5B       1.5B      130+       58%        ~$0 (local)
Gemma-2-2B         2.6B       90+       65%        ~$0 (local)
Phi-3.5-mini       3.8B       70+       72%        ~$0 (local)
Llama-3.1-8B       8.0B       35+       78%      ~$50 (API)
Qwen2.5-14B       14.5B       20+       82%     ~$100 (API)
Llama-3.1-70B     70.0B        8+       88%     ~$500 (API)
GPT-4o              ???        30+       92%    ~$1000 (API)

* Tokens/sec on consumer GPU (RTX 4090), quantized
** Rough composite benchmark score (MMLU + HumanEval + GSM8K)
*** Estimated for moderate production use (~1M tokens/day)

Sweet spot for most production use cases: 1.5B-3.8B
(fast enough for real-time, good enough for most tasks)
```

### 5. Knowledge Distillation in Detail

```
STANDARD TRAINING:
  Model learns from ground truth labels only
  Loss = CrossEntropy(model_output, true_label)

DISTILLATION:
  Student learns from teacher's "soft" predictions
  Teacher gives probability distribution (not just top answer)

  Teacher (70B): P(next="cat")=0.6, P("dog")=0.15, P("pet")=0.1...
  Student (3B):  Learn this FULL distribution, not just "cat"

  The soft distribution contains more information:
    - "dog" being second-most-likely teaches similarity
    - Probability magnitudes teach confidence
    - Long-tail probabilities teach nuance

  Loss = alpha * KL(student_probs, teacher_probs)   # soft targets
       + (1-alpha) * CrossEntropy(student, labels)    # hard targets

  Temperature scaling:
    Soften probabilities: softmax(logits / T)
    T=1: Normal  T=2: Softer  T=5: Very soft
    Higher T -> more information from the tail
```

### 6. When to Use Small vs Large Models

```
USE SMALL (1-3B):
  + Classification, sentiment, NER, extraction
  + Simple Q&A from provided context
  + Code completion (single function)
  + Summarization (short documents)
  + Real-time / low-latency requirements
  + Edge / mobile deployment
  + High-volume, low-cost production
  + Privacy-sensitive (local inference)

USE MEDIUM (7-13B):
  + Complex reasoning (multi-step)
  + Long document analysis
  + Code generation (multi-file)
  + Creative writing (quality matters)
  + General-purpose assistant

USE LARGE (70B+ or API):
  + Novel problem solving
  + Complex instruction following
  + Multi-turn nuanced conversation
  + Tasks requiring broad knowledge
  + Few-shot learning on new tasks
  + Maximum quality regardless of cost
```

### 7. Practical Deployment of Small Models

```
QUANTIZATION (essential for small models):
  FP16:  3.8B model = ~7.6 GB  (too large for many devices)
  INT8:  3.8B model = ~3.8 GB  (fits in most GPUs)
  INT4:  3.8B model = ~1.9 GB  (fits on phones!)

  Quality impact of quantization:
    FP16 -> INT8:  <1% accuracy drop (almost free)
    FP16 -> INT4:  1-3% accuracy drop (good tradeoff)
    FP16 -> INT2:  5-15% accuracy drop (research only)

SERVING OPTIONS:
  llama.cpp:    C++ inference, CPU or GPU, GGUF format
  Ollama:       Easy local serving, one-line setup
  vLLM:         Production GPU serving, batching
  TensorRT-LLM: NVIDIA-optimized, fastest on NVIDIA GPUs
  ONNX Runtime: Cross-platform, good CPU performance

OPTIMIZATION STACK:
  1. Choose smallest model that meets quality bar
  2. Quantize to INT4 (GGUF Q4_K_M is a good default)
  3. Use KV-cache optimization (GQA already helps)
  4. Batch requests if serving multiple users
  5. Use speculative decoding for further speedup
```

## Code Walkthrough

**Files:** `small_models_comparison.py`

This script loads and compares small language models on several tasks. It demonstrates: (1) loading multiple models of different sizes, (2) testing them on reasoning, knowledge, and code tasks, (3) measuring generation speed (tokens per second), (4) comparing quality-speed tradeoffs across model sizes, and (5) estimating memory footprint. The comparison reveals when small models are sufficient and when larger models provide a meaningful quality advantage.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module12_modern_architectures/step06_small_language_models
python small_models_comparison.py
```

## Exercises

### Exercise 1: Task-Specific Evaluation
Create 5 evaluation categories: (a) factual Q&A, (b) math/reasoning, (c) code generation, (d) summarization, (e) classification. Test 2-3 small models on each. On which tasks do small models match large ones? Where do they fall short?

### Exercise 2: Quantization Impact
Take a 3B model and compare: FP16, INT8, and INT4 versions. Run the same benchmark on each. Measure: quality drop, speed gain, memory reduction. At what quantization level does quality become unacceptable for your task?

### Exercise 3: Knowledge Distillation
Implement a simple distillation setup: use a 7B model as teacher to generate soft targets, then fine-tune a 1.5B student model on those targets. Compare with fine-tuning the 1.5B model on hard labels only. Does distillation help?

### Exercise 4: Model Merging
Take two fine-tuned versions of the same base model (one fine-tuned on code, one on reasoning). Merge their weights using linear interpolation: merged = alpha * model_A + (1 - alpha) * model_B. Try alpha = 0.3, 0.5, 0.7. Does the merged model get capabilities from both?

### Exercise 5: Throughput Benchmark
Measure tokens/second for each model at different batch sizes (1, 4, 8, 16, 32). Plot throughput curves. At what batch size does GPU utilization saturate? What is the maximum throughput for real-time serving (< 100ms per token)?

## Key Takeaway

Small language models (1-4B parameters) have become remarkably capable thanks to better training data, longer training, and knowledge distillation. For most production use cases -- classification, extraction, simple Q&A, code completion -- a well-chosen small model running locally is faster, cheaper, and more private than a large model accessed via API. The key decision framework is: start with the smallest model that meets your quality bar, quantize it aggressively (INT4 is usually fine), and only scale up if testing shows the quality gap matters for your specific task. The "best model" is not the largest one -- it is the smallest one that solves your problem.
