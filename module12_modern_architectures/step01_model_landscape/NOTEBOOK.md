# Step 01: The 2024-2026 Model Landscape

## Prerequisites
- Understanding of transformer architecture (Module 02)
- Familiarity with HuggingFace ecosystem (Module 04)
- Basic knowledge of model training and fine-tuning (Modules 03, 05)

## The Big Idea

The AI model landscape has evolved from a handful of large, proprietary models into a rich ecosystem of model families spanning different sizes, architectures, and capabilities. Understanding this landscape is essential for making informed decisions about which model to use for a given task. Using GPT-4 for a simple classification task is like hiring a PhD to sort mail -- it works, but you are massively overpaying.

The major model families each have distinct lineages and design philosophies. OpenAI's GPT series pioneered scaling up decoder-only transformers. Anthropic's Claude focused on safety and long-context understanding. Google's Gemini combined multimodal capabilities from the start. Meta's Llama democratized open-source LLMs. Mistral showed that European AI could compete with lean teams. Microsoft's Phi proved that small models could punch far above their weight with better data. Alibaba's Qwen and DeepSeek expanded the frontier from China. Each family has made specific architectural choices about model size, context length, vocabulary, and training data that affect their strengths and weaknesses.

The most important trend is the shift from "bigger is better" to "smarter is better." The Chinchilla scaling laws (2022) showed that many models were undertrained for their size. Since then, the focus has shifted to training smaller models on more and better data. Phi-3 (3.8B parameters) can match GPT-3.5 (175B) on many benchmarks. Gemma-2B outperforms much larger models on specific tasks. This means the right model for your task might be a 3B model running on a laptop, not a 70B model requiring a cluster.

## Key Concepts

### 1. Major Model Families

```
OpenAI:     GPT-3 -> GPT-3.5 -> GPT-4 -> GPT-4o -> o1/o3
Anthropic:  Claude 1 -> Claude 2 -> Claude 3 -> Claude 3.5 -> Claude 4
Google:     PaLM -> PaLM 2 -> Gemini 1.0 -> Gemini 1.5 -> Gemma/Gemma 2
Meta:       LLaMA -> Llama 2 -> Llama 3 -> Llama 3.1 -> Llama 3.2/3.3/4
Mistral:    Mistral 7B -> Mixtral 8x7B -> Mistral Large -> Mistral Small
Microsoft:  Phi-1 -> Phi-2 -> Phi-3 -> Phi-3.5 -> Phi-4
Alibaba:    Qwen -> Qwen 1.5 -> Qwen 2 -> Qwen 2.5 -> QwQ
DeepSeek:   DeepSeek-V1 -> DeepSeek-V2 -> DeepSeek-V3 -> DeepSeek-R1
Cohere:     Command -> Command-R -> Command-R+
```

### 2. Open vs Closed Models

| Aspect | Open (Llama, Mistral, Qwen) | Closed (GPT-4, Claude, Gemini) |
|--------|----------------------------|-------------------------------|
| Weights | Downloadable | API only |
| Fine-tuning | Full control | Limited (some offer it) |
| Hosting | Self-host anywhere | Vendor cloud only |
| Cost | Inference compute only | Per-token pricing |
| Privacy | Data stays local | Data sent to vendor |
| Customization | Unlimited | Prompt/system message only |
| Quality ceiling | Slightly lower (2024) | Slightly higher (2024) |
| Speed | Depends on hardware | Optimized by vendor |

### 3. Model Sizes and What They Mean

```
Parameters  | VRAM (fp16) | Capability Level        | Examples
──────────────────────────────────────────────────────────────
  1-3B      |   2-6 GB    | Simple tasks, mobile    | Phi-3-mini, Gemma-2B
  7-8B      |  14-16 GB   | Good general use        | Llama-3-8B, Mistral-7B
  13-14B    |  26-28 GB   | Strong reasoning        | Llama-2-13B, Qwen-14B
  30-34B    |  60-68 GB   | Excellent quality       | DeepSeek-33B
  65-72B    | 130-144 GB  | Near-frontier           | Llama-3-70B, Qwen-72B
  400B+     | 800+ GB     | Frontier / MoE          | Llama-3.1-405B
```

### 4. Scaling Laws (Chinchilla)

The Chinchilla paper (2022) showed:
```
OPTIMAL TRAINING: tokens ~ 20 * parameters

Model Size    Optimal Tokens    Reality (many models)
─────────────────────────────────────────────────
  1B          20B tokens        Often trained on 1-5T
  7B          140B tokens       Now trained on 1-15T
  70B         1.4T tokens       Often trained on 2-15T

KEY INSIGHT: Most models before 2023 were UNDER-TRAINED.
Training a smaller model on MORE data often beats
training a larger model on less data.
```

### 5. Architecture Choices Across Families

| Model | Attention Type | Positional Encoding | Normalization | Vocab Size |
|-------|---------------|-------------------|---------------|-----------|
| Llama 3 | GQA | RoPE | RMSNorm | 128K |
| Mistral | GQA + Sliding Window | RoPE | RMSNorm | 32K |
| Phi-3 | GQA | RoPE (long) | LayerNorm | 32K |
| Gemma | MHA | RoPE | RMSNorm | 256K |
| Qwen 2 | GQA | RoPE | RMSNorm | 152K |
| DeepSeek-V2 | MLA (Multi-head Latent) | RoPE | RMSNorm | 102K |

GQA = Grouped Query Attention (fewer KV heads, faster)
MHA = Multi-Head Attention (standard, more KV heads)
MLA = Multi-head Latent Attention (compressed KV cache)
RoPE = Rotary Position Embeddings (most common now)

### 6. How to Read Model Cards and Benchmarks

Key benchmarks to look for:
| Benchmark | What It Tests | Good Score |
|-----------|--------------|------------|
| MMLU | Broad knowledge (57 subjects) | > 70% |
| HumanEval | Code generation | > 60% |
| GSM8K | Grade school math | > 70% |
| HellaSwag | Common sense reasoning | > 80% |
| ARC-Challenge | Science reasoning | > 70% |
| TruthfulQA | Factual accuracy | > 50% |
| MT-Bench | Multi-turn conversation | > 7.5/10 |

Red flags in model cards:
- Only showing cherry-picked benchmarks
- No comparison to baseline models
- Missing data composition details
- No evaluation on reasoning tasks

### 7. The Trend Toward Smaller, Better Models

```
2022: "Scale is all you need" (bigger = better)
2023: Chinchilla shows smaller + more data works
2024: Phi-3 (3.8B) matches GPT-3.5 (175B)
2025: Sub-3B models viable for many production tasks

What changed: Better training data (quality > quantity),
better architectures (GQA, RoPE), better training recipes
(curriculum learning, data filtering), and knowledge
distillation from larger models.
```

## Code Walkthrough

**Files:** `model_landscape.py`

This script compares model families by loading their configurations from HuggingFace. For each model, it extracts: parameter count, hidden size, number of layers, attention heads, vocabulary size, context length, and architecture type. It prints a comparison table showing how different model families make different architectural trade-offs, helping you understand why certain models are better suited for certain tasks.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module12_modern_architectures/step01_model_landscape
python model_landscape.py
```

## Exercises

### Exercise 1: Model Selection
Given these scenarios, which model would you choose and why?
(a) Mobile app with 4GB RAM doing text classification
(b) Enterprise chatbot with strict privacy requirements
(c) Research project needing state-of-the-art reasoning

### Exercise 2: Parameter Counting
For each model config loaded in the code, manually calculate the total parameters using the formula: `layers * (4 * hidden^2 + 2 * hidden * intermediate) + vocab * hidden`. Compare with the reported parameter count.

### Exercise 3: Benchmark Analysis
Find the model cards for Llama-3-8B, Mistral-7B, and Phi-3-mini on HuggingFace. Compare their benchmark scores. Does model size always predict performance?

### Exercise 4: Architecture Evolution
Pick one model family (e.g., Llama 1 -> 2 -> 3). Load configs for each version and document what changed between versions. What architectural improvements were made?

### Exercise 5: Cost-Quality Analysis
For a text summarization task, estimate the cost (tokens/second) of running a 3B, 7B, and 70B model. At what quality threshold does the larger model become worth the extra cost?

## Key Takeaway

The modern model landscape is a spectrum, not a hierarchy. The "best" model depends entirely on your constraints: compute budget, latency requirements, privacy needs, and task complexity. A 3B model on a laptop can beat a 70B model accessed via API if the task is well-defined and the smaller model has been trained or fine-tuned appropriately. The key skill is reading model cards and benchmarks critically, understanding architectural trade-offs, and matching model capabilities to task requirements rather than defaulting to the largest available model.
