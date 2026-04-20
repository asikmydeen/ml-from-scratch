# Step 02: Mixture of Experts (MoE)

## Prerequisites
- Transformer architecture (Module 02, attention + FFN layers)
- Understanding of model sizes and parameter counts (Step 01)
- PyTorch basics (tensors, nn.Module, forward pass)

## The Big Idea

Mixture of Experts (MoE) is an architecture where not all model parameters are used for every input. A standard transformer has one FFN (feed-forward network) per layer, and every token passes through it. An MoE transformer replaces this single FFN with multiple "expert" FFNs and a small gating network that routes each token to the best 1-2 experts. This means a model can have 47B total parameters but only activate 13B for any given token, getting the knowledge capacity of a large model with the inference cost of a small one.

The intuition is specialization. In a standard model, the same FFN must handle code, poetry, math, and medical text. In an MoE model, different experts can specialize: Expert 1 might become good at code syntax, Expert 2 at mathematical reasoning, Expert 3 at factual knowledge. The gating network learns which expert is best for each token, dynamically routing input to the most relevant specialist. This is analogous to a hospital where you see a specialist based on your symptoms, rather than one doctor who handles everything.

The landmark MoE model is Mixtral 8x7B: it has 8 expert FFNs of 7B-class size each, with 2 active per token. Total parameters: ~47B (all experts + shared layers). Active parameters: ~13B (shared layers + 2 experts). It matches or beats Llama-2-70B on most benchmarks while running at Llama-2-13B speed. DeepSeek-V2 pushed this further with 236B total but only 21B active. The efficiency gain is enormous, making MoE the dominant approach for frontier models in 2024-2026.

## Key Concepts

### 1. Standard FFN vs MoE Layer

```
STANDARD TRANSFORMER LAYER:
  Input -> [Attention] -> [Single FFN] -> Output
  Every token uses the same FFN (all parameters active)

MoE TRANSFORMER LAYER:
  Input -> [Attention] -> [Router/Gate] -> [Expert FFN 1]
                                        -> [Expert FFN 2]  -> Weighted Sum -> Output
                                        -> [Expert FFN 3]
                                        -> [Expert FFN 4]
  Router selects top-K experts per token (usually K=2)
  Only selected experts are activated
```

### 2. The Gating Network (Router)

```
Token embedding (hidden_size) -> Linear(hidden_size, num_experts)
                              -> Softmax
                              -> Top-K selection

Example with 8 experts, top-2:
  Token "def" -> Gate scores: [0.3, 0.1, 0.05, 0.02, 0.15, 0.08, 0.25, 0.05]
  Top-2: Expert 0 (0.3) and Expert 6 (0.25)
  Output = 0.3 * Expert_0(token) + 0.25 * Expert_6(token)
           (normalized: 0.545 * Expert_0 + 0.455 * Expert_6)
```

### 3. Load Balancing

Without balancing, all tokens might route to the same "best" expert:

```
PROBLEM (no balancing):
  Expert 0: 80% of tokens  <- overloaded, bottleneck
  Expert 1: 5% of tokens
  Expert 2: 3% of tokens
  ...
  Expert 7: 2% of tokens   <- wasted capacity

SOLUTION: Load balancing loss
  L_balance = N * sum(f_i * P_i)
  f_i = fraction of tokens routed to expert i
  P_i = average gate probability for expert i
  This loss encourages uniform distribution across experts.

RESULT (with balancing):
  Expert 0: 14% of tokens
  Expert 1: 12% of tokens
  Expert 2: 13% of tokens
  ...
  Expert 7: 11% of tokens  <- much more balanced
```

### 4. MoE Model Examples

| Model | Experts | Active | Total Params | Active Params | Performance |
|-------|---------|--------|-------------|--------------|-------------|
| Mixtral 8x7B | 8 | 2 | 47B | 13B | ~ Llama-2-70B |
| Mixtral 8x22B | 8 | 2 | 141B | 39B | ~ GPT-4 class |
| DeepSeek-V2 | 160 | 6 | 236B | 21B | Excellent |
| DeepSeek-V3 | 256 | 8 | 671B | 37B | Frontier |
| Switch Transformer | 128 | 1 | 1.6T | 13B | Research |
| Grok-1 | 8 | 2 | 314B | ~86B | Strong |

### 5. Benefits of MoE

```
MORE KNOWLEDGE PER FLOP:
  47B parameters store more knowledge than 13B parameters
  But inference only costs as much as 13B parameters
  -> Best of both worlds

FASTER TRAINING:
  Each batch only updates 2 of 8 experts
  Less gradient computation per step
  Can train larger effective models in same time

NATURAL SPECIALIZATION:
  Experts develop different capabilities
  Some become code experts, others become language experts
  Emergent specialization without explicit assignment
```

### 6. Challenges of MoE

```
MEMORY:
  Total params = ALL experts loaded in memory
  Mixtral 8x7B needs ~47B params in memory (not 13B)
  VRAM requirement scales with total, not active params

TRAINING INSTABILITY:
  Load imbalance can cause expert collapse
  Some experts may never get used (dead experts)
  Requires careful balancing loss tuning

INFERENCE COMPLEXITY:
  Dynamic routing adds overhead
  Batch processing harder (different tokens go to different experts)
  Hard to use standard parallelism strategies
```

### 7. Expert Specialization Patterns

Research shows experts develop interpretable specializations:
```
Expert 0: Punctuation and formatting tokens
Expert 1: Code syntax and programming concepts
Expert 2: Scientific and mathematical content
Expert 3: Common English phrases and patterns
Expert 4: Named entities and proper nouns
Expert 5: Reasoning connectors ("therefore", "because")
Expert 6: Multilingual content
Expert 7: Rare vocabulary and specialized terms
```

## Code Walkthrough

**Files:** `moe_from_scratch.py`

This script builds a simple MoE layer in PyTorch: 4 expert FFNs plus a gating network. It demonstrates: (1) how the router assigns tokens to experts, (2) how expert outputs are combined via weighted sum, (3) how load balancing works, and (4) how different inputs route to different experts. The MoE layer is trained on a simple task and we visualize which experts specialize in which inputs.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module12_modern_architectures/step02_mixture_of_experts
python moe_from_scratch.py
```

## Exercises

### Exercise 1: Number of Experts
Change from 4 experts to 8 experts. Does performance improve? Does training become less stable? What happens to the load balance?

### Exercise 2: Top-K Selection
Change from top-2 to top-1 routing. How does this affect quality? What about top-3? Find the sweet spot.

### Exercise 3: Expert Capacity
Add a capacity limit: each expert can process at most N tokens per batch. What happens when an expert hits capacity? Implement token dropping or overflow routing.

### Exercise 4: Expert Analysis
After training, freeze the model and analyze what each expert has specialized in. Feed different types of input and record which experts activate most.

### Exercise 5: MoE vs Dense
Train a dense model with the same number of active parameters. Compare training curves. When does MoE start to outperform the equivalent dense model?

## Key Takeaway

Mixture of Experts decouples model capacity (total parameters = knowledge stored) from model compute (active parameters = inference cost). By routing each token to only the most relevant 1-2 experts out of 8+, MoE models achieve the quality of much larger dense models at a fraction of the inference cost. The key challenges are load balancing (preventing expert collapse), memory (all experts must be loaded), and training stability. MoE has become the dominant architecture for frontier models because it offers the best quality-per-FLOP tradeoff available.
