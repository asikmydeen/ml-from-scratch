# Step 06: Cost Optimization — Making ML Inference Affordable

## Prerequisites
- Understanding of model serving and API design (Steps 01-02)
- Familiarity with quantization concepts (Module 14)
- Basic understanding of cloud pricing (GPU instances, API costs)
- Understanding of caching concepts

## The Big Idea

Running LLMs in production is expensive. A single NVIDIA A100 GPU costs $2-4 per hour on cloud providers, and a model like Llama 70B requires at least two of them. At $6/hour, that is $4,320/month — before you factor in networking, storage, load balancing, and engineering time. Meanwhile, the OpenAI API charges per token and can cost even more at scale. The question every ML team faces is: how do we minimize cost while maintaining quality and latency?

Cost optimization for ML inference is not a single technique but a toolkit of complementary approaches. The major levers are: (1) quantization — reducing model precision from FP16 to INT8 or INT4, which halves or quarters memory usage and increases throughput, (2) batching — processing multiple requests together to amortize the overhead, (3) caching — storing and reusing responses to identical or similar prompts, (4) model routing — using a smaller, cheaper model for simple queries and only escalating to larger models when needed, and (5) infrastructure optimization — choosing the right GPU, using spot instances, and right-sizing your deployment.

The self-hosting vs API decision is fundamental. APIs (OpenAI, Anthropic, Google) charge per token with no upfront cost — great for low volume. Self-hosting has high fixed costs (GPUs) but near-zero marginal cost per request — better at scale. The crossover point depends on your volume, model size, and latency requirements. A rough rule of thumb: if you are spending more than $2,000/month on API calls with a single model, self-hosting is likely cheaper.

Response caching is the single most impactful optimization for many workloads. If 20% of your prompts are repeated or nearly identical (common in customer support, FAQ systems, and coding assistants), a cache eliminates those GPU cycles entirely. A simple hash-based cache with an LRU eviction policy can reduce costs by 15-30% with minimal engineering effort.

Model routing is the most sophisticated optimization. Instead of sending every query to GPT-4 or Llama 70B, you use a lightweight classifier or the small model itself to determine query difficulty. Simple queries (greetings, factual lookups, straightforward translations) go to a fast, cheap model (Llama 3B or GPT-3.5). Only complex queries (multi-step reasoning, creative writing, nuanced analysis) get routed to the expensive model. This can reduce costs by 40-60% with careful threshold tuning.

## Key Concepts

### 1. Cost Components

```
Component        | Cost Driver              | Optimization
-----------------|--------------------------|---------------------------
GPU compute      | $/hour per GPU           | Quantization, batching
API tokens       | $/1K tokens              | Caching, shorter prompts
Networking       | Data transfer            | Edge caching, compression
Storage          | Model weights, cache     | Quantized models, TTLs
Engineering      | Developer time           | Use managed services
Idle time        | GPU sitting unused       | Autoscaling, spot instances
```

### 2. Self-Hosting vs API Cost Model

```
Self-Hosting:
  Fixed:   GPU instance ($2-6/hour = $1,440-$4,320/month)
  Scaling: More GPUs for more throughput
  Marginal: ~$0 per additional request (until capacity)
  Break-even: High volume (>100K requests/day typically)

API (OpenAI/Anthropic):
  Fixed:   $0
  Scaling: Automatic
  Marginal: $0.50-$60 per 1M tokens (varies by model)
  Break-even: Low volume (<50K requests/day typically)

Hybrid:
  Base load → self-hosted (predictable cost)
  Burst traffic → API (elastic, pay-per-use)
  Best of both worlds, more complex to manage
```

### 3. Quantization Cost Impact

```
Precision | Memory | Throughput | Quality    | Cost Reduction
----------|--------|------------|------------|---------------
FP32      | 4x     | 1x         | Baseline   | 0%
FP16      | 2x     | 2x         | ~Same      | ~50%
INT8      | 1x     | 3-4x       | ~98% of FP | ~70%
INT4      | 0.5x   | 4-6x       | ~95% of FP | ~80%

Practical impact:
  Llama 70B FP16: needs 2x A100 80GB  ($6/hr)
  Llama 70B INT4: fits on 1x A100 80GB ($3/hr)
  = 50% cost reduction from quantization alone
```

### 4. Response Caching

```
Cache Strategy:
  Key: hash(model + prompt + temperature + max_tokens)
  Value: generated response
  TTL: 1 hour to 24 hours (depends on freshness needs)
  Eviction: LRU (least recently used)
  Storage: Redis (fast) or local dict (simpler)

Cache hit rates by use case:
  Customer support bot:  30-50% (many repeated questions)
  Code completion:       10-20% (some repeated patterns)
  Creative writing:      5-10% (mostly unique queries)
  Search/RAG:            20-40% (common searches)
  Translation:           15-30% (common phrases)
```

### 5. Model Routing

```
Query arrives
  |
  v
[Classifier: Simple or Complex?]
  |                    |
  Simple               Complex
  |                    |
  v                    v
Small model          Large model
(Llama 3B)           (Llama 70B)
$0.001/req           $0.01/req

Routing strategies:
  1. Keyword-based:    If prompt < 50 tokens → small model
  2. Classifier:       Train a tiny model to route queries
  3. Cascade:          Try small model first, escalate if uncertain
  4. Confidence:       Check small model's confidence; if low, use large
  5. Task-based:       Translation → small, reasoning → large

Example savings:
  1000 requests/day, 60% simple, 40% complex
  Without routing: 1000 x $0.01 = $10/day
  With routing:    600 x $0.001 + 400 x $0.01 = $4.60/day
  Savings: 54%
```

### 6. Infrastructure Optimization

```
Technique           | Savings  | Trade-off
--------------------|----------|---------------------------
Spot/preemptible    | 60-70%   | Can be interrupted
Reserved instances  | 30-40%   | Committed for 1-3 years
Right-sizing GPU    | 20-50%   | Smaller GPU = less headroom
Autoscaling         | 30-50%   | Cold start latency
Multi-model serving | 20-30%   | Shared GPU memory management
Off-peak scheduling | 10-20%   | Not available 24/7
```

### 7. Prompt Engineering for Cost

```
Shorter prompts = fewer tokens = lower cost.

Before (340 tokens):
  "You are a helpful, harmless, and honest AI assistant.
   Please help me with the following task. I would like
   you to analyze the sentiment of the following text and
   provide a detailed explanation of why you classified
   it the way you did, including any nuances..."

After (45 tokens):
  "Classify the sentiment of this text as positive,
   negative, or neutral. Reply with one word.\n\nText: ..."

Cost impact:
  10K requests/day x 300 token savings x $0.03/1K tokens
  = $90/day saved = $2,700/month
```

## Code Walkthrough

**Files:**
- `cost_calculator.py` — Calculates and compares costs between self-hosting and API providers, implements a response cache with hit rate tracking, demonstrates model routing with cost analysis, and provides a comprehensive cost optimization report with recommendations.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module15_deployment/step06_cost_optimization/

# Run the cost calculator
python cost_calculator.py
```

Expected runtime: A few seconds (pure calculation, no model loading).

## Exercises

1. **Your Workload**: Estimate your expected request volume, average prompt length, and average completion length. Use the cost calculator to compare self-hosting vs API for your specific workload. At what volume does self-hosting become cheaper?

2. **Cache Simulation**: Implement a semantic cache that caches not just exact matches but also similar prompts (using embedding similarity). Compare hit rates between exact-match and semantic caching on a set of 1000 sample prompts.

3. **Router Implementation**: Build a simple model router that uses prompt length and keyword detection to route between a small and large model. Test it on 100 diverse prompts and measure cost savings vs quality loss.

4. **Spot Instance Strategy**: Research spot instance pricing for GPU instances on AWS, GCP, and Azure. Design a strategy that uses spot instances for batch processing and on-demand for real-time serving.

5. **Cost Dashboard**: Build a real-time cost tracking dashboard that monitors: tokens consumed, cost per request, projected monthly cost, and cost by endpoint. Use the monitoring patterns from Step 05.

## Key Takeaway

ML inference cost optimization is a toolkit, not a single technique. Quantization reduces GPU requirements, batching improves utilization, caching eliminates redundant computation, model routing matches query complexity to model capability, and infrastructure choices (spot instances, autoscaling, right-sizing) reduce the base cost. The most impactful single optimization for most teams is response caching (15-30% savings with minimal effort), followed by model routing (40-60% savings with more engineering). Always measure before optimizing — profile your actual workload to find where the money goes.
