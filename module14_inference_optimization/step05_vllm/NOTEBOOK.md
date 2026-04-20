# Step 05: vLLM — The Standard for LLM Serving

## Prerequisites
- Understanding of KV cache (Step 01)
- Understanding of continuous batching (Step 03)
- Familiarity with API concepts (REST endpoints)
- Understanding of memory management concepts

## The Big Idea

vLLM (pronounced "v-L-L-M") is the most widely used open-source framework for serving large language models in production. Its key innovation is PagedAttention, which manages KV cache memory like an operating system manages virtual memory — using fixed-size pages instead of contiguous allocation. This eliminates the memory fragmentation problem that plagues other serving systems and enables nearly 100% memory utilization.

Before vLLM, serving LLMs at scale meant choosing between wasting memory (pre-allocating maximum sequence length for every request) or complex memory management (moving KV cache around as sequences grow). PagedAttention solves this elegantly: KV cache is divided into fixed-size blocks (pages) that can be scattered across GPU memory. A page table maps logical sequence positions to physical memory locations, just like OS virtual memory. This simple idea eliminates fragmentation and enables sharing KV cache between requests (e.g., common system prompts).

Beyond PagedAttention, vLLM bundles all the optimizations covered in this module: continuous batching, Flash Attention, speculative decoding, tensor parallelism for multi-GPU, and quantization support. It provides an OpenAI-compatible API, making it a drop-in replacement for the OpenAI API. vLLM typically achieves 2-4x higher throughput than HuggingFace's generate() for concurrent workloads.

## Key Concepts

### 1. The Memory Fragmentation Problem

```
Without PagedAttention -- contiguous KV cache:

  GPU Memory:
  [R1_KV_______][R2_KV___][FREE][R3_KV____________][FREE]

  Problem 1: Request 1 was allocated for max 2048 tokens
    but only generated 200. 90% of its allocation is wasted.

  Problem 2: New request needs 1000 tokens of cache.
    Total free memory: 1500 tokens. But it's fragmented
    into two blocks of 500 and 1000. Can't fit!

  Typical utilization: 50-60% of GPU memory actually used.
```

### 2. PagedAttention Solution

```
PagedAttention -- paged KV cache (like OS virtual memory):

  Physical pages (fixed size, e.g., 16 tokens each):
  [P1:R1][P2:R2][P3:R1][P4:R3][P5:R2][P6:FREE][P7:R3][P8:FREE]

  Page Table (logical -> physical mapping):
    R1: page 0 -> P1, page 1 -> P3
    R2: page 0 -> P2, page 1 -> P5
    R3: page 0 -> P4, page 1 -> P7

  Benefits:
  - No fragmentation: pages are fixed size, any free page works
  - No over-allocation: allocate pages on demand as tokens grow
  - Sharing: same prompt -> share physical pages (copy-on-write)
  - Near 100% memory utilization

  Analogy:
    Old way: renting whole apartments (contiguous, wasteful)
    PagedAttention: renting rooms (pages, efficient, flexible)
```

### 3. KV Cache Sharing

```
Many requests share the same system prompt:

  Request 1: "You are a helpful assistant." + "What is..."
  Request 2: "You are a helpful assistant." + "How do I..."
  Request 3: "You are a helpful assistant." + "Explain..."

Without sharing:
  3 copies of system prompt KV cache = 3x memory

With PagedAttention sharing:
  System prompt pages shared (read-only)
  Only user-specific tokens get new pages

  Page Table:
    R1: [shared_P1][shared_P2][unique_P3][unique_P4]
    R2: [shared_P1][shared_P2][unique_P5][unique_P6]
    R3: [shared_P1][shared_P2][unique_P7]

  Memory savings: significant for long system prompts!
  This is called "prefix caching" in vLLM.
```

### 4. vLLM Architecture

```
  Client Requests
       |
  [OpenAI-Compatible API Server]
       |
  [Scheduler (Continuous Batching)]
       |
  [PagedAttention Engine]
       |
  [Model Executor (GPU)]
       |
  [KV Cache Manager (Paged)]

  Components:
  - API Server: OpenAI-compatible REST API
  - Scheduler: continuous batching, preemption
  - Engine: PagedAttention + Flash Attention
  - Executor: model inference on GPU(s)
  - KV Manager: page allocation, deallocation, sharing
```

### 5. vLLM Features

```
Feature                 | Description
------------------------|------------------------------------------
PagedAttention          | Paged KV cache management
Continuous batching     | Dynamic request scheduling
Flash Attention         | IO-aware attention computation
Speculative decoding    | Draft model acceleration
Tensor parallelism      | Multi-GPU model splitting
Quantization            | AWQ, GPTQ, SqueezeLLM support
Prefix caching          | Share common prompt KV cache
OpenAI API              | Drop-in replacement for OpenAI
Streaming               | Server-Sent Events for token streaming
LoRA serving            | Multiple LoRA adapters simultaneously
```

### 6. vLLM vs Alternatives

```
Framework       | Throughput | Features      | Ease of Use | Notes
----------------|-----------|---------------|-------------|------------------
vLLM            | Highest   | Most complete | Medium      | Industry standard
TGI (HF)       | High      | Good          | Easy        | HuggingFace native
TensorRT-LLM   | Highest   | Full          | Hard        | NVIDIA optimized
Ollama          | Low       | Basic         | Easiest     | Local development
llama.cpp       | Medium    | Basic         | Medium      | CPU-friendly
HF generate()  | Lowest    | Basic         | Easiest     | Development only

When to use vLLM:
  - Production serving with multiple concurrent users
  - Need maximum throughput per GPU dollar
  - Want OpenAI-compatible API
  - Need advanced features (LoRA, prefix caching)

When NOT to use vLLM:
  - Simple local development (use Ollama)
  - CPU-only deployment (use llama.cpp)
  - Single-request batch processing (HF generate is fine)
```

### 7. Performance Benchmarks

```
Typical improvements over HuggingFace generate():

  Metric                | HF generate | vLLM    | Improvement
  ----------------------|-------------|---------|------------
  Throughput (1 user)   | ~30 tok/s   | ~35 tok/s | 1.2x
  Throughput (16 users) | ~30 tok/s   | ~120 tok/s | 4x
  Throughput (64 users) | ~30 tok/s   | ~200 tok/s | 7x
  Memory utilization    | ~55%        | ~95%    | 1.7x
  Max concurrent users  | 1-4         | 32-128  | 30x

  Key insight: vLLM's advantage grows with concurrent users.
  For single-user, the difference is small.
  For production with many users, vLLM is dramatically better.
```

## Code Walkthrough

**Files:**
- `vllm_serving.py` — Demonstrates LLM serving with vLLM (if installed) or falls back to HuggingFace's TextIteratorStreamer for streaming generation. Shows how to create an OpenAI-compatible API, benchmark throughput with concurrent requests, and compare serving performance.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module14_inference_optimization/step05_vllm/

# Option 1: Install vLLM and run
pip install vllm
python vllm_serving.py

# Option 2: Without vLLM (falls back to HuggingFace streaming)
python vllm_serving.py
```

Expected runtime: 5-10 minutes.

## Exercises

1. **Throughput Scaling**: Send 1, 4, 16, 32 concurrent requests and measure throughput. Plot tokens/second vs concurrent users. Where does throughput saturate?

2. **Prefix Caching**: Send 20 requests with the same long system prompt but different user messages. Compare throughput with and without prefix caching enabled.

3. **Model Quantization**: Serve the same model in fp16, int8, and int4 via vLLM. Compare throughput, latency, and output quality.

4. **API Compatibility**: Write a client that works with both the OpenAI API and your vLLM server. Switch between them with a single config change.

5. **Load Testing**: Use a tool like `locust` or write a script to simulate 100 users sending requests over 5 minutes. Measure p50, p95, p99 latency under load.

## Key Takeaway

vLLM is the industry standard for LLM serving because it combines PagedAttention (near-perfect memory utilization), continuous batching (optimal scheduling), and an OpenAI-compatible API into a single production-ready package. Its advantage grows dramatically with concurrent users — while single-user performance is similar to simpler solutions, vLLM can serve 10-30x more concurrent users on the same hardware. If you are deploying an LLM to serve multiple users, vLLM should be your first choice.
