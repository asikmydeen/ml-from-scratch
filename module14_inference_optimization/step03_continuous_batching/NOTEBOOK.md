# Step 03: Continuous Batching — Efficient Request Scheduling

## Prerequisites
- Understanding of KV cache (Step 01)
- Basic understanding of GPU throughput and latency
- Familiarity with web server concepts (requests, queuing)
- Understanding of batch processing vs stream processing

## The Big Idea

When serving a language model to many users simultaneously, you want to process multiple requests at once (batching) to maximize GPU utilization. The naive approach — "static batching" — waits for a batch of requests, processes them all together, and waits for the longest one to finish before releasing any results. This wastes GPU time because short requests sit idle waiting for long ones.

Continuous batching solves this by allowing requests to enter and exit the batch at any time. When one request finishes generating, its slot is immediately filled by the next waiting request, without interrupting the ongoing requests. This is "iteration-level scheduling" — the scheduler makes decisions at every single token generation step, not just at the batch level.

This is the scheduling strategy used by all major LLM serving frameworks (vLLM, TGI, TensorRT-LLM). The difference in throughput is dramatic: continuous batching can achieve 2-4x higher throughput than static batching by eliminating idle time. Understanding this concept is essential for anyone deploying LLMs at scale.

## Key Concepts

### 1. The Static Batching Problem

```
Requests arrive:  R1 (50 tokens), R2 (200 tokens), R3 (30 tokens)

Static Batching:
  Wait for batch -> Process all -> Wait for ALL to finish

  Time --->
  R1: [=====...............................] Done at T=200
  R2: [====================================] Done at T=200
  R3: [===.................................]  Done at T=200

  R1 generates 50 tokens but waits until R2 finishes (200 tokens)
  R3 generates 30 tokens but waits until R2 finishes (200 tokens)

  R1 latency: 200 steps (but only needed 50!)
  R3 latency: 200 steps (but only needed 30!)

  GPU does useless padding computation for finished requests.
  Total wasted compute: (200-50) + (200-30) = 320 wasted steps
```

### 2. Continuous Batching Solution

```
  Time --->
  R1: [=====] Done!
  R2: [====================================] Done!
  R3: [===] Done!
  R4:       [========] Done!     <- joined when R3 finished
  R5:            [===========] Done!  <- joined when R1 finished

  Requests leave as soon as they finish.
  New requests join immediately.

  R1 latency: 50 steps (correct!)
  R3 latency: 30 steps (correct!)

  GPU is always fully utilized -- no padding waste.
  Throughput: much higher because no idle slots.
```

### 3. Iteration-Level Scheduling

```
At EVERY generation step, the scheduler:
  1. Check if any request has finished (reached EOS or max length)
  2. Remove finished requests from the batch
  3. Check if any request is waiting in the queue
  4. Add waiting requests to fill empty slots
  5. Run one generation step for all active requests

  This is called "iteration-level scheduling" because
  scheduling decisions happen at every single iteration
  (token generation step), not at the batch level.

  Decision granularity comparison:
    Static: schedule once per batch (coarse)
    Continuous: schedule every iteration (fine)
```

### 4. Padding Waste

```
Static batching with different-length prompts:

  Request A: [token1, token2, token3, PAD, PAD, PAD]  <- 50% wasted
  Request B: [token1, token2, token3, token4, token5, token6]

  The PAD tokens require GPU memory and some computation
  but produce no useful output.

  Utilization = useful_tokens / (useful_tokens + pad_tokens)

  With varying prompt lengths:
    Worst case: 1 token + max_length tokens -> ~50% utilization
    Best case: all same length -> 100% utilization

  Continuous batching avoids this by processing each request
  at its own length, with no padding needed.
```

### 5. Memory Management with Continuous Batching

```
Challenge: Each request has its own KV cache, and requests
enter/exit at different times.

Memory layout (static):
  [KV_R1_full][KV_R2_full][KV_R3_full]
  All allocated at start, all freed at end
  Maximum memory = batch_size * max_seq_length * cache_per_token

Memory layout (continuous, naive):
  [KV_R1][..free..][KV_R4_growing][KV_R2_growing][..free..]
  Fragmented! Hard to add new requests.

Memory layout (PagedAttention -- vLLM):
  Block-based allocation, like OS virtual memory
  [B1_R1][B1_R2][B2_R1][B1_R4][B2_R2][B3_R2]...
  No fragmentation! Efficient memory utilization.
```

### 6. Throughput vs Latency Tradeoff

```
  Batch Size  | Throughput   | Per-Request Latency
  ------------|--------------|--------------------
  1           | Low          | Lowest (no waiting)
  4           | Medium       | Low
  16          | High         | Medium
  64          | Highest      | Higher
  256         | Saturated    | Highest

  With continuous batching, you get:
  - Near-optimal throughput (always processing full batch)
  - Near-optimal latency (requests don't wait for others)
  - Best of both worlds!
```

### 7. Real-World Implementation

```
vLLM scheduling loop (simplified):

  while True:
      # 1. Run one generation step for all active requests
      outputs = model.step(active_requests)

      # 2. Check for completed requests
      for req in active_requests:
          if req.is_done():
              send_response(req)
              active_requests.remove(req)

      # 3. Fill empty slots from queue
      while len(active_requests) < max_batch and queue:
          new_req = queue.pop()
          active_requests.add(new_req)
          prefill(new_req)  # Process prompt

  Key: prefill (processing prompt) and decode (generating tokens)
  can happen in the SAME batch, but prefill is compute-heavy
  while decode is memory-heavy. Advanced schedulers handle this.
```

## Code Walkthrough

**Files:**
- `batching_demo.py` — Simulates static vs continuous batching: generates a queue of requests with different prompt and generation lengths, processes them with both strategies, and measures average latency, throughput, and GPU utilization. Includes visualizations of timeline and utilization.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module14_inference_optimization/step03_continuous_batching/
python batching_demo.py
```

Expected runtime: 1-2 minutes (simulation, no model needed).

## Exercises

1. **Request Distribution**: Change the distribution of request lengths (e.g., all short, all long, bimodal). How does the distribution affect the relative benefit of continuous batching?

2. **Queue Depth**: Simulate with different queue depths (10, 100, 1000 requests). How does throughput scale with queue depth for each strategy?

3. **Batch Size Limit**: Add a maximum batch size constraint. How does limiting batch size to 4, 8, 16, 32 affect throughput and latency?

4. **Priority Scheduling**: Implement a priority queue where some requests are marked as high-priority. Show how continuous batching can prioritize requests while static batching cannot.

5. **Prefill Cost**: In reality, processing a prompt (prefill) is much more expensive than generating a single token (decode). Modify the simulation to account for this. How does it affect scheduling decisions?

## Key Takeaway

Continuous batching eliminates the waste inherent in static batching by allowing requests to enter and exit the batch at every generation step. Short requests complete quickly without waiting for long ones, new requests fill empty slots immediately, and the GPU stays fully utilized. This simple scheduling change typically delivers 2-4x throughput improvement and is the foundation of all production LLM serving frameworks.
