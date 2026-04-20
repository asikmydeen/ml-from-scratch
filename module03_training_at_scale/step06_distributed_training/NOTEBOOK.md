# Step 06: Distributed Training

## Prerequisites
- Understanding of gradient accumulation (Step 05)
- Understanding of mixed precision training (Step 04)
- Basic awareness of GPU memory constraints

## The Big Idea

A single GPU has a fixed amount of memory. A 7B parameter model needs ~28GB just for weights in fp32 -- and training requires gradients, optimizer states, and activations on top of that, easily exceeding 100GB. No single consumer GPU can hold this. Even if memory were unlimited, training on one GPU is slow: a single A100 might take months to train a large model that 1000 GPUs could finish in days.

**Distributed training** splits the work across multiple GPUs (or multiple machines, each with multiple GPUs). There are several strategies for how to split: you can give each GPU the same model but different data (data parallelism), split the model itself across GPUs (model parallelism), or use hybrid approaches. Modern large-scale training uses all of these simultaneously.

This step is conceptual. We will not actually run multi-GPU code (you likely have 0 or 1 GPU), but we will implement the math and logic behind distributed training so you understand what frameworks like PyTorch DDP, FSDP, and DeepSpeed are doing under the hood.

## Key Concepts

### 1. Why Distribute?

Two independent reasons push us to multiple GPUs:

**Memory**: A 70B model needs ~280GB in fp32 just for parameters. With Adam optimizer states (2x parameters) and gradients, that is over 1TB. No single GPU exists with that much memory. The model must be split across devices.

**Speed**: Even if a model fits on one GPU, training on trillions of tokens takes too long. With 8 GPUs processing data in parallel, training is roughly 8x faster (minus communication overhead).

```
Model Size    | Params Memory | Training Memory | Min GPUs (80GB each)
------------- | ------------- | --------------- | --------------------
1B            | 4GB           | ~20GB           | 1
7B            | 28GB          | ~140GB          | 2
70B           | 280GB         | ~1.4TB          | 18
405B          | 1.6TB         | ~8TB            | 100+
```

### 2. Data Parallelism (DP)

The simplest and most common strategy. Every GPU has a complete copy of the model. Each GPU processes a different mini-batch. After the backward pass, gradients are averaged across all GPUs, and every GPU applies the same update.

```
GPU 0: model copy → batch 0 → gradients 0 ─┐
GPU 1: model copy → batch 1 → gradients 1 ──┼→ average → update all copies
GPU 2: model copy → batch 2 → gradients 2 ──┤
GPU 3: model copy → batch 3 → gradients 3 ─┘
```

The averaged gradient is mathematically identical to processing one large batch (just like gradient accumulation, but parallel instead of sequential).

**All-Reduce**: The operation that averages gradients across GPUs. Efficient implementations (ring all-reduce) achieve near-linear scaling -- 8 GPUs are nearly 8x faster.

**Effective batch size** = micro_batch_size * num_GPUs * accumulation_steps

**Limitation**: Every GPU must hold the full model + optimizer states. For a 7B model, each GPU needs ~140GB for training. This limits DP to models that fit on a single GPU.

### 3. Model Parallelism (Tensor Parallelism)

Split individual layers across GPUs. For example, a linear layer with shape (4096, 16384) can be split column-wise across 4 GPUs, each holding (4096, 4096).

```
Full linear layer: W is (4096, 16384)

GPU 0: W_0 is (4096, 4096)  → partial output 0
GPU 1: W_1 is (4096, 4096)  → partial output 1
GPU 2: W_2 is (4096, 4096)  → partial output 2
GPU 3: W_3 is (4096, 4096)  → partial output 3

Concatenate partial outputs → full output (4096, 16384)
```

This reduces per-GPU memory but requires communication within every layer (forward and backward). It works best within a single machine where GPUs are connected by fast NVLink.

### 4. Pipeline Parallelism

Split the model by layers: GPU 0 gets layers 0-5, GPU 1 gets layers 6-11, GPU 2 gets layers 12-17, etc.

```
Input → [GPU 0: Layers 0-5] → [GPU 1: Layers 6-11] → [GPU 2: Layers 12-17] → Output
```

**Problem**: Naive pipeline has massive idle time ("pipeline bubble"). While GPU 0 processes micro-batch 1, GPUs 1 and 2 are idle.

**Solution**: Micro-batching. Split the batch into micro-batches and pipeline them:

```
Time →
GPU 0: [mb1] [mb2] [mb3] [mb4]  idle   idle   idle  [bw4] [bw3] [bw2] [bw1]
GPU 1:  idle [mb1] [mb2] [mb3] [mb4]   idle  [bw4]  [bw3] [bw2] [bw1]  idle
GPU 2:  idle  idle [mb1] [mb2] [mb3]  [mb4]  [bw4]  [bw3] [bw2] [bw1]  idle
```

Still some bubble time, but much less than naive pipelining. GPipe and PipeDream are two approaches to pipeline scheduling.

### 5. FSDP (Fully Sharded Data Parallelism)

FSDP (PyTorch's implementation of ZeRO) combines ideas from data and model parallelism. Instead of each GPU holding a full model copy, the model parameters, gradients, and optimizer states are sharded (split) across GPUs.

```
Standard DP (each GPU holds everything):
  GPU 0: [full params] [full grads] [full optimizer]  → 3x model size per GPU
  GPU 1: [full params] [full grads] [full optimizer]  → 3x model size per GPU

FSDP (sharded across GPUs):
  GPU 0: [params shard 0] [grads shard 0] [opt shard 0]  → 3x / N per GPU
  GPU 1: [params shard 1] [grads shard 1] [opt shard 1]  → 3x / N per GPU
```

When a layer needs to compute, FSDP gathers its full parameters from all GPUs (all-gather), runs the computation, then discards the non-local shards. This trades communication for memory.

**Memory per GPU** = total_memory / num_GPUs (linear scaling!)

### 6. DeepSpeed ZeRO Stages

DeepSpeed's ZeRO (Zero Redundancy Optimizer) progressively shards more state:

| Stage | What's Sharded | Memory per GPU | Communication |
|---|---|---|---|
| ZeRO-1 | Optimizer states | ~60% of DP | Low overhead |
| ZeRO-2 | + Gradients | ~40% of DP | Moderate overhead |
| ZeRO-3 | + Parameters | ~(1/N) of DP | High overhead |

ZeRO-3 is conceptually the same as FSDP. Each stage trades more communication for more memory savings.

```
Training a 7B model with Adam (16 bytes/param):

DP (no ZeRO):    7B * 16 = 112GB per GPU
ZeRO-1 (8 GPUs): 7B * 8 + (7B * 8 / 8) = 63GB per GPU
ZeRO-2 (8 GPUs): 7B * 4 + (7B * 12 / 8) = 38.5GB per GPU
ZeRO-3 (8 GPUs): 7B * 16 / 8 = 14GB per GPU
```

### 7. Putting It All Together

Large-scale training (like Llama 3 405B) uses all strategies simultaneously:

```
8 machines, each with 8 GPUs (64 GPUs total):

Within each machine (fast NVLink):
  - Tensor Parallelism across 8 GPUs (split layers)

Across machines (slower network):
  - Pipeline Parallelism (split layer groups)
  - Data Parallelism (replicate and split data)
  - FSDP/ZeRO (shard optimizer states)
```

This is called **3D parallelism** (data + tensor + pipeline). The exact configuration depends on model size, cluster topology, and network bandwidth.

### 8. Communication Primitives

| Operation | What it Does | Used For |
|---|---|---|
| Broadcast | One GPU sends to all | Distributing model at start |
| Reduce | All GPUs combine to one | Collecting final metrics |
| All-Reduce | All GPUs combine, all get result | Gradient averaging in DP |
| All-Gather | All GPUs share shards, all get full | Parameter gathering in FSDP |
| Scatter | One GPU splits to all | Distributing data shards |

**Ring All-Reduce**: The most common implementation. GPUs form a ring, each sending/receiving chunks. Total communication = 2 * (N-1)/N * data_size, nearly independent of GPU count.

## Code Walkthrough

**File:** `distributed_concepts.py`

Since we cannot actually run multi-GPU code on a single machine, this file demonstrates the math and logic behind distributed training:

1. **Data parallelism simulation**: Shows that averaging gradients from K workers processing different data is equivalent to computing the gradient on all data at once.
2. **Model sharding calculations**: Computes memory requirements per GPU for different parallelism strategies and ZeRO stages.
3. **Ring all-reduce simulation**: Steps through the ring all-reduce algorithm on simulated "GPUs" (Python lists).
4. **Pipeline parallelism scheduling**: Visualizes the pipeline bubble and micro-batch scheduling.
5. **FSDP gather/shard simulation**: Demonstrates the gather-compute-shard pattern.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module03_training_at_scale/step06_distributed_training/
python distributed_concepts.py
```

## Exercises

### Exercise 1: Communication Cost
Calculate the total bytes transferred in ring all-reduce for a 7B model with fp32 gradients across 8 GPUs. Compare with naive all-reduce (everyone sends to everyone).

### Exercise 2: Scaling Efficiency
If 1 GPU trains at 100 tokens/second and communication overhead is 10% per GPU added, what is the throughput with 8 GPUs? With 64? At what point does adding GPUs give less than 50% efficiency?

### Exercise 3: Memory Budget
You have 8 GPUs with 80GB each. What is the largest model you can train (in parameters) with: (a) standard DP, (b) ZeRO-1, (c) ZeRO-3? Assume Adam optimizer (16 bytes/param for training) and 20% memory reserved for activations.

### Exercise 4: Pipeline Bubble
For a 4-stage pipeline processing 8 micro-batches, calculate the bubble ratio (idle time / total time). How does the bubble change with 16 micro-batches? With 32?

### Exercise 5: 3D Parallelism Design
You need to train a 70B model on a cluster of 4 machines with 8 GPUs each (32 total, 80GB each). Design a parallelism strategy: how would you split tensor/pipeline/data parallelism? What is the per-GPU memory budget?

## Key Takeaway

Distributed training enables models that exceed single-GPU memory and makes training feasible in reasonable time. Data parallelism (each GPU gets different data, gradients are averaged) is the simplest approach but requires each GPU to hold the full model. FSDP and ZeRO shard everything across GPUs, enabling models far larger than any single GPU's memory. Pipeline and tensor parallelism split the model itself across devices. Real large-scale training combines all these strategies (3D parallelism). While you will likely use libraries (PyTorch DDP/FSDP, DeepSpeed) rather than implementing these from scratch, understanding the underlying concepts -- gradient averaging, parameter sharding, communication primitives, and pipeline scheduling -- is essential for debugging, configuring, and reasoning about distributed training systems.
