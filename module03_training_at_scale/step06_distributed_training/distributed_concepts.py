"""
Module 03, Step 06: Distributed Training Concepts
===================================================

Conceptual demonstration of distributed training strategies.
Since we likely have only 1 GPU (or none), this simulates the
math and logic behind data parallelism, model sharding, FSDP,
ring all-reduce, and pipeline parallelism.

Key insight: distributed training is about splitting work (data
or model) across devices and managing communication between them.
"""

import torch
import torch.nn as nn
import numpy as np
import time


# ===================================================================
# 1. DATA PARALLELISM: PROVING GRADIENT EQUIVALENCE
# ===================================================================

print("=" * 60)
print("DATA PARALLELISM: Gradient Equivalence")
print("=" * 60)

torch.manual_seed(42)

# Create a simple model and dataset
model_single = nn.Linear(10, 1, bias=True)
model_dp = nn.Linear(10, 1, bias=True)
model_dp.load_state_dict(model_single.state_dict())

X = torch.randn(32, 10)
y = torch.randn(32, 1)
criterion = nn.MSELoss()

# ----- Method 1: Single GPU processes all 32 examples -----
print(f"\n--- Single GPU: batch of 32 ---")
model_single.zero_grad()
pred = model_single(X)
loss = criterion(pred, y)
loss.backward()
grad_single = model_single.weight.grad.clone()
print(f"  Loss: {loss.item():.6f}")
print(f"  Weight grad (first 5): {grad_single.flatten()[:5].tolist()}")

# ----- Method 2: Simulate 4 GPUs, each processing 8 examples -----
print(f"\n--- Simulated 4 GPUs: 8 examples each ---")
num_gpus = 4
batch_per_gpu = 8  # 4 * 8 = 32 total

# Each "GPU" computes gradients on its shard of data
gpu_gradients = []

for gpu_id in range(num_gpus):
    # Each GPU gets a different slice of data
    start = gpu_id * batch_per_gpu
    end = start + batch_per_gpu
    X_shard = X[start:end]
    y_shard = y[start:end]

    # Forward/backward on this GPU's data
    model_dp.zero_grad()
    pred = model_dp(X_shard)
    loss_gpu = criterion(pred, y_shard)
    loss_gpu.backward()

    gpu_grad = model_dp.weight.grad.clone()
    gpu_gradients.append(gpu_grad)
    print(f"  GPU {gpu_id}: loss={loss_gpu.item():.6f}")

# ALL-REDUCE: Average gradients across GPUs
# This is what torch.distributed.all_reduce does
averaged_grad = torch.stack(gpu_gradients).mean(dim=0)

print(f"\n  Averaged grad (first 5): {averaged_grad.flatten()[:5].tolist()}")
print(f"  Single GPU grad (first 5): {grad_single.flatten()[:5].tolist()}")

diff = (grad_single - averaged_grad).abs().max().item()
print(f"\n  Max gradient difference: {diff:.10f}")
print(f"  Gradients match: {diff < 1e-5}")

print("""
This proves: processing 8 examples on each of 4 GPUs, then averaging
the gradients, gives the same result as processing 32 examples on 1 GPU.

This is DATA PARALLELISM — the simplest distributed training strategy.
""")


# ===================================================================
# 2. RING ALL-REDUCE SIMULATION
# ===================================================================

print("=" * 60)
print("RING ALL-REDUCE ALGORITHM")
print("=" * 60)

print("""
Ring all-reduce efficiently averages data across N GPUs.
Each GPU sends/receives (N-1) times, with O(data_size) total traffic
(independent of GPU count!).

Two phases:
  1. Scatter-reduce: Each GPU ends up with 1/N of the final sum
  2. All-gather: Each GPU gets the full result
""")

def ring_allreduce_simulation(gpu_data, verbose=True):
    """
    Simulate ring all-reduce on a list of arrays.

    gpu_data: list of N arrays (one per "GPU"), all same shape.
    Returns: list of N arrays, each containing the average.
    """
    n_gpus = len(gpu_data)
    chunk_size = len(gpu_data[0])

    # We need data to be splittable into n_gpus chunks
    # For simplicity, assume data length is divisible by n_gpus
    assert chunk_size % n_gpus == 0, "Data must be divisible by number of GPUs"
    chunk_len = chunk_size // n_gpus

    # Split each GPU's data into chunks
    # gpu_chunks[i][j] = chunk j on GPU i
    gpu_chunks = []
    for i in range(n_gpus):
        chunks = [gpu_data[i][j*chunk_len:(j+1)*chunk_len].copy() for j in range(n_gpus)]
        gpu_chunks.append(chunks)

    if verbose:
        print(f"\nInitial state ({n_gpus} GPUs, {chunk_size} elements each):")
        for i in range(n_gpus):
            print(f"  GPU {i}: {gpu_data[i].tolist()}")

    # Phase 1: Scatter-reduce
    # N-1 steps. In each step, GPU i sends chunk (i-step) to GPU (i+1)
    # and receives from GPU (i-1), adding to its own chunk.
    if verbose:
        print(f"\n--- Phase 1: Scatter-Reduce ({n_gpus - 1} steps) ---")

    for step in range(n_gpus - 1):
        if verbose:
            print(f"\n  Step {step + 1}:")

        new_chunks = [row[:] for row in gpu_chunks]  # Copy

        for gpu_id in range(n_gpus):
            # Which chunk to send
            send_chunk_idx = (gpu_id - step) % n_gpus
            # Who to send to
            recv_gpu = (gpu_id + 1) % n_gpus

            # recv_gpu adds the received chunk to its own
            recv_chunk_idx = send_chunk_idx
            new_chunks[recv_gpu][recv_chunk_idx] = (
                gpu_chunks[recv_gpu][recv_chunk_idx] +
                gpu_chunks[gpu_id][send_chunk_idx]
            )

            if verbose and gpu_id < 3:  # Show first few transfers
                print(f"    GPU {gpu_id} → GPU {recv_gpu}: chunk {send_chunk_idx}")

        gpu_chunks = new_chunks

    if verbose:
        print(f"\n  After scatter-reduce, each GPU has one fully-reduced chunk:")
        for i in range(n_gpus):
            # The fully reduced chunk for GPU i is chunk (i+1) % n_gpus
            reduced_idx = (i + 1) % n_gpus
            print(f"    GPU {i}, chunk {reduced_idx}: {gpu_chunks[i][reduced_idx].tolist()}")

    # Phase 2: All-gather
    # N-1 steps. Similar to scatter-reduce, but just copy (don't add).
    if verbose:
        print(f"\n--- Phase 2: All-Gather ({n_gpus - 1} steps) ---")

    for step in range(n_gpus - 1):
        new_chunks = [row[:] for row in gpu_chunks]

        for gpu_id in range(n_gpus):
            send_chunk_idx = (gpu_id - step + 1) % n_gpus
            recv_gpu = (gpu_id + 1) % n_gpus
            new_chunks[recv_gpu][send_chunk_idx] = gpu_chunks[gpu_id][send_chunk_idx].copy()

        gpu_chunks = new_chunks

    # Reassemble and divide by N for average
    results = []
    for i in range(n_gpus):
        full = np.concatenate(gpu_chunks[i])
        results.append(full / n_gpus)

    if verbose:
        print(f"\n  Final result (averaged):")
        for i in range(n_gpus):
            print(f"    GPU {i}: {results[i].tolist()}")

        # Verify: should equal the mean of all inputs
        expected = np.mean(np.stack(gpu_data), axis=0)
        print(f"    Expected: {expected.tolist()}")
        max_diff = np.max(np.abs(results[0] - expected))
        print(f"    Max difference: {max_diff:.10f}")

    return results


# Small example
np.random.seed(42)
gpu_data = [
    np.array([1.0, 2.0, 3.0, 4.0]),
    np.array([5.0, 6.0, 7.0, 8.0]),
    np.array([9.0, 10.0, 11.0, 12.0]),
    np.array([13.0, 14.0, 15.0, 16.0]),
]

ring_allreduce_simulation(gpu_data)

# Communication cost analysis
print(f"\n--- Communication Cost ---")
model_params = 7_000_000_000  # 7B
bytes_per_param = 4  # fp32
total_data = model_params * bytes_per_param

for n_gpus in [2, 4, 8, 16, 64, 256]:
    # Ring all-reduce: 2 * (N-1)/N * data_size
    ring_cost_gb = 2 * (n_gpus - 1) / n_gpus * total_data / 1e9
    # Naive all-reduce: (N-1) * data_size (everyone sends to everyone)
    naive_cost_gb = (n_gpus - 1) * total_data / 1e9
    print(f"  {n_gpus:>4} GPUs: Ring={ring_cost_gb:>8.1f}GB, Naive={naive_cost_gb:>10.1f}GB, "
          f"Savings={naive_cost_gb / ring_cost_gb:.1f}x")

print("""
Ring all-reduce communication is nearly constant regardless of GPU count!
At 8 GPUs: ~49GB transferred per GPU (both phases combined).
This is why ring all-reduce enables near-linear scaling.
""")


# ===================================================================
# 3. MEMORY ANALYSIS: ZeRO STAGES
# ===================================================================

print("=" * 60)
print("MEMORY ANALYSIS: ZeRO Stages")
print("=" * 60)

def compute_training_memory(n_params, n_gpus, zero_stage, dtype_bytes=4):
    """
    Compute per-GPU memory for training with different ZeRO stages.

    Training memory breakdown (Adam optimizer, fp32):
      - Parameters: 4 bytes/param (fp32)
      - Gradients: 4 bytes/param (fp32)
      - Adam momentum (m): 4 bytes/param
      - Adam variance (v): 4 bytes/param
      Total: 16 bytes/param

    With mixed precision (bf16 params + fp32 optimizer):
      - Parameters (bf16): 2 bytes/param
      - Gradients (bf16): 2 bytes/param
      - Master params (fp32): 4 bytes/param
      - Adam momentum: 4 bytes/param
      - Adam variance: 4 bytes/param
      Total: 16 bytes/param (same! but activations are smaller)
    """
    param_bytes = n_params * dtype_bytes
    grad_bytes = n_params * dtype_bytes
    opt_m_bytes = n_params * 4  # Always fp32
    opt_v_bytes = n_params * 4  # Always fp32

    if zero_stage == 0:
        # Standard data parallelism: everything replicated
        per_gpu_params = param_bytes
        per_gpu_grads = grad_bytes
        per_gpu_opt = opt_m_bytes + opt_v_bytes
    elif zero_stage == 1:
        # ZeRO-1: Shard optimizer states
        per_gpu_params = param_bytes  # Replicated
        per_gpu_grads = grad_bytes    # Replicated
        per_gpu_opt = (opt_m_bytes + opt_v_bytes) / n_gpus  # Sharded
    elif zero_stage == 2:
        # ZeRO-2: Shard optimizer + gradients
        per_gpu_params = param_bytes  # Replicated
        per_gpu_grads = grad_bytes / n_gpus  # Sharded
        per_gpu_opt = (opt_m_bytes + opt_v_bytes) / n_gpus  # Sharded
    elif zero_stage == 3:
        # ZeRO-3 (FSDP): Shard everything
        per_gpu_params = param_bytes / n_gpus  # Sharded
        per_gpu_grads = grad_bytes / n_gpus    # Sharded
        per_gpu_opt = (opt_m_bytes + opt_v_bytes) / n_gpus  # Sharded
    else:
        raise ValueError(f"Unknown ZeRO stage: {zero_stage}")

    total = per_gpu_params + per_gpu_grads + per_gpu_opt
    return {
        'params_gb': per_gpu_params / 1e9,
        'grads_gb': per_gpu_grads / 1e9,
        'optimizer_gb': per_gpu_opt / 1e9,
        'total_gb': total / 1e9,
    }


# Compare ZeRO stages for different model sizes
model_sizes = {
    "1B": 1_000_000_000,
    "7B": 7_000_000_000,
    "13B": 13_000_000_000,
    "70B": 70_000_000_000,
}

n_gpus = 8
gpu_memory_gb = 80  # A100

for model_name, n_params in model_sizes.items():
    print(f"\n--- {model_name} parameters, {n_gpus} GPUs ({gpu_memory_gb}GB each) ---")
    print(f"  {'Strategy':>15} | {'Params':>8} | {'Grads':>8} | {'Optimizer':>9} | {'Total':>8} | {'Fits?':>5}")
    print(f"  {'-' * 65}")

    for stage in [0, 1, 2, 3]:
        stage_name = f"ZeRO-{stage}" if stage > 0 else "Standard DP"
        mem = compute_training_memory(n_params, n_gpus, stage)
        fits = "Yes" if mem['total_gb'] < gpu_memory_gb * 0.8 else "NO"
        print(f"  {stage_name:>15} | {mem['params_gb']:>6.1f}GB | {mem['grads_gb']:>6.1f}GB | "
              f"{mem['optimizer_gb']:>7.1f}GB | {mem['total_gb']:>6.1f}GB | {fits:>5}")


# ===================================================================
# 4. PIPELINE PARALLELISM VISUALIZATION
# ===================================================================

print(f"\n{'=' * 60}")
print("PIPELINE PARALLELISM: Schedule Visualization")
print("=" * 60)

def visualize_pipeline(n_stages, n_microbatches, verbose=True):
    """
    Visualize the GPipe-style pipeline schedule.

    Forward pass: micro-batches flow through stages sequentially.
    Backward pass: in reverse order.

    Returns: bubble_ratio (fraction of idle time)
    """
    total_time_slots = 0
    active_slots = 0

    # Forward passes
    # Micro-batch m arrives at stage s at time: s + m
    # So forward completes at time: (n_stages - 1) + (n_microbatches - 1) = n_stages + n_microbatches - 2

    # Backward passes start after all forward passes complete
    # Backward micro-batch m at stage s starts at:
    #   forward_end + (n_stages - 1 - s) + m

    forward_end = n_stages + n_microbatches - 1  # Time when last forward finishes
    total_time = forward_end + n_stages + n_microbatches - 1  # Add backward duration

    total_slots = total_time * n_stages
    active_forward = n_stages * n_microbatches  # Each micro-batch visits each stage
    active_backward = n_stages * n_microbatches

    bubble_slots = total_slots - active_forward - active_backward
    bubble_ratio = bubble_slots / total_slots

    if verbose:
        print(f"\n  Stages: {n_stages}, Micro-batches: {n_microbatches}")

        # Create the schedule grid
        width = min(total_time, 50)  # Cap display width
        scale = total_time / width

        for stage in range(n_stages):
            line = f"  Stage {stage}: "
            for t in range(width):
                actual_t = int(t * scale)
                cell = "."

                # Check if any forward micro-batch is active
                for mb in range(n_microbatches):
                    fwd_time = stage + mb
                    if actual_t == fwd_time:
                        cell = f"F"
                        break

                # Check if any backward micro-batch is active
                for mb in range(n_microbatches):
                    # Backward goes in reverse: last micro-batch first, last stage first
                    bwd_time = forward_end + (n_stages - 1 - stage) + mb
                    if actual_t == bwd_time:
                        cell = "B"
                        break

                line += cell
            print(line)

        print(f"\n  Total time slots: {total_slots}")
        print(f"  Active (fwd+bwd): {active_forward + active_backward}")
        print(f"  Bubble (idle):    {bubble_slots}")
        print(f"  Bubble ratio:     {bubble_ratio:.1%}")
        print(f"  Efficiency:       {1 - bubble_ratio:.1%}")

    return bubble_ratio


# Compare different configurations
print(f"\n--- Pipeline Schedules ---")

configs = [
    (4, 4),
    (4, 8),
    (4, 16),
    (8, 8),
    (8, 32),
]

for n_stages, n_mb in configs:
    visualize_pipeline(n_stages, n_mb, verbose=True)

print(f"\n--- Bubble Ratio vs Micro-batches ---")
print(f"  {'Stages':>6} | {'Micro-batches':>14} | {'Bubble':>7} | {'Efficiency':>10}")
print(f"  {'-' * 50}")
for stages in [4, 8]:
    for mbs in [4, 8, 16, 32, 64]:
        ratio = visualize_pipeline(stages, mbs, verbose=False)
        print(f"  {stages:>6} | {mbs:>14} | {ratio:>6.1%} | {1-ratio:>9.1%}")

print("""
More micro-batches → smaller bubble → higher efficiency.
But: more micro-batches = smaller micro-batch size per step,
which can hurt GPU utilization. It's a balance.
""")


# ===================================================================
# 5. FSDP GATHER-COMPUTE-SHARD PATTERN
# ===================================================================

print("=" * 60)
print("FSDP: Gather-Compute-Shard Pattern")
print("=" * 60)

print("""
FSDP (Fully Sharded Data Parallelism) works as follows:

1. Initially, each GPU holds only 1/N of the parameters
2. Before computing a layer:
   a. ALL-GATHER: collect full parameters from all GPUs
   b. COMPUTE: run forward/backward with full parameters
   c. DISCARD: throw away the non-local parameter shards
   d. REDUCE-SCATTER: distribute gradient shards back
""")

# Simulate FSDP with a simple model
n_gpus = 4
torch.manual_seed(42)

# A simple 2-layer model
layer_sizes = [(10, 32), (32, 1)]
full_params = [torch.randn(out_f, in_f) for in_f, out_f in layer_sizes]

print(f"Model: {sum(p.numel() for p in full_params)} parameters across {len(full_params)} layers")
print(f"Simulating {n_gpus} GPUs\n")

# Shard parameters across GPUs
def shard_tensor(tensor, n_gpus, gpu_id):
    """Get this GPU's shard of a parameter tensor."""
    flat = tensor.flatten()
    shard_size = (len(flat) + n_gpus - 1) // n_gpus  # Ceiling division
    start = gpu_id * shard_size
    end = min(start + shard_size, len(flat))
    return flat[start:end].clone()


def gather_tensor(shards, original_shape):
    """Simulate all-gather: combine shards into full tensor."""
    return torch.cat(shards).reshape(original_shape)


# Show what each GPU holds
print("--- Initial State (sharded) ---")
for gpu_id in range(n_gpus):
    total_elements = 0
    for layer_idx, param in enumerate(full_params):
        shard = shard_tensor(param, n_gpus, gpu_id)
        total_elements += len(shard)
    print(f"  GPU {gpu_id}: {total_elements} elements "
          f"(vs {sum(p.numel() for p in full_params)} full model)")

# Simulate forward pass through one layer
print(f"\n--- FSDP Forward Pass (Layer 0) ---")
X_input = torch.randn(8, 10)  # Batch of 8, 10 features

# Step 1: All-gather
print(f"  Step 1: All-gather layer 0 parameters")
shards = [shard_tensor(full_params[0], n_gpus, i) for i in range(n_gpus)]
gathered = gather_tensor(shards, full_params[0].shape)
print(f"    Gathered shape: {gathered.shape} ({gathered.numel()} elements)")
print(f"    Matches original: {torch.allclose(gathered, full_params[0])}")

# Step 2: Compute (each GPU processes its own data shard)
print(f"  Step 2: Compute forward pass")
batch_per_gpu = len(X_input) // n_gpus
for gpu_id in range(n_gpus):
    start = gpu_id * batch_per_gpu
    end = start + batch_per_gpu
    X_gpu = X_input[start:end]
    output = X_gpu @ gathered.T  # Forward: (2, 10) @ (10, 32) = (2, 32)
    print(f"    GPU {gpu_id}: input {X_gpu.shape} → output {output.shape}")

# Step 3: Discard non-local shards
print(f"  Step 3: Discard non-local parameter shards")
for gpu_id in range(n_gpus):
    local_shard = shard_tensor(full_params[0], n_gpus, gpu_id)
    full_size = full_params[0].numel()
    print(f"    GPU {gpu_id}: {full_size} elements → {len(local_shard)} elements "
          f"(freed {full_size - len(local_shard)} elements)")

# Memory comparison
print(f"\n--- Memory Comparison per GPU ---")
total_params = sum(p.numel() for p in full_params)
param_bytes = total_params * 4

for strategy, divisor in [("Standard DP", 1), ("FSDP (4 GPUs)", 4), ("FSDP (8 GPUs)", 8)]:
    per_gpu = param_bytes / divisor / 1e6
    print(f"  {strategy:>20}: {per_gpu:.1f}MB parameters/GPU")

print("""
FSDP reduces per-GPU parameter memory by N (number of GPUs).
The trade-off is communication: all-gather before each layer,
reduce-scatter after each layer's backward pass.

With fast interconnects (NVLink at 900 GB/s), this overhead
is small compared to the memory savings.
""")


# ===================================================================
# 6. SCALING EFFICIENCY ANALYSIS
# ===================================================================

print("=" * 60)
print("SCALING EFFICIENCY ANALYSIS")
print("=" * 60)

def compute_throughput(n_gpus, single_gpu_throughput, comm_overhead_frac=0.05):
    """
    Estimate training throughput with N GPUs.

    Args:
        n_gpus: Number of GPUs
        single_gpu_throughput: tokens/second on 1 GPU
        comm_overhead_frac: fraction of compute time spent on communication per GPU
    """
    # Ideal: linear scaling
    ideal = n_gpus * single_gpu_throughput

    # Communication overhead increases with more GPUs
    # Ring all-reduce time is roughly constant, but as a fraction of
    # compute time it depends on the compute-to-communicate ratio
    efficiency = 1 / (1 + comm_overhead_frac * np.log2(max(n_gpus, 1)))
    actual = ideal * efficiency

    return {
        'ideal': ideal,
        'actual': actual,
        'efficiency': efficiency,
        'speedup': actual / single_gpu_throughput,
    }


single_gpu = 1000  # tokens/second baseline

print(f"\nBaseline: {single_gpu} tokens/sec on 1 GPU")
print(f"Assuming 5% communication overhead factor\n")
print(f"{'GPUs':>6} | {'Ideal tok/s':>12} | {'Actual tok/s':>12} | {'Speedup':>8} | {'Efficiency':>10}")
print("-" * 60)

for n_gpus in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
    result = compute_throughput(n_gpus, single_gpu)
    print(f"{n_gpus:>6} | {result['ideal']:>12,.0f} | {result['actual']:>12,.0f} | "
          f"{result['speedup']:>7.1f}x | {result['efficiency']:>9.1%}")

print("""
Even with communication overhead, scaling is near-linear up to
hundreds of GPUs. This is why large-scale training is feasible.

Real-world factors that reduce efficiency:
  - Network bandwidth between machines (slower than NVLink within)
  - Stragglers: slowest GPU determines batch time
  - Pipeline bubbles in pipeline parallelism
  - Memory overhead from FSDP all-gather operations
  - Gradient compression / quantization trade-offs
""")


# ===================================================================
# 7. PRACTICAL CONFIGURATIONS
# ===================================================================

print("=" * 60)
print("PRACTICAL CONFIGURATIONS FOR COMMON MODELS")
print("=" * 60)

configs = [
    {
        'name': 'GPT-2 (124M)',
        'params': 124_000_000,
        'recommended': 'Single GPU (even 8GB is fine)',
        'strategy': 'No distribution needed, simple DDP for speed',
    },
    {
        'name': 'Llama 2 7B',
        'params': 7_000_000_000,
        'recommended': '2-4 GPUs (A100 80GB)',
        'strategy': 'FSDP or DDP (fits in 1 GPU for inference, 2+ for training)',
    },
    {
        'name': 'Llama 2 13B',
        'params': 13_000_000_000,
        'recommended': '4-8 GPUs (A100 80GB)',
        'strategy': 'FSDP (ZeRO-3). DDP won\'t fit on a single GPU with optimizer states.',
    },
    {
        'name': 'Llama 2 70B',
        'params': 70_000_000_000,
        'recommended': '16-64 GPUs (A100 80GB)',
        'strategy': 'FSDP + tensor parallelism within nodes. Pipeline parallelism across nodes.',
    },
    {
        'name': 'Llama 3 405B',
        'params': 405_000_000_000,
        'recommended': '1000+ GPUs',
        'strategy': '3D parallelism: TP=8 within node, PP across nodes, FSDP for remaining.',
    },
]

for config in configs:
    n = config['params']
    training_mem_gb = n * 16 / 1e9  # 16 bytes/param for fp32 Adam
    mixed_mem_gb = n * 16 / 1e9 * 0.7  # Approximate mixed precision savings

    print(f"\n  {config['name']}:")
    print(f"    Parameters:      {n / 1e9:.1f}B")
    print(f"    Training memory: {training_mem_gb:.0f}GB (fp32) / {mixed_mem_gb:.0f}GB (mixed)")
    print(f"    Recommended:     {config['recommended']}")
    print(f"    Strategy:        {config['strategy']}")


# ===================================================================
# 8. THE PYTORCH DDP/FSDP CODE PATTERN
# ===================================================================

print(f"\n{'=' * 60}")
print("PYTORCH DISTRIBUTED CODE PATTERNS")
print("=" * 60)

print("""
--- Data Parallel (DDP) ---

    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    # Initialize process group (one process per GPU)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    # Model on this GPU
    model = MyModel().to(rank)
    model = DDP(model, device_ids=[rank])

    # Dataloader with distributed sampler
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(dataset, sampler=sampler, batch_size=micro_batch)

    # Training loop (identical to single-GPU!)
    for X_batch, y_batch in dataloader:
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()          # DDP automatically all-reduces gradients
        optimizer.step()

    # Launch: torchrun --nproc_per_node=4 train.py


--- FSDP (Fully Sharded Data Parallel) ---

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    dist.init_process_group("nccl")
    rank = dist.get_rank()

    model = MyModel()
    model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,  # ZeRO-3
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
        ),
    )

    # Training loop (same as DDP!)
    for X_batch, y_batch in dataloader:
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()          # FSDP handles gather/shard automatically
        optimizer.step()

    # Launch: torchrun --nproc_per_node=8 train.py


--- DeepSpeed ---

    import deepspeed

    model = MyModel()
    model_engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        config={
            "train_batch_size": 256,
            "gradient_accumulation_steps": 4,
            "fp16": {"enabled": True},
            "zero_optimization": {"stage": 3},
        },
    )

    for X_batch, y_batch in dataloader:
        loss = criterion(model_engine(X_batch), y_batch)
        model_engine.backward(loss)
        model_engine.step()

    # Launch: deepspeed --num_gpus=8 train.py


Key takeaway: The training loop barely changes!
DDP/FSDP/DeepSpeed wrap the model and handle all communication.
You write the same forward-backward-step loop.
""")


# ===================================================================
# Summary
# ===================================================================

print(f"""
{'=' * 60}
DISTRIBUTED TRAINING SUMMARY
{'=' * 60}

Why distribute?
  - Memory: Large models don't fit on one GPU
  - Speed: More GPUs = faster training (near-linear)

Strategies:
  ┌──────────────────┬──────────────────────────────────────────────────┐
  │ Strategy         │ What it does                                     │
  ├──────────────────┼──────────────────────────────────────────────────┤
  │ Data Parallel    │ Same model, different data. Average gradients.   │
  │ (DDP)            │ Simple, fast, but every GPU holds full model.    │
  ├──────────────────┼──────────────────────────────────────────────────┤
  │ FSDP / ZeRO-3   │ Shard params, grads, optimizer across GPUs.      │
  │                  │ Memory = total / N. Gather before compute.       │
  ├──────────────────┼──────────────────────────────────────────────────┤
  │ Tensor Parallel  │ Split individual layers across GPUs.             │
  │                  │ Best within a machine (fast NVLink).             │
  ├──────────────────┼──────────────────────────────────────────────────┤
  │ Pipeline Parallel│ Split model by layer groups. Micro-batch         │
  │                  │ pipelining reduces bubble. Cross-machine.        │
  ├──────────────────┼──────────────────────────────────────────────────┤
  │ 3D Parallelism   │ Combine all three. Used for 70B+ models.        │
  └──────────────────┴──────────────────────────────────────────────────┘

ZeRO stages (progressive sharding):
  ZeRO-0: Standard DP (everything replicated)
  ZeRO-1: Shard optimizer states only
  ZeRO-2: + Shard gradients
  ZeRO-3: + Shard parameters (= FSDP)

Communication:
  Ring all-reduce: O(data_size) per GPU, independent of GPU count
  All-gather (FSDP): Collect full params before each layer
  Reduce-scatter (FSDP): Distribute gradient shards after each layer

Practical advice:
  - Model fits on 1 GPU → DDP for multi-GPU speed
  - Model barely fits → ZeRO-2 / FSDP SHARD_GRAD_OP
  - Model doesn't fit → ZeRO-3 / FSDP FULL_SHARD
  - Very large model → 3D parallelism (TP + PP + FSDP)
  - Always use bf16 mixed precision with distributed training
  - Effective batch = micro_batch * n_gpus * accum_steps

You're done with Module 03: Training at Scale!
You now understand: tokenization, optimizers, LR schedules,
mixed precision, gradient accumulation, and distributed training.
""")
