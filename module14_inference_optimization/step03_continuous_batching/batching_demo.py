"""
Continuous Batching Simulation
================================

This script demonstrates:
1. Static batching (wait for all to finish)
2. Continuous batching (requests enter/exit dynamically)
3. Measuring throughput, latency, and GPU utilization
4. Visualizing the scheduling timeline

No actual model is needed -- we simulate the timing behavior
to clearly show why continuous batching is better.
"""

import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List

# ============================================================
# Configuration
# ============================================================
random.seed(42)

# Simulation parameters
NUM_REQUESTS = 30       # Total requests to process
MAX_BATCH_SIZE = 8      # Maximum concurrent requests
TIME_PER_TOKEN = 10     # ms per token generation step (simulated)
PREFILL_COST = 5        # Extra cost multiplier for prefill step


@dataclass
class Request:
    """A single inference request."""
    id: int
    prompt_length: int      # Number of tokens in the prompt
    generation_length: int  # Number of tokens to generate
    arrival_time: int = 0   # When the request arrived (ms)
    start_time: int = -1    # When processing started
    end_time: int = -1      # When processing finished
    tokens_generated: int = 0

    @property
    def total_latency(self) -> int:
        """Total time from arrival to completion."""
        return self.end_time - self.arrival_time if self.end_time >= 0 else -1

    @property
    def processing_time(self) -> int:
        """Actual processing time (excluding queue wait)."""
        return self.end_time - self.start_time if self.end_time >= 0 else -1

    @property
    def queue_time(self) -> int:
        """Time spent waiting in queue."""
        return self.start_time - self.arrival_time if self.start_time >= 0 else -1

    def is_done(self) -> bool:
        return self.tokens_generated >= self.generation_length


def generate_requests(n: int) -> List[Request]:
    """Generate a workload of requests with varying lengths."""
    requests = []
    arrival_time = 0

    for i in range(n):
        # Mix of short, medium, and long requests
        request_type = random.choice(["short", "medium", "long", "very_long"])
        if request_type == "short":
            gen_len = random.randint(5, 20)
            prompt_len = random.randint(10, 50)
        elif request_type == "medium":
            gen_len = random.randint(30, 80)
            prompt_len = random.randint(20, 100)
        elif request_type == "long":
            gen_len = random.randint(100, 200)
            prompt_len = random.randint(50, 200)
        else:
            gen_len = random.randint(200, 400)
            prompt_len = random.randint(100, 300)

        requests.append(Request(
            id=i,
            prompt_length=prompt_len,
            generation_length=gen_len,
            arrival_time=arrival_time,
        ))

        # Requests arrive with some time gap
        arrival_time += random.randint(0, 50)

    return requests


# ============================================================
# Static Batching Simulation
# ============================================================

def simulate_static_batching(requests: List[Request], batch_size: int) -> dict:
    """
    Simulate static batching.

    Process requests in fixed batches. Wait for ALL requests in a
    batch to finish before starting the next batch.
    """
    # Reset request state
    for r in requests:
        r.start_time = -1
        r.end_time = -1
        r.tokens_generated = 0

    queue = deque(requests.copy())
    current_time = 0
    total_tokens = 0
    completed = []
    timeline = []  # For visualization

    while queue or len(completed) < len(requests):
        # Form a batch from the queue
        batch = []
        while queue and len(batch) < batch_size:
            req = queue.popleft()
            req.start_time = max(current_time, req.arrival_time)
            batch.append(req)

        if not batch:
            break

        # Process the batch: run until ALL requests in the batch finish
        batch_start = max(current_time, max(r.arrival_time for r in batch))
        max_gen_length = max(r.generation_length for r in batch)

        for step in range(max_gen_length):
            for req in batch:
                if not req.is_done():
                    req.tokens_generated += 1
                    total_tokens += 1

            timeline.append({
                "time": batch_start + step * TIME_PER_TOKEN,
                "active": sum(1 for r in batch if not r.is_done()),
                "total_slots": len(batch),
            })

        # All done -- record completion
        batch_end = batch_start + max_gen_length * TIME_PER_TOKEN
        for req in batch:
            req.end_time = batch_start + req.generation_length * TIME_PER_TOKEN
            # But they all WAIT until the longest finishes
            req.end_time = batch_end  # This is the static batching penalty!
            completed.append(req)

        current_time = batch_end

    # Compute statistics
    latencies = [r.total_latency for r in completed]
    processing_times = [r.processing_time for r in completed]

    return {
        "strategy": "Static Batching",
        "total_time": current_time,
        "total_tokens": total_tokens,
        "throughput_tps": total_tokens / (current_time / 1000) if current_time > 0 else 0,
        "avg_latency": sum(latencies) / len(latencies) if latencies else 0,
        "p50_latency": sorted(latencies)[len(latencies) // 2] if latencies else 0,
        "p99_latency": sorted(latencies)[int(len(latencies) * 0.99)] if latencies else 0,
        "max_latency": max(latencies) if latencies else 0,
        "avg_processing": sum(processing_times) / len(processing_times) if processing_times else 0,
        "completed": len(completed),
        "timeline": timeline,
    }


# ============================================================
# Continuous Batching Simulation
# ============================================================

def simulate_continuous_batching(requests: List[Request], batch_size: int) -> dict:
    """
    Simulate continuous batching.

    At each generation step:
    1. Remove completed requests from the batch
    2. Add new requests from the queue to fill empty slots
    3. Generate one token for all active requests
    """
    # Reset request state
    for r in requests:
        r.start_time = -1
        r.end_time = -1
        r.tokens_generated = 0

    queue = deque(sorted(requests.copy(), key=lambda r: r.arrival_time))
    active_batch = []
    current_time = 0
    total_tokens = 0
    completed = []
    timeline = []

    while queue or active_batch:
        # Step 1: Remove completed requests
        still_active = []
        for req in active_batch:
            if req.is_done():
                req.end_time = current_time
                completed.append(req)
            else:
                still_active.append(req)
        active_batch = still_active

        # Step 2: Add new requests from queue
        while len(active_batch) < batch_size and queue:
            # Only add if the request has arrived
            if queue[0].arrival_time <= current_time:
                new_req = queue.popleft()
                new_req.start_time = current_time
                active_batch.append(new_req)
            else:
                break

        if not active_batch:
            if queue:
                # Jump to next request's arrival time
                current_time = queue[0].arrival_time
                continue
            else:
                break

        # Step 3: Generate one token for all active requests
        for req in active_batch:
            req.tokens_generated += 1
            total_tokens += 1

        timeline.append({
            "time": current_time,
            "active": len(active_batch),
            "total_slots": batch_size,
        })

        current_time += TIME_PER_TOKEN

    # Handle any remaining active requests
    for req in active_batch:
        if req.is_done():
            req.end_time = current_time
            completed.append(req)

    # Compute statistics
    latencies = [r.total_latency for r in completed if r.total_latency >= 0]
    processing_times = [r.processing_time for r in completed if r.processing_time >= 0]

    return {
        "strategy": "Continuous Batching",
        "total_time": current_time,
        "total_tokens": total_tokens,
        "throughput_tps": total_tokens / (current_time / 1000) if current_time > 0 else 0,
        "avg_latency": sum(latencies) / len(latencies) if latencies else 0,
        "p50_latency": sorted(latencies)[len(latencies) // 2] if latencies else 0,
        "p99_latency": sorted(latencies)[int(len(latencies) * 0.99)] if latencies else 0,
        "max_latency": max(latencies) if latencies else 0,
        "avg_processing": sum(processing_times) / len(processing_times) if processing_times else 0,
        "completed": len(completed),
        "timeline": timeline,
    }


# ============================================================
# Visualization
# ============================================================

def print_comparison(static_result: dict, continuous_result: dict):
    """Print side-by-side comparison of batching strategies."""
    print(f"\n{'='*65}")
    print(f"  BATCHING STRATEGY COMPARISON")
    print(f"{'='*65}")
    print(f"\n  {'Metric':<25} {'Static':>15} {'Continuous':>15} {'Improvement':>12}")
    print(f"  {'-'*25} {'-'*15} {'-'*15} {'-'*12}")

    metrics = [
        ("Total Time (ms)", "total_time"),
        ("Throughput (tok/s)", "throughput_tps"),
        ("Avg Latency (ms)", "avg_latency"),
        ("P50 Latency (ms)", "p50_latency"),
        ("P99 Latency (ms)", "p99_latency"),
        ("Max Latency (ms)", "max_latency"),
        ("Completed Requests", "completed"),
    ]

    for label, key in metrics:
        s_val = static_result[key]
        c_val = continuous_result[key]

        # Calculate improvement
        if key in ("throughput_tps", "completed"):
            # Higher is better
            if s_val > 0:
                improvement = f"+{(c_val / s_val - 1) * 100:.0f}%"
            else:
                improvement = "N/A"
        else:
            # Lower is better
            if s_val > 0:
                improvement = f"-{(1 - c_val / s_val) * 100:.0f}%"
            else:
                improvement = "N/A"

        if isinstance(s_val, float):
            print(f"  {label:<25} {s_val:>15.1f} {c_val:>15.1f} {improvement:>12}")
        else:
            print(f"  {label:<25} {s_val:>15} {c_val:>15} {improvement:>12}")


def print_utilization_timeline(result: dict, label: str, window: int = 20):
    """Print a text-based timeline showing GPU utilization."""
    timeline = result["timeline"]
    if not timeline:
        return

    print(f"\n  {label} -- GPU Utilization Timeline (first {window} steps):")
    print(f"  {'Step':>6} {'Active':>7} {'Slots':>7} {'Utilization':>12}  Bar")
    print(f"  {'-'*6} {'-'*7} {'-'*7} {'-'*12}  {'-'*30}")

    for i, entry in enumerate(timeline[:window]):
        active = entry["active"]
        slots = entry["total_slots"]
        util = active / slots * 100 if slots > 0 else 0
        bar_len = int(util / 100 * 30)
        bar = "#" * bar_len + "." * (30 - bar_len)
        print(f"  {i:>6} {active:>7} {slots:>7} {util:>11.0f}%  [{bar}]")


def print_request_details(requests: List[Request], label: str, n: int = 10):
    """Print per-request timing details."""
    print(f"\n  {label} -- Per-Request Details (first {n}):")
    print(f"  {'ID':>4} {'Gen Len':>8} {'Queue (ms)':>11} {'Process (ms)':>13} {'Latency (ms)':>13}")
    print(f"  {'-'*4} {'-'*8} {'-'*11} {'-'*13} {'-'*13}")

    for req in sorted(requests, key=lambda r: r.id)[:n]:
        print(
            f"  {req.id:>4} {req.generation_length:>8} "
            f"{req.queue_time:>11} {req.processing_time:>13} {req.total_latency:>13}"
        )


# ============================================================
# Main execution
# ============================================================
if __name__ == "__main__":
    print("=" * 65)
    print("  CONTINUOUS BATCHING SIMULATION")
    print("=" * 65)

    # Explain the concept
    print("""
  Static Batching:
    - Form a batch of requests
    - Process until ALL complete (wait for the longest)
    - Only THEN start the next batch
    - Problem: short requests wait for long ones

  Continuous Batching:
    - At each step: remove finished, add new from queue
    - Short requests finish and leave immediately
    - New requests join without waiting for batch completion
    - Result: better throughput AND better latency
    """)

    # Generate workload
    print(f"  Generating {NUM_REQUESTS} requests...")
    requests = generate_requests(NUM_REQUESTS)

    print(f"\n  Request length distribution:")
    gen_lengths = [r.generation_length for r in requests]
    print(f"    Min: {min(gen_lengths)}, Max: {max(gen_lengths)}, "
          f"Avg: {sum(gen_lengths)/len(gen_lengths):.0f}")

    short = sum(1 for r in requests if r.generation_length <= 30)
    medium = sum(1 for r in requests if 30 < r.generation_length <= 100)
    long_req = sum(1 for r in requests if r.generation_length > 100)
    print(f"    Short (<=30): {short}, Medium (31-100): {medium}, Long (>100): {long_req}")

    # Run simulations
    print(f"\n  Simulating with batch_size={MAX_BATCH_SIZE}...")

    static_result = simulate_static_batching(
        [Request(r.id, r.prompt_length, r.generation_length, r.arrival_time) for r in requests],
        MAX_BATCH_SIZE,
    )

    continuous_result = simulate_continuous_batching(
        [Request(r.id, r.prompt_length, r.generation_length, r.arrival_time) for r in requests],
        MAX_BATCH_SIZE,
    )

    # Print results
    print_comparison(static_result, continuous_result)
    print_utilization_timeline(static_result, "Static Batching")
    print_utilization_timeline(continuous_result, "Continuous Batching")

    # Batch size comparison
    print(f"\n{'='*65}")
    print(f"  BATCH SIZE COMPARISON")
    print(f"{'='*65}")
    print(f"\n  {'Batch Size':>11} {'Static (tok/s)':>15} {'Continuous (tok/s)':>19} {'Improvement':>12}")
    print(f"  {'-'*11} {'-'*15} {'-'*19} {'-'*12}")

    for bs in [1, 2, 4, 8, 16, 32]:
        s = simulate_static_batching(
            [Request(r.id, r.prompt_length, r.generation_length, r.arrival_time) for r in requests],
            bs,
        )
        c = simulate_continuous_batching(
            [Request(r.id, r.prompt_length, r.generation_length, r.arrival_time) for r in requests],
            bs,
        )
        improvement = (c["throughput_tps"] / s["throughput_tps"] - 1) * 100 if s["throughput_tps"] > 0 else 0
        print(f"  {bs:>11} {s['throughput_tps']:>15.1f} {c['throughput_tps']:>19.1f} {improvement:>11.0f}%")

    # Summary
    print(f"\n{'='*65}")
    print("  KEY INSIGHTS")
    print(f"{'='*65}")
    print("""
  1. Static batching wastes GPU time on finished requests
  2. Continuous batching allows requests to enter/exit dynamically
  3. Throughput improvement: typically 2-4x
  4. Latency improvement: short requests complete much faster
  5. Benefit is largest when request lengths vary widely
  6. This is THE scheduling strategy for production LLM serving
  7. Used by vLLM, TGI, TensorRT-LLM, and all major frameworks
  8. Combines with PagedAttention for memory-efficient KV cache management
    """)
