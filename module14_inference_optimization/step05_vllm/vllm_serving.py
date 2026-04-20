"""
vLLM Serving Demo -- High-Throughput LLM Inference
=====================================================

This script demonstrates:
1. Serving a model with vLLM (if installed)
2. Streaming generation with HuggingFace (fallback)
3. OpenAI-compatible API usage
4. Throughput benchmarking with concurrent requests
5. Comparison of serving approaches

vLLM uses PagedAttention for memory-efficient KV cache management
and continuous batching for optimal request scheduling.
"""

import time
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Generator

# ============================================================
# Check available backends
# ============================================================
VLLM_AVAILABLE = False
HF_AVAILABLE = False

try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
    print("vLLM is available!")
except ImportError:
    print("vLLM not installed. Install with: pip install vllm")

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
    from threading import Thread
    HF_AVAILABLE = True
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"HuggingFace available (device: {DEVICE})")
except ImportError:
    print("HuggingFace transformers not available.")


# ============================================================
# vLLM Serving
# ============================================================

def serve_with_vllm(model_name: str = "gpt2"):
    """
    Demonstrate vLLM serving capabilities.

    vLLM provides:
    - PagedAttention for memory-efficient KV cache
    - Continuous batching for concurrent requests
    - OpenAI-compatible API
    """
    print("\n" + "=" * 60)
    print("  vLLM SERVING DEMO")
    print("=" * 60)

    # Initialize vLLM engine
    print(f"\n  Loading model '{model_name}' with vLLM...")
    llm = LLM(
        model=model_name,
        dtype="auto",
        gpu_memory_utilization=0.8,  # Use 80% of GPU memory for KV cache
    )

    # Sampling parameters
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=100,
    )

    # Single request
    print("\n  --- Single Request ---")
    prompts = ["The future of artificial intelligence is"]
    start = time.time()
    outputs = llm.generate(prompts, sampling_params)
    single_time = time.time() - start

    for output in outputs:
        print(f"  Prompt: {output.prompt[:50]}...")
        print(f"  Output: {output.outputs[0].text[:100]}...")
        print(f"  Tokens: {len(output.outputs[0].token_ids)}")
        print(f"  Time: {single_time:.3f}s")

    # Batch request (demonstrates continuous batching benefit)
    print("\n  --- Batch Request (8 concurrent) ---")
    batch_prompts = [
        "Explain quantum computing in simple terms:",
        "Write a recipe for chocolate cake:",
        "What causes earthquakes?",
        "Describe the water cycle:",
        "How does a computer processor work?",
        "What is the theory of relativity?",
        "Explain how vaccines work:",
        "Describe the process of photosynthesis:",
    ]

    start = time.time()
    batch_outputs = llm.generate(batch_prompts, sampling_params)
    batch_time = time.time() - start

    total_tokens = sum(len(o.outputs[0].token_ids) for o in batch_outputs)
    throughput = total_tokens / batch_time

    print(f"  Requests: {len(batch_prompts)}")
    print(f"  Total tokens: {total_tokens}")
    print(f"  Total time: {batch_time:.3f}s")
    print(f"  Throughput: {throughput:.1f} tokens/s")
    print(f"  Avg tokens/request: {total_tokens / len(batch_prompts):.0f}")

    # Throughput scaling test
    print("\n  --- Throughput Scaling ---")
    print(f"  {'Batch Size':>11} {'Time (s)':>10} {'Tokens':>8} {'Tok/s':>10}")
    print(f"  {'-'*11} {'-'*10} {'-'*8} {'-'*10}")

    for batch_size in [1, 2, 4, 8]:
        prompts = batch_prompts[:batch_size]
        start = time.time()
        outputs = llm.generate(prompts, sampling_params)
        elapsed = time.time() - start
        tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        tps = tokens / elapsed if elapsed > 0 else 0
        print(f"  {batch_size:>11} {elapsed:>10.3f} {tokens:>8} {tps:>10.1f}")

    return llm


# ============================================================
# HuggingFace Streaming (fallback)
# ============================================================

def serve_with_hf(model_name: str = "gpt2"):
    """
    Demonstrate HuggingFace streaming generation as a fallback.

    This is simpler but less efficient than vLLM for concurrent requests.
    """
    print("\n" + "=" * 60)
    print("  HUGGINGFACE STREAMING DEMO (vLLM fallback)")
    print("=" * 60)

    print(f"\n  Loading model '{model_name}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map=DEVICE,
    )
    model.requires_grad_(False)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Single request with streaming
    print("\n  --- Streaming Generation ---")
    prompt = "The future of artificial intelligence is"
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    generation_kwargs = {
        **inputs,
        "max_new_tokens": 100,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "streamer": streamer,
    }

    print(f"  Prompt: '{prompt}'")
    print(f"  Streaming output: ", end="", flush=True)

    # Generate in a separate thread (streaming requires this)
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    start = time.time()
    thread.start()

    tokens_streamed = 0
    first_token_time = None
    for text in streamer:
        if first_token_time is None and text:
            first_token_time = time.time() - start
        print(text, end="", flush=True)
        tokens_streamed += 1

    thread.join()
    total_time = time.time() - start
    print()
    print(f"\n  Time to first token: {first_token_time*1000:.0f}ms" if first_token_time else "")
    print(f"  Total time: {total_time:.3f}s")
    print(f"  Tokens: {tokens_streamed}")

    # Sequential batch (HF processes one at a time)
    print("\n  --- Sequential Batch (HF processes one-by-one) ---")
    batch_prompts = [
        "Explain quantum computing:",
        "Write a recipe for cake:",
        "What causes earthquakes?",
        "Describe the water cycle:",
    ]

    start = time.time()
    total_tokens = 0
    for p in batch_prompts:
        inp = tokenizer(p, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=80,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id,
            )
        total_tokens += out.shape[1] - inp["input_ids"].shape[1]
    batch_time = time.time() - start
    throughput = total_tokens / batch_time

    print(f"  Requests: {len(batch_prompts)}")
    print(f"  Total tokens: {total_tokens}")
    print(f"  Total time: {batch_time:.3f}s")
    print(f"  Throughput: {throughput:.1f} tokens/s (sequential, no batching)")

    # With actual batching
    print("\n  --- Batched Generation (same batch, padded) ---")
    tokenizer.padding_side = "left"
    inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(DEVICE)

    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id,
        )
    batch_time = time.time() - start
    total_tokens = sum(
        (outputs[i] != tokenizer.pad_token_id).sum().item() - (inputs["input_ids"][i] != tokenizer.pad_token_id).sum().item()
        for i in range(len(batch_prompts))
    )
    throughput = total_tokens / batch_time

    print(f"  Requests: {len(batch_prompts)}")
    print(f"  Total tokens: {total_tokens}")
    print(f"  Total time: {batch_time:.3f}s")
    print(f"  Throughput: {throughput:.1f} tokens/s (static batching)")
    print(f"\n  Note: This is STATIC batching -- all requests finish together.")
    print(f"  vLLM's continuous batching would be 2-4x more efficient here.")

    return model, tokenizer


# ============================================================
# Educational content about PagedAttention
# ============================================================

def explain_paged_attention():
    """Print educational content about PagedAttention."""
    print("=" * 60)
    print("  PagedAttention -- How vLLM Manages Memory")
    print("=" * 60)
    print("""
  The Problem (without PagedAttention):
    Each request pre-allocates KV cache for max_seq_length.
    Request generates 50 tokens but allocated for 2048.
    -> 97.5% of allocated memory is WASTED.
    -> Only 2-3 concurrent requests fit on GPU.

  The Solution (PagedAttention):
    Divide KV cache into fixed-size PAGES (e.g., 16 tokens each).
    Allocate pages on-demand as tokens are generated.
    Pages can be anywhere in GPU memory (non-contiguous).

    Request 1 at 50 tokens:  4 pages allocated (4 * 16 = 64 slots)
    Request 2 at 200 tokens: 13 pages allocated
    Request 3 at 10 tokens:  1 page allocated

    Total: 18 pages vs 3 * 128 = 384 pages (pre-allocated)
    Memory savings: 95%!

  Additional benefits:
    - No fragmentation (any free page works)
    - Page sharing (common prompts share pages)
    - Copy-on-write (fork requests efficiently)
    - Near 100% memory utilization

  Analogy:
    Without PagedAttention = booking entire hotel floors
    With PagedAttention = booking individual rooms
    Same hotel, 10x more guests!
    """)


def explain_vllm_api():
    """Show the vLLM API and OpenAI compatibility."""
    print("\n" + "=" * 60)
    print("  vLLM API -- OpenAI Compatible")
    print("=" * 60)
    print("""
  Starting vLLM server:
    python -m vllm.entrypoints.openai.api_server \\
        --model meta-llama/Llama-3-8B \\
        --dtype float16 \\
        --max-model-len 4096 \\
        --gpu-memory-utilization 0.9

  Using the API (identical to OpenAI):
    import openai
    client = openai.OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="not-needed",
    )

    response = client.chat.completions.create(
        model="meta-llama/Llama-3-8B",
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "What is 2+2?"},
        ],
        temperature=0.7,
        max_tokens=100,
        stream=True,  # Streaming supported!
    )

    for chunk in response:
        print(chunk.choices[0].delta.content, end="")

  Key: Same code works with OpenAI API and vLLM!
  Just change base_url to switch between them.
    """)


def simulate_throughput_comparison():
    """Simulate throughput comparison between serving strategies."""
    print("\n" + "=" * 60)
    print("  THROUGHPUT COMPARISON (Simulated)")
    print("=" * 60)

    # Simulated throughput numbers based on published benchmarks
    strategies = {
        "HF generate()": {"1": 30, "4": 30, "16": 30, "64": 30},
        "HF + batching": {"1": 30, "4": 80, "16": 100, "64": 110},
        "vLLM": {"1": 35, "4": 100, "16": 250, "64": 400},
    }

    print(f"\n  {'Strategy':<20}", end="")
    for users in ["1", "4", "16", "64"]:
        print(f" {users+' user':>10}", end="")
    print()
    print(f"  {'-'*20}", end="")
    for _ in range(4):
        print(f" {'-'*10}", end="")
    print()

    for strategy, throughputs in strategies.items():
        print(f"  {strategy:<20}", end="")
        for users in ["1", "4", "16", "64"]:
            val = throughputs[users]
            print(f" {val:>8} t/s", end="")
        print()

    print("""
  Key observations:
  1. HF generate() doesn't scale with users (processes sequentially)
  2. HF + batching helps but is limited by static batching waste
  3. vLLM scales almost linearly due to continuous batching + PagedAttention
  4. At 64 users: vLLM is ~13x faster than HF generate()

  Note: Actual numbers depend on model size, GPU, and request patterns.
  These are representative ratios from published benchmarks.
    """)


# ============================================================
# Main execution
# ============================================================
if __name__ == "__main__":
    # Educational content
    explain_paged_attention()
    explain_vllm_api()
    simulate_throughput_comparison()

    # Real demo
    if VLLM_AVAILABLE:
        llm = serve_with_vllm("gpt2")
    elif HF_AVAILABLE:
        model, tokenizer = serve_with_hf("gpt2")
    else:
        print("\nNo model backend available. Review the educational content above.")

    # Summary
    print("\n" + "=" * 60)
    print("  KEY INSIGHTS")
    print("=" * 60)
    print("""
  1. vLLM is the industry standard for LLM serving
  2. PagedAttention eliminates KV cache memory waste (50% -> ~5%)
  3. Continuous batching maximizes GPU utilization
  4. OpenAI-compatible API = easy migration
  5. Throughput scales nearly linearly with concurrent users
  6. At high concurrency, vLLM is 5-10x faster than HF generate()
  7. Additional features: prefix caching, LoRA serving, speculative decoding
  8. For production serving with multiple users, always use vLLM
  9. For local development/testing, Ollama is simpler
    """)
