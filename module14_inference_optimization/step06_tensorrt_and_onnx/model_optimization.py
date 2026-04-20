"""
Model Compilation and Optimization
=====================================

This script demonstrates:
1. Vanilla PyTorch inference (baseline)
2. torch.compile optimization (one-line speedup)
3. ONNX export and ONNX Runtime inference
4. Benchmarking all approaches
5. Profiling kernel fusion and memory savings

Start with torch.compile (easiest). Move to ONNX/TensorRT only if needed.
"""

import torch
import torch.nn.functional as F
import time
import gc
import os
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================
# Configuration
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
print(f"Using device: {DEVICE}")
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")


def clear_memory():
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ============================================================
# Benchmark utilities
# ============================================================

def benchmark_generation(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    num_warmup: int = 3,
    num_runs: int = 10,
    label: str = "",
):
    """Benchmark text generation speed."""
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)

    # Warmup
    for _ in range(num_warmup):
        with torch.no_grad():
            _ = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        if DEVICE == "cuda":
            torch.cuda.synchronize()

    # Timed runs
    times = []
    for _ in range(num_runs):
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        start = time.time()

        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        if DEVICE == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - start
        times.append(elapsed)

    tokens_generated = outputs.shape[1] - input_ids.shape[1]
    avg_time = sum(times) / len(times)
    std_time = (sum((t - avg_time) ** 2 for t in times) / len(times)) ** 0.5
    tokens_per_sec = tokens_generated / avg_time if avg_time > 0 else 0

    return {
        "label": label,
        "avg_time": avg_time,
        "std_time": std_time,
        "tokens_generated": tokens_generated,
        "tokens_per_second": tokens_per_sec,
        "times": times,
    }


def benchmark_forward_pass(
    model,
    input_ids,
    num_warmup: int = 5,
    num_runs: int = 20,
    label: str = "",
):
    """Benchmark a single forward pass (no generation loop)."""
    # Warmup
    for _ in range(num_warmup):
        with torch.no_grad():
            _ = model(input_ids)
        if DEVICE == "cuda":
            torch.cuda.synchronize()

    # Timed runs
    times = []
    for _ in range(num_runs):
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        start = time.time()

        with torch.no_grad():
            _ = model(input_ids)

        if DEVICE == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - start
        times.append(elapsed)

    avg_time = sum(times) / len(times)
    std_time = (sum((t - avg_time) ** 2 for t in times) / len(times)) ** 0.5

    return {
        "label": label,
        "avg_time_ms": avg_time * 1000,
        "std_time_ms": std_time * 1000,
        "times": times,
    }


# ============================================================
# ONNX Export and Runtime
# ============================================================

def export_to_onnx(model, tokenizer, onnx_path: str = "model.onnx"):
    """Export a PyTorch model to ONNX format."""
    print(f"\n  Exporting model to ONNX format: {onnx_path}")

    # Create dummy input
    dummy_input = tokenizer("Hello world", return_tensors="pt").input_ids.to(DEVICE)

    # Export
    try:
        torch.onnx.export(
            model,
            (dummy_input,),
            onnx_path,
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "logits": {0: "batch", 1: "sequence"},
            },
            opset_version=14,
            do_constant_folding=True,
        )
        file_size = os.path.getsize(onnx_path) / 1e6
        print(f"  ONNX export successful! Size: {file_size:.1f} MB")
        return True
    except Exception as e:
        print(f"  ONNX export failed: {e}")
        return False


def benchmark_onnx(onnx_path: str, tokenizer, prompt: str, num_runs: int = 20):
    """Benchmark ONNX Runtime inference."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("  onnxruntime not installed. Install: pip install onnxruntime-gpu")
        return None

    # Create session
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if DEVICE == "cuda" else ["CPUExecutionProvider"]
    print(f"  ONNX Runtime providers: {providers}")

    session = ort.InferenceSession(onnx_path, providers=providers)

    # Prepare input
    input_ids = tokenizer(prompt, return_tensors="np").input_ids

    # Warmup
    for _ in range(5):
        _ = session.run(None, {"input_ids": input_ids})

    # Benchmark
    times = []
    for _ in range(num_runs):
        start = time.time()
        _ = session.run(None, {"input_ids": input_ids})
        elapsed = time.time() - start
        times.append(elapsed)

    avg_time = sum(times) / len(times)
    return {
        "label": "ONNX Runtime",
        "avg_time_ms": avg_time * 1000,
        "std_time_ms": ((sum((t - avg_time)**2 for t in times) / len(times)) ** 0.5) * 1000,
    }


# ============================================================
# Main execution
# ============================================================
if __name__ == "__main__":
    print("=" * 65)
    print("  MODEL COMPILATION AND OPTIMIZATION")
    print("=" * 65)

    # Explain compilation
    print("""
  Model compilation transforms interpreted PyTorch execution into
  optimized GPU code. Three approaches:

  1. torch.compile  -- One line, 1.3-2x speedup
  2. ONNX Runtime   -- Portable, 1.5-2.5x speedup
  3. TensorRT       -- NVIDIA-specific, 2-5x speedup (not demo'd here)
    """)

    # Load model
    MODEL_NAME = "gpt2"
    print(f"  Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=DTYPE,
        device_map=DEVICE,
    )
    model.requires_grad_(False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ============================================================
    # Part 1: Forward Pass Benchmarks
    # ============================================================
    print("\n" + "=" * 65)
    print("  PART 1: FORWARD PASS BENCHMARKS")
    print("=" * 65)

    prompt = "The quick brown fox jumps over the lazy dog and then"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)
    print(f"  Input: '{prompt}' ({input_ids.shape[1]} tokens)")

    # Baseline: vanilla PyTorch
    print("\n  [1/3] Benchmarking vanilla PyTorch...")
    baseline_result = benchmark_forward_pass(model, input_ids, label="Vanilla PyTorch")
    print(f"  Vanilla PyTorch: {baseline_result['avg_time_ms']:.2f} +/- {baseline_result['std_time_ms']:.2f} ms")

    # torch.compile
    print("\n  [2/3] Compiling with torch.compile...")
    compiled_model = None
    compile_result = None
    try:
        compile_start = time.time()
        compiled_model = torch.compile(model, mode="reduce-overhead")
        compile_time = time.time() - compile_start
        print(f"  Compilation setup time: {compile_time:.2f}s")

        # First run triggers actual compilation
        print("  Running first inference (triggers compilation)...")
        first_start = time.time()
        with torch.no_grad():
            _ = compiled_model(input_ids)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        first_run = time.time() - first_start
        print(f"  First run (includes compilation): {first_run:.2f}s")

        compile_result = benchmark_forward_pass(compiled_model, input_ids, label="torch.compile")
        print(f"  torch.compile: {compile_result['avg_time_ms']:.2f} +/- {compile_result['std_time_ms']:.2f} ms")
    except Exception as e:
        print(f"  torch.compile failed: {e}")
        print("  This can happen with some model architectures or PyTorch versions.")

    # ONNX export and benchmark
    print("\n  [3/3] Exporting to ONNX...")
    onnx_path = "/tmp/gpt2_model.onnx"
    onnx_success = export_to_onnx(model, tokenizer, onnx_path)
    onnx_result = None
    if onnx_success:
        print("  Benchmarking ONNX Runtime...")
        onnx_result = benchmark_onnx(onnx_path, tokenizer, prompt)
        if onnx_result:
            print(f"  ONNX Runtime: {onnx_result['avg_time_ms']:.2f} +/- {onnx_result['std_time_ms']:.2f} ms")

    # Results table
    print(f"\n  {'='*55}")
    print(f"  FORWARD PASS RESULTS (lower is better)")
    print(f"  {'='*55}")
    print(f"  {'Method':<25} {'Time (ms)':>12} {'Speedup':>10}")
    print(f"  {'-'*25} {'-'*12} {'-'*10}")

    baseline_ms = baseline_result["avg_time_ms"]
    print(f"  {'Vanilla PyTorch':<25} {baseline_ms:>12.2f} {'1.00x':>10}")

    if compile_result:
        compile_ms = compile_result["avg_time_ms"]
        speedup = baseline_ms / compile_ms if compile_ms > 0 else 0
        print(f"  {'torch.compile':<25} {compile_ms:>12.2f} {speedup:>9.2f}x")

    if onnx_result:
        onnx_ms = onnx_result["avg_time_ms"]
        speedup = baseline_ms / onnx_ms if onnx_ms > 0 else 0
        print(f"  {'ONNX Runtime':<25} {onnx_ms:>12.2f} {speedup:>9.2f}x")

    # ============================================================
    # Part 2: Generation Benchmarks
    # ============================================================
    print(f"\n{'='*65}")
    print("  PART 2: TEXT GENERATION BENCHMARKS")
    print(f"{'='*65}")

    gen_prompt = "Once upon a time in a land far away"
    max_tokens = 50

    print(f"  Prompt: '{gen_prompt}'")
    print(f"  Max new tokens: {max_tokens}")

    # Vanilla generation
    print("\n  Benchmarking vanilla generation...")
    gen_baseline = benchmark_generation(
        model, tokenizer, gen_prompt, max_tokens, num_warmup=2, num_runs=5,
        label="Vanilla",
    )
    print(f"  Vanilla: {gen_baseline['tokens_per_second']:.1f} tok/s "
          f"({gen_baseline['avg_time']:.3f}s)")

    # Compiled generation
    if compiled_model:
        print("  Benchmarking compiled generation...")
        gen_compiled = benchmark_generation(
            compiled_model, tokenizer, gen_prompt, max_tokens, num_warmup=2, num_runs=5,
            label="Compiled",
        )
        print(f"  Compiled: {gen_compiled['tokens_per_second']:.1f} tok/s "
              f"({gen_compiled['avg_time']:.3f}s)")

        speedup = gen_compiled['tokens_per_second'] / gen_baseline['tokens_per_second'] if gen_baseline['tokens_per_second'] > 0 else 0
        print(f"  Generation speedup: {speedup:.2f}x")

    # ============================================================
    # Part 3: Sequence Length Scaling
    # ============================================================
    print(f"\n{'='*65}")
    print("  PART 3: SCALING WITH SEQUENCE LENGTH")
    print(f"{'='*65}")

    print(f"\n  {'Seq Len':>8} {'Vanilla (ms)':>13} {'Compiled (ms)':>14} {'Speedup':>10}")
    print(f"  {'-'*8} {'-'*13} {'-'*14} {'-'*10}")

    for seq_len in [32, 64, 128, 256, 512]:
        # Create input of specific length
        test_ids = torch.randint(0, tokenizer.vocab_size, (1, seq_len), device=DEVICE)

        # Vanilla
        vanilla_res = benchmark_forward_pass(model, test_ids, num_warmup=3, num_runs=10)

        # Compiled
        if compiled_model:
            try:
                compiled_res = benchmark_forward_pass(compiled_model, test_ids, num_warmup=3, num_runs=10)
                sp = vanilla_res["avg_time_ms"] / compiled_res["avg_time_ms"] if compiled_res["avg_time_ms"] > 0 else 0
                print(f"  {seq_len:>8} {vanilla_res['avg_time_ms']:>13.2f} "
                      f"{compiled_res['avg_time_ms']:>14.2f} {sp:>9.2f}x")
            except Exception:
                print(f"  {seq_len:>8} {vanilla_res['avg_time_ms']:>13.2f} {'error':>14} {'---':>10}")
        else:
            print(f"  {seq_len:>8} {vanilla_res['avg_time_ms']:>13.2f} {'N/A':>14} {'---':>10}")

    # Clean up
    del model
    if compiled_model:
        del compiled_model
    clear_memory()

    # Summary
    print(f"\n{'='*65}")
    print("  KEY INSIGHTS")
    print(f"{'='*65}")
    print("""
  1. torch.compile: one line, 1.3-2x speedup, always try this first
  2. ONNX Runtime: portable, good for deployment across platforms
  3. TensorRT: maximum NVIDIA performance (not demo'd -- complex setup)
  4. Compilation helps MORE with longer sequences (more fusion opportunity)
  5. First compiled run is slow (JIT compilation), subsequent runs are fast
  6. Forward pass speedup may not directly translate to generation speedup
     (generation is memory-bound, compilation helps compute-bound parts)
  7. Combine with quantization for maximum speedup
  8. Recommendation: torch.compile -> measure -> if not enough, try ONNX
     -> if still not enough, invest in TensorRT
    """)
