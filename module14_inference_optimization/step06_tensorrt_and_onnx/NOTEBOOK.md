# Step 06: TensorRT, ONNX, and torch.compile — Model Compilation

## Prerequisites
- Understanding of neural network inference
- Familiarity with PyTorch model execution
- Basic understanding of compiler concepts (optional)
- Understanding of GPU compute kernels (helpful but not required)

## The Big Idea

When you run a PyTorch model normally, Python interprets the computation graph at runtime, dispatching one operation at a time to the GPU. Each operation (matrix multiply, activation, normalization) is a separate GPU kernel launch, with overhead for each. Model compilation analyzes the full computation graph and produces optimized code that fuses operations together, eliminates redundant computation, and generates specialized GPU kernels tuned for your specific hardware.

Three major approaches exist. ONNX (Open Neural Network Exchange) is a portable model format that lets you export a model from any framework and run it with optimized runtimes like ONNX Runtime. TensorRT is NVIDIA's inference optimizer that aggressively optimizes models for NVIDIA GPUs through kernel fusion, precision calibration, and memory planning. torch.compile (introduced in PyTorch 2.0) brings compilation directly into PyTorch with a single line of code, making it the easiest optimization to apply.

The speedups from compilation vary significantly: torch.compile typically gives 1.3-2x speedup with no code changes, ONNX Runtime gives 1.5-2.5x, and TensorRT can achieve 2-5x on NVIDIA hardware. The tradeoff is complexity: torch.compile is one line, ONNX export requires some care, and TensorRT requires significant setup. For most use cases, starting with torch.compile and moving to more aggressive optimization only if needed is the recommended approach.

## Key Concepts

### 1. Why Compilation Helps

```
Standard PyTorch execution:
  Python interpreter -> Operation 1 -> GPU kernel 1
  Python interpreter -> Operation 2 -> GPU kernel 2
  Python interpreter -> Operation 3 -> GPU kernel 3
  ...

  Problems:
  - Python overhead between each operation
  - Each kernel launch has ~10us overhead
  - Operations that could be combined are separate
  - Generic kernels, not tuned for your specific shapes

Compiled execution:
  Compiled code -> Fused GPU kernel (ops 1+2+3 combined)

  Benefits:
  - No Python overhead during execution
  - Fewer kernel launches (fused operations)
  - Specialized kernels for your exact tensor shapes
  - Memory layout optimization
```

### 2. Kernel Fusion

```
Before fusion (3 separate kernel launches):
  Kernel 1: output1 = matmul(input, weight)    <- read input, write output1
  Kernel 2: output2 = output1 + bias           <- read output1, write output2
  Kernel 3: output3 = relu(output2)            <- read output2, write output3

  Memory traffic: read input + write output1 + read output1 +
                  write output2 + read output2 + write output3
                = 3 reads + 3 writes to GPU memory

After fusion (1 kernel launch):
  Kernel 1: output = relu(matmul(input, weight) + bias)

  Memory traffic: read input + write output
                = 1 read + 1 write to GPU memory

  Speedup: ~3x less memory traffic, 1 kernel launch instead of 3
```

### 3. ONNX (Open Neural Network Exchange)

```
What: A portable model format (like JPEG for images, but for models)
Why: Run the same model across different frameworks and hardware

PyTorch -> ONNX -> ONNX Runtime (CPU/GPU/NPU/...)
                -> TensorRT
                -> OpenVINO (Intel)
                -> CoreML (Apple)

Export:
  torch.onnx.export(model, dummy_input, "model.onnx")

Run with ONNX Runtime:
  import onnxruntime as ort
  session = ort.InferenceSession("model.onnx")
  result = session.run(None, {"input": data})

Optimizations in ONNX Runtime:
  - Graph optimization (constant folding, dead code elimination)
  - Operator fusion
  - Memory planning
  - Hardware-specific execution providers
```

### 4. TensorRT (NVIDIA)

```
What: NVIDIA's inference optimizer -- maximum performance on NVIDIA GPUs
How: Takes a model, analyzes it, produces a hardware-specific engine

Optimizations:
  - Layer fusion (combine adjacent operations)
  - Precision calibration (INT8/FP16 with minimal accuracy loss)
  - Kernel auto-tuning (test different kernel implementations)
  - Memory optimization (reuse buffers)
  - Dynamic shape support

  Model -> TensorRT Optimizer -> TensorRT Engine (hardware-specific)
                                 *.trt file (serialized)

Performance:
  Typically 2-5x faster than vanilla PyTorch
  Best results with INT8 quantization (8-10x on some models)

Tradeoff:
  - Build time: minutes to hours (profiling many kernel variants)
  - Hardware-specific (engine only runs on same GPU family)
  - Setup complexity: significant
  - Dynamic shapes require careful handling
```

### 5. torch.compile (PyTorch 2.0+)

```
The easiest optimization -- literally one line:

  model = torch.compile(model)  # That's it!

What it does:
  1. Traces the model's computation graph
  2. Optimizes the graph (fusion, elimination)
  3. Generates optimized GPU kernels using Triton
  4. Caches compiled code for future runs

Backends:
  torch.compile(model, backend="inductor")     # Default, good general
  torch.compile(model, backend="cudagraphs")   # CUDA graph capture
  torch.compile(model, mode="reduce-overhead") # Minimize CPU overhead
  torch.compile(model, mode="max-autotune")    # Maximum optimization

Typical speedups:
  General models: 1.3-2x
  Transformer models: 1.5-2x
  With max-autotune: 1.5-2.5x

Limitations:
  - First run is slow (compilation)
  - Dynamic shapes can cause recompilation
  - Not all Python constructs are traceable
  - Some models have compatibility issues
```

### 6. Comparison

```
Method          | Speedup  | Effort   | Portability | Best For
----------------|----------|----------|-------------|------------------
torch.compile   | 1.3-2x   | Minimal  | PyTorch     | Quick wins
ONNX Runtime    | 1.5-2.5x | Low      | Cross-platform | Portability
TensorRT        | 2-5x     | High     | NVIDIA only | Max performance
torch.export    | 1.5-2x   | Low      | PyTorch 2.0+| Production deploy

Decision tree:
  1. Start with torch.compile (one line, significant speedup)
  2. If need cross-platform: export to ONNX + ONNX Runtime
  3. If need maximum NVIDIA perf: TensorRT
  4. If need mobile/edge: ONNX + platform-specific runtime
```

### 7. Practical Considerations

```
Common gotchas:
  - torch.compile: first run is slow (compiling)
  - ONNX export: dynamic shapes need special handling
  - TensorRT: version compatibility issues with CUDA/cuDNN
  - All: INT8 quantization needs calibration data

Speedups vary by:
  - Model architecture (transformers benefit most)
  - Batch size (larger batches = more parallelism = more benefit)
  - Sequence length (longer = more fusion opportunity)
  - GPU type (newer GPUs have more optimization opportunities)
  - Precision (FP16 and INT8 are faster than FP32)
```

## Code Walkthrough

**Files:**
- `model_optimization.py` — Exports a model to ONNX format, uses torch.compile to optimize a model, and benchmarks: vanilla PyTorch vs torch.compile vs ONNX Runtime. Shows the speedup on the available GPU with detailed profiling.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module14_inference_optimization/step06_tensorrt_and_onnx/

# Install ONNX Runtime (optional, for ONNX benchmarks)
pip install onnxruntime-gpu onnx 2>/dev/null

python model_optimization.py
```

Expected runtime: 5-15 minutes (compilation can take a while).

## Exercises

1. **torch.compile Modes**: Try all compilation modes (default, reduce-overhead, max-autotune). Which gives the best speedup on your hardware?

2. **Batch Size Effect**: Benchmark at batch sizes 1, 4, 16, 64. How does batch size affect the compilation speedup?

3. **Model Size**: Compare compilation speedup on GPT-2 Small vs Medium vs Large. Does model size affect the benefit?

4. **Dynamic Shapes**: Test torch.compile with varying input lengths. Does recompilation happen? How does `dynamic=True` affect performance?

5. **Combined Optimization**: Apply both quantization (from Module 6) and compilation. Do the speedups stack?

## Key Takeaway

Model compilation transforms interpreted PyTorch execution into optimized GPU code through kernel fusion, operation elimination, and hardware-specific tuning. torch.compile gives 1.3-2x speedup with a single line of code and should be your first optimization. ONNX provides portability across frameworks and hardware. TensorRT delivers maximum performance on NVIDIA GPUs but requires significant setup. Start simple (torch.compile), measure, and only increase complexity if the speedup is worth the engineering cost.
