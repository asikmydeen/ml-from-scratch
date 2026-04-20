# Step 06: GGUF Format and llama.cpp

## Prerequisites
- Module 06, Steps 01-05 (Number formats, quantization basics, BnB, GPTQ, AWQ)
- Module 05, Step 06 (Merge and export concepts)
- Understanding of inference vs training requirements

## The Big Idea

GGUF (GPT-Generated Unified Format) is a file format designed specifically for running quantized language models **on CPUs**. While GPTQ and AWQ target GPU inference, GGUF and the llama.cpp ecosystem make it possible to run large language models on laptops, desktops, and servers without any GPU at all. This democratized access to LLMs -- suddenly a 7B model that required a $1,000 GPU could run on a $500 laptop.

The format was created by Georgi Gerganov as part of the **llama.cpp** project, which implements transformer inference in pure C/C++ with no dependencies on PyTorch, CUDA, or Python. GGUF files are single-file, self-contained model packages that include the weights (quantized to various precision levels), the tokenizer, and all metadata needed for inference. The "unified" in the name reflects its role as a successor to the earlier GGML format, combining model weights and metadata into one standardized file.

GGUF supports a rich set of **quantization types** (Q4_0, Q4_K_M, Q5_K_M, Q8_0, etc.) that trade off quality against size and speed. The "K-quant" variants (anything with _K_) use a sophisticated approach where different layers get different bit widths based on their sensitivity, achieving better quality than uniform quantization at the same average bit width. Tools like **Ollama**, **LM Studio**, and **GPT4All** all use GGUF as their model format, making it the de facto standard for local LLM inference.

## Key Concepts

### 1. The llama.cpp Ecosystem

```
llama.cpp Ecosystem:
+------------------+
|    Your App      |  (Python, JS, Rust, Go, etc.)
+------------------+
        |
+------------------+
| llama-cpp-python |  (Python bindings)
| ollama           |  (CLI/API wrapper)
| LM Studio        |  (Desktop GUI)
| GPT4All          |  (Desktop GUI)
+------------------+
        |
+------------------+
|   llama.cpp      |  (C/C++ inference engine)
+------------------+
        |
+------------------+
|   GGUF file      |  (Model weights + tokenizer + metadata)
+------------------+
        |
+------------------+
|  CPU / GPU       |  (Runs on BOTH -- CPU is the key feature)
+------------------+

Key property: No Python, no PyTorch, no CUDA required.
Just a compiled C++ binary and a GGUF file.
```

### 2. GGUF File Structure

```
GGUF File Layout:
+----------------------------+
|        Magic Number        |  "GGUF" (4 bytes)
+----------------------------+
|        Version             |  Format version (uint32)
+----------------------------+
|     Tensor Count           |  Number of weight tensors
+----------------------------+
|     Metadata KV Count      |  Number of metadata entries
+----------------------------+
|                            |
|     Metadata Key-Values    |  Model config, tokenizer,
|     (variable length)      |  architecture, context length,
|                            |  quantization info, etc.
+----------------------------+
|                            |
|     Tensor Infos           |  Name, shape, dtype, offset
|     (one per tensor)       |  for each weight tensor
|                            |
+----------------------------+
|        Alignment           |  Padding to alignment boundary
+----------------------------+
|                            |
|     Tensor Data            |  The actual quantized weights
|     (bulk of the file)     |  stored contiguously
|                            |
+----------------------------+

Single file = everything needed for inference.
No separate tokenizer files, config files, or metadata.
```

### 3. Quantization Types

```
Type      Bits/Weight   Quality   Size (7B)   Use Case
--------  -----------   -------   ---------   ------------------
F16       16.0          Best      14.0 GB     Reference quality
Q8_0      8.5           Excellent  7.5 GB     When quality matters
Q6_K      6.6           Very good  5.5 GB     Good quality, moderate size
Q5_K_M    5.7           Good       4.8 GB     Balanced (recommended)
Q5_0      5.5           Good       4.6 GB     Slightly lower than Q5_K_M
Q4_K_M    4.8           Good       4.1 GB     Most popular choice
Q4_0      4.5           OK         3.8 GB     Fastest 4-bit
Q3_K_M    3.9           Fair       3.3 GB     Memory-constrained
Q3_K_S    3.5           Fair       3.0 GB     Very tight memory
Q2_K      3.3           Poor       2.7 GB     Barely usable
IQ4_XS    4.3           Good       3.6 GB     imatrix, best 4-bit
IQ3_XXS   3.1           OK         2.5 GB     imatrix, tiny

Naming convention:
  Q{bits}_{variant}
  Q = Quantized
  bits = approximate bits per weight
  variant:
    0 = basic (round-to-nearest per block)
    K = k-quant (adaptive bit allocation across layers)
    _S = small (fewer bits in less important layers)
    _M = medium (balanced)
    _L = large (more bits in important layers)
    I = importance matrix (imatrix-guided quantization)

Recommended for most users: Q4_K_M or Q5_K_M
```

### 4. K-Quant: Adaptive Bit Allocation

```
Standard quantization (Q4_0):
  Every layer gets exactly 4 bits per weight.
  Some layers need more precision, others need less.

K-quant (Q4_K_M):
  Analyzes layer sensitivity and allocates bits accordingly:
  - Attention layers:  4-6 bits (more sensitive)
  - Feed-forward:      3-4 bits (less sensitive)
  - Embeddings:        6 bits (critical for quality)
  - Output head:       6 bits (critical for quality)

Result: Same AVERAGE bits per weight, but much better quality
because bits are allocated where they matter most.

  Layer Type        Q4_0 (uniform)    Q4_K_M (adaptive)
  ----------        ---------------   ------------------
  Embedding         4 bits            6 bits
  Attention Q/K/V   4 bits            5 bits
  Attention Out     4 bits            4 bits
  MLP Gate          4 bits            4 bits
  MLP Up            4 bits            4 bits
  MLP Down          4 bits            3 bits
  Layer Norm        4 bits            6 bits
  Output Head       4 bits            6 bits
  --------          -------           --------
  Average:          4.0 bits          ~4.8 bits
  Quality:          OK                Good
```

### 5. Converting Models to GGUF

```
Conversion Pipeline:
  HuggingFace Model (safetensors/pytorch)
       |
       v
  convert_hf_to_gguf.py (from llama.cpp repo)
       |
       v
  GGUF file (F16 -- unquantized)
       |
       v
  llama-quantize (from llama.cpp)
       |
       v
  GGUF file (Q4_K_M, Q5_K_M, etc.)

Commands:
  # Step 1: Clone llama.cpp
  git clone https://github.com/ggerganov/llama.cpp
  cd llama.cpp && make

  # Step 2: Convert HF model to GGUF (F16)
  python convert_hf_to_gguf.py /path/to/hf/model \
    --outfile model-f16.gguf --outtype f16

  # Step 3: Quantize
  ./llama-quantize model-f16.gguf model-q4km.gguf Q4_K_M

  # Or use the all-in-one Python approach:
  pip install llama-cpp-python
```

### 6. Running GGUF Models

```
Method 1: llama.cpp CLI
  ./llama-cli -m model.gguf -p "Hello, world" -n 100

Method 2: Ollama (easiest)
  # Install Ollama
  curl -fsSL https://ollama.com/install.sh | sh

  # Run a model (auto-downloads GGUF)
  ollama run llama3.2:1b

  # Use custom GGUF
  cat > Modelfile <<EOF
  FROM ./my-model-q4km.gguf
  PARAMETER temperature 0.7
  SYSTEM "You are a helpful assistant."
  EOF
  ollama create my-model -f Modelfile
  ollama run my-model

Method 3: Python (llama-cpp-python)
  from llama_cpp import Llama

  llm = Llama(model_path="model-q4km.gguf", n_ctx=2048)
  output = llm("Hello, world", max_tokens=100)
  print(output["choices"][0]["text"])

Method 4: LM Studio / GPT4All
  - Download the desktop app
  - Drag and drop any GGUF file
  - Chat with the model
```

### 7. Importance Matrix (imatrix) Quantization

```
Standard quantization: All weights treated equally within a layer.

imatrix quantization: Weights that contribute more to
  important outputs get more precision.

Process:
  1. Run calibration data through the model
  2. For each weight, measure its "importance"
     (how much it affects the output for real inputs)
  3. Use importance scores to guide quantization:
     - Important weights: rounded more carefully
     - Unimportant weights: rounded more aggressively

  ./llama-imatrix -m model-f16.gguf \
    -f calibration_data.txt \
    -o imatrix.dat

  ./llama-quantize --imatrix imatrix.dat \
    model-f16.gguf model-iq4xs.gguf IQ4_XS

IQ-type quants (IQ4_XS, IQ3_XXS, etc.) use imatrix
and achieve notably better quality at the same bit width.
```

## Code Walkthrough

**Files:**
- `gguf_conversion.py` -- Convert a HuggingFace model to GGUF format, explore GGUF file structure, create an Ollama Modelfile, and demonstrate inference with llama-cpp-python (if available). Falls back to exploring GGUF format conceptually if conversion tools are not installed.

### gguf_conversion.py
This script walks through the full GGUF pipeline: understanding the file format, converting a model from HuggingFace format, exploring the metadata stored in a GGUF file, and running inference. It handles the case where llama.cpp tools are not installed by providing a conceptual walkthrough with the exact commands needed.

## How to Run

```bash
cd module06_quantization/step06_gguf_and_llamacpp/
pip install llama-cpp-python gguf
python gguf_conversion.py
```

For full functionality, also install llama.cpp:
```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp && make
```

## Exercises

1. **Quantization Type Comparison**: Convert the same model to Q2_K, Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, and Q8_0. Run the same 20 prompts through each and compare output quality. At what quantization level does quality noticeably degrade?

2. **CPU vs GPU Speed**: Using llama.cpp with and without GPU offloading, benchmark tokens/second for different quantization types. How much does GPU offloading help for 4-bit vs 8-bit models?

3. **GGUF Inspector**: Write a Python script that reads a GGUF file header and prints all metadata (architecture, context length, quantization type, tensor names and shapes). The gguf library makes this straightforward.

4. **imatrix Experiment**: Generate an importance matrix from Wikipedia text and from code. Quantize the same model with each imatrix. Does the calibration domain affect quality on different tasks?

5. **Ollama Modelfile**: Create an Ollama Modelfile with a custom system prompt, temperature, and stop tokens. Run the model and compare its behavior with the default settings.

## Key Takeaway

GGUF is the standard format for running quantized LLMs on CPUs (and GPUs) without Python or PyTorch dependencies. It packages weights, tokenizer, and metadata into a single self-contained file. The K-quant variants (Q4_K_M, Q5_K_M) provide excellent quality by adaptively allocating bits across layers -- giving more precision to sensitive layers like attention and embeddings. For most users, Q4_K_M offers the best balance of quality and size, while Q5_K_M is better when you can afford slightly more memory. The llama.cpp ecosystem (Ollama, LM Studio, llama-cpp-python) makes it trivially easy to run these models locally, turning any laptop into a local LLM inference server.
