"""
Module 06, Step 06: GGUF Format and llama.cpp
=============================================

Explore the GGUF format and llama.cpp ecosystem:
  1. Understand GGUF file structure
  2. Convert a HuggingFace model to GGUF
  3. Explore GGUF metadata
  4. Quantize to different GGUF types
  5. Run inference with llama-cpp-python
  6. Create an Ollama Modelfile

Falls back gracefully if tools are not installed.
"""

import os
import struct
import shutil
import tempfile

# =====================================================================
# PART 1: Understanding GGUF File Format
# =====================================================================

print("=" * 70)
print("PART 1: GGUF File Format Structure")
print("=" * 70)

print(f"""
  GGUF (GPT-Generated Unified Format) is a binary file format
  that packages everything needed for LLM inference into one file:
    - Model weights (quantized to various precisions)
    - Tokenizer vocabulary and merge rules
    - Model architecture config (layers, heads, dims)
    - Metadata (author, license, training details)

  File structure:
  +-----------------------------------+
  | Magic: "GGUF" (4 bytes)          |
  | Version: 3 (uint32)              |
  | Tensor count (uint64)            |
  | Metadata KV count (uint64)       |
  +-----------------------------------+
  | Metadata key-value pairs          |
  | (string keys, typed values)       |
  +-----------------------------------+
  | Tensor descriptors                |
  | (name, shape, type, offset)       |
  +-----------------------------------+
  | Alignment padding                 |
  +-----------------------------------+
  | Tensor data (bulk of file)        |
  +-----------------------------------+
""")

# =====================================================================
# PART 2: Quantization Types Comparison
# =====================================================================

print("=" * 70)
print("PART 2: GGUF Quantization Types")
print("=" * 70)

quant_types = [
    ("F32",      32.0,  "Full precision (reference only)"),
    ("F16",      16.0,  "Half precision (baseline for quantization)"),
    ("Q8_0",      8.5,  "8-bit uniform (excellent quality)"),
    ("Q6_K",      6.6,  "6-bit k-quant (very good quality)"),
    ("Q5_K_M",    5.7,  "5-bit k-quant medium (recommended high-quality)"),
    ("Q5_K_S",    5.5,  "5-bit k-quant small"),
    ("Q5_0",      5.5,  "5-bit uniform"),
    ("Q4_K_M",    4.8,  "4-bit k-quant medium (most popular)"),
    ("Q4_K_S",    4.6,  "4-bit k-quant small"),
    ("Q4_0",      4.5,  "4-bit uniform (fastest 4-bit)"),
    ("IQ4_XS",    4.3,  "4-bit imatrix (best quality at 4-bit)"),
    ("Q3_K_M",    3.9,  "3-bit k-quant medium"),
    ("Q3_K_S",    3.5,  "3-bit k-quant small"),
    ("IQ3_XXS",   3.1,  "3-bit imatrix (tiny but usable)"),
    ("Q2_K",      3.3,  "2-bit k-quant (barely usable)"),
]

# Calculate sizes for a 7B parameter model
print(f"\n  {'Type':<12s} {'Bits/w':>7s} {'Size (7B)':>10s} {'Description'}")
print(f"  {'-'*12} {'-'*7} {'-'*10} {'-'*40}")

for name, bits, desc in quant_types:
    size_gb = 7e9 * bits / 8 / 1e9
    print(f"  {name:<12s} {bits:>7.1f} {size_gb:>8.1f} GB  {desc}")

print(f"""
  K-quant naming:
    Q = Quantized
    number = approximate bits per weight
    K = k-quant (adaptive bit allocation across layers)
    _S = small variant (aggressive, fewer bits on less critical layers)
    _M = medium variant (balanced -- usually the best choice)
    _L = large variant (conservative, more bits on more layers)
    I = importance matrix guided (best quality at given size)

  Recommended choices:
    Quality-focused:  Q5_K_M or Q6_K
    Balanced:         Q4_K_M (most popular, good all-around)
    Size-focused:     Q3_K_M or IQ4_XS
    Minimum viable:   Q3_K_S or IQ3_XXS
""")

# =====================================================================
# PART 3: K-Quant vs Uniform Quantization
# =====================================================================

print("=" * 70)
print("PART 3: K-Quant Adaptive Bit Allocation")
print("=" * 70)

print(f"""
  Uniform quantization (Q4_0): Every tensor gets 4 bits per weight.

  K-quant (Q4_K_M): Different tensors get different precisions
  based on their sensitivity to quantization.

  Example bit allocation for a transformer layer:
""")

layers = [
    ("token_embd",       6,  4, "Embedding lookup -- critical for token identity"),
    ("attn_q",           5,  4, "Attention query -- sensitive to precision"),
    ("attn_k",           5,  4, "Attention key -- sensitive to precision"),
    ("attn_v",           4,  4, "Attention value -- moderately sensitive"),
    ("attn_output",      4,  4, "Attention output projection"),
    ("ffn_gate",         4,  4, "Feed-forward gate (SwiGLU)"),
    ("ffn_up",           4,  4, "Feed-forward up projection"),
    ("ffn_down",         3,  4, "Feed-forward down -- less sensitive"),
    ("attn_norm",        6,  4, "Attention layer norm -- tiny but critical"),
    ("ffn_norm",         6,  4, "FFN layer norm -- tiny but critical"),
    ("output",           6,  4, "Output head -- critical for token prediction"),
]

print(f"  {'Layer':<20s} {'Q4_K_M':>8s} {'Q4_0':>8s}  Notes")
print(f"  {'-'*20} {'-'*8} {'-'*8}  {'-'*40}")

for name, k_bits, uniform_bits, note in layers:
    diff = "+" if k_bits > uniform_bits else ("-" if k_bits < uniform_bits else "=")
    print(f"  {name:<20s} {k_bits:>6d} b {uniform_bits:>6d} b  {diff} {note}")

print(f"""
  K-quant gives MORE bits to:
    - Embeddings (token identity)
    - Layer norms (training stability)
    - Output head (token prediction)
    - Attention Q/K (attention pattern quality)

  And FEWER bits to:
    - Feed-forward down projections (least sensitive)
    - Large matrices where quantization error averages out

  Result: Same average bits, noticeably better quality.
""")

# =====================================================================
# PART 4: Converting a Model to GGUF
# =====================================================================

print("=" * 70)
print("PART 4: Converting HuggingFace Model to GGUF")
print("=" * 70)

# Check if conversion tools are available
GGUF_AVAILABLE = False

try:
    import gguf
    GGUF_AVAILABLE = True
    print(f"\n  gguf Python package is available (version: {gguf.__version__ if hasattr(gguf, '__version__') else 'unknown'})")
except ImportError:
    print(f"\n  gguf Python package not installed.")
    print(f"  Install with: pip install gguf")

# Check for llama.cpp tools
LLAMA_CPP_PATH = None
for path in [
    os.path.expanduser("~/llama.cpp"),
    "/opt/llama.cpp",
    os.path.expanduser("~/projects/llama.cpp"),
]:
    if os.path.exists(path):
        LLAMA_CPP_PATH = path
        break

if LLAMA_CPP_PATH:
    print(f"  llama.cpp found at: {LLAMA_CPP_PATH}")
else:
    print(f"  llama.cpp not found locally.")

# Show the conversion commands regardless
print(f"""
  Conversion Pipeline (3 steps):

  Step 1: Install llama.cpp
  -------------------------------------------------------
  git clone https://github.com/ggerganov/llama.cpp
  cd llama.cpp
  make                    # CPU only
  # OR
  make GGML_CUDA=1        # With CUDA GPU support

  Step 2: Convert HuggingFace model to GGUF (F16)
  -------------------------------------------------------
  python llama.cpp/convert_hf_to_gguf.py \\
      /path/to/huggingface/model \\
      --outfile model-f16.gguf \\
      --outtype f16

  Step 3: Quantize to desired precision
  -------------------------------------------------------
  ./llama.cpp/llama-quantize \\
      model-f16.gguf \\
      model-q4km.gguf \\
      Q4_K_M

  The result is a single .gguf file ready for inference.
""")

# =====================================================================
# PART 5: Exploring GGUF File Internals
# =====================================================================

print("=" * 70)
print("PART 5: Reading GGUF File Metadata")
print("=" * 70)

if GGUF_AVAILABLE:
    print(f"\n  Using the gguf Python package to read GGUF files.")
    print(f"  (Would read metadata from a .gguf file if one exists)")

    print(f"""
  Example code to read GGUF metadata:
  -------------------------------------------------------
  from gguf import GGUFReader

  reader = GGUFReader("model.gguf")

  # Read metadata
  print(f"Architecture: {{reader.fields['general.architecture']}}")
  print(f"Context length: {{reader.fields['llama.context_length']}}")

  # List all tensors
  for tensor in reader.tensors:
      print(f"  {{tensor.name}}: shape={{tensor.shape}}, type={{tensor.tensor_type}}")
  -------------------------------------------------------
""")
else:
    print(f"""
  GGUF files can be inspected with the gguf Python package:

  pip install gguf

  from gguf import GGUFReader

  reader = GGUFReader("model.gguf")

  # Read metadata
  for key, field in reader.fields.items():
      print(f"  {{key}}: {{field.data}}")

  # List tensors
  for tensor in reader.tensors:
      print(f"  {{tensor.name}}: shape={{tensor.shape}}")
""")

# Simulate reading a GGUF header (manual binary parsing)
print(f"  GGUF Header Format (manual parsing):")
print(f"  -------------------------------------------------------")

# Create a minimal GGUF header in memory for demonstration
magic = b"GGUF"
version = 3
tensor_count = 0
metadata_count = 0

print(f"  Bytes 0-3:   Magic number: {magic.decode()} (0x{magic.hex()})")
print(f"  Bytes 4-7:   Version:      {version}")
print(f"  Bytes 8-15:  Tensor count: {tensor_count}")
print(f"  Bytes 16-23: Metadata KV:  {metadata_count}")

print(f"""
  Common metadata keys in a GGUF file:
    general.architecture      = "llama"
    general.name              = "Meta Llama 3.2 1B"
    general.file_type         = 15  (Q4_K_M)
    general.quantization_version = 2
    llama.block_count         = 16
    llama.context_length      = 131072
    llama.embedding_length    = 2048
    llama.feed_forward_length = 8192
    llama.attention.head_count = 32
    llama.attention.head_count_kv = 8
    llama.rope.freq_base      = 500000.0
    tokenizer.ggml.model      = "gpt2"  (or "llama")
    tokenizer.ggml.tokens     = ["<s>", "</s>", ...]
    tokenizer.ggml.scores     = [0.0, 0.0, ...]
    tokenizer.ggml.token_type = [1, 1, ...]
""")

# =====================================================================
# PART 6: Running Inference with llama-cpp-python
# =====================================================================

print("=" * 70)
print("PART 6: Inference with llama-cpp-python")
print("=" * 70)

try:
    from llama_cpp import Llama
    LLAMA_CPP_PYTHON = True
    print(f"\n  llama-cpp-python is available!")
except ImportError:
    LLAMA_CPP_PYTHON = False
    print(f"\n  llama-cpp-python not installed.")
    print(f"  Install with: pip install llama-cpp-python")

if LLAMA_CPP_PYTHON:
    # Look for any .gguf file
    gguf_files = []
    search_dirs = [
        os.path.expanduser("~/.cache/lm-studio/models"),
        os.path.expanduser("~/.ollama/models"),
        os.path.expanduser("~/models"),
        "/tmp",
    ]

    for search_dir in search_dirs:
        if os.path.exists(search_dir):
            for root, dirs, files in os.walk(search_dir):
                for f in files:
                    if f.endswith(".gguf"):
                        full_path = os.path.join(root, f)
                        size_gb = os.path.getsize(full_path) / 1e9
                        gguf_files.append((full_path, size_gb))
                        if len(gguf_files) >= 5:
                            break

    if gguf_files:
        print(f"\n  Found GGUF files:")
        for path, size in gguf_files:
            print(f"    {path} ({size:.1f} GB)")

        # Try to load the smallest one
        gguf_files.sort(key=lambda x: x[1])
        gguf_path, gguf_size = gguf_files[0]

        if gguf_size < 5.0:  # Only load if < 5GB
            print(f"\n  Loading: {gguf_path} ({gguf_size:.1f} GB)")
            try:
                llm = Llama(
                    model_path=gguf_path,
                    n_ctx=512,
                    n_threads=4,
                    verbose=False,
                )

                prompt = "The meaning of life is"
                print(f"  Prompt: '{prompt}'")

                output = llm(
                    prompt,
                    max_tokens=50,
                    temperature=0.7,
                    stop=["\n\n"],
                )

                text = output["choices"][0]["text"]
                print(f"  Generated: {text[:200]}")

                del llm
            except Exception as e:
                print(f"  Could not load model: {e}")
        else:
            print(f"  Smallest GGUF is {gguf_size:.1f} GB -- skipping load for speed.")
    else:
        print(f"\n  No GGUF files found on this system.")
        print(f"  Download one to test: ollama pull llama3.2:1b")

print(f"""
  llama-cpp-python Usage:
  -------------------------------------------------------
  from llama_cpp import Llama

  # Load a GGUF model
  llm = Llama(
      model_path="model-q4km.gguf",
      n_ctx=2048,        # Context window
      n_threads=8,       # CPU threads
      n_gpu_layers=0,    # 0=CPU only, -1=all layers on GPU
      verbose=False,
  )

  # Simple completion
  output = llm("Hello, world!", max_tokens=100)
  print(output["choices"][0]["text"])

  # Chat completion
  output = llm.create_chat_completion(
      messages=[
          {{"role": "system", "content": "You are helpful."}},
          {{"role": "user", "content": "What is Python?"}},
      ]
  )
  print(output["choices"][0]["message"]["content"])
  -------------------------------------------------------
""")

# =====================================================================
# PART 7: Ollama Integration
# =====================================================================

print("=" * 70)
print("PART 7: Ollama Integration")
print("=" * 70)

OLLAMA_AVAILABLE = shutil.which("ollama") is not None

if OLLAMA_AVAILABLE:
    print(f"\n  Ollama is installed!")
else:
    print(f"\n  Ollama is not installed.")
    print(f"  Install: curl -fsSL https://ollama.com/install.sh | sh")

print(f"""
  Ollama makes running GGUF models trivially easy.

  Basic usage:
  -------------------------------------------------------
  # Run a pre-built model (auto-downloads)
  ollama run llama3.2:1b
  ollama run gemma2:2b
  ollama run phi3.5:3.8b
  ollama run qwen2.5:0.5b

  # List installed models
  ollama list

  # Use as API
  curl http://localhost:11434/api/generate \\
    -d '{{"model": "llama3.2:1b", "prompt": "Hello!"}}'
  -------------------------------------------------------

  Using a custom GGUF with Ollama:
  -------------------------------------------------------
  # Create a Modelfile
  cat > Modelfile <<'MODELFILE'
  FROM ./my-model-q4km.gguf

  # Set parameters
  PARAMETER temperature 0.7
  PARAMETER top_p 0.9
  PARAMETER top_k 40
  PARAMETER num_predict 256
  PARAMETER stop "<|endoftext|>"
  PARAMETER stop "<|im_end|>"

  # Set system prompt
  SYSTEM "You are a helpful AI assistant. Be concise and accurate."

  # Template for chat format
  TEMPLATE \"\"\"{{{{- if .System }}}}
  <|im_start|>system
  {{{{ .System }}}}<|im_end|>
  {{{{- end }}}}
  <|im_start|>user
  {{{{ .Prompt }}}}<|im_end|>
  <|im_start|>assistant
  \"\"\"
  MODELFILE

  # Create the model
  ollama create my-model -f Modelfile

  # Run it
  ollama run my-model
  -------------------------------------------------------
""")

# Create an actual Modelfile for reference
modelfile_content = """FROM ./model-q4km.gguf

# Sampling parameters
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER num_predict 512
PARAMETER repeat_penalty 1.1

# Stop tokens
PARAMETER stop "<|endoftext|>"
PARAMETER stop "<|eot_id|>"
PARAMETER stop "<|im_end|>"

# System prompt
SYSTEM "You are a helpful, harmless, and honest AI assistant."

# Chat template (ChatML format)
TEMPLATE \"\"\"{{- if .System }}
<|im_start|>system
{{ .System }}<|im_end|>
{{- end }}
<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
\"\"\"
"""

modelfile_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "Modelfile.example"
)

with open(modelfile_path, "w") as f:
    f.write(modelfile_content)

print(f"  Wrote example Modelfile to: {modelfile_path}")

# =====================================================================
# PART 8: Size Comparison for Different Models
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 8: Model Size Comparison Across Quantization Types")
print("=" * 70)

models = [
    ("Llama 3.2 1B", 1.0),
    ("Gemma 2 2B", 2.0),
    ("Llama 3.2 3B", 3.0),
    ("Phi-3 3.8B", 3.8),
    ("Llama 3.1 8B", 8.0),
    ("Mistral 7B", 7.0),
    ("Llama 3.1 70B", 70.0),
]

quant_options = [
    ("F16", 16.0),
    ("Q8_0", 8.5),
    ("Q5_K_M", 5.7),
    ("Q4_K_M", 4.8),
    ("Q3_K_M", 3.9),
    ("Q2_K", 3.3),
]

print(f"\n  Estimated GGUF file sizes (GB):")
header = f"  {'Model':<18s}"
for qname, _ in quant_options:
    header += f" {qname:>8s}"
print(header)
print(f"  {'-'*18}" + f" {'-'*8}" * len(quant_options))

for model_name, params_b in models:
    row = f"  {model_name:<18s}"
    for qname, bits in quant_options:
        size_gb = params_b * bits / 8
        if size_gb >= 100:
            row += f" {size_gb:>6.0f}GB"
        elif size_gb >= 10:
            row += f" {size_gb:>6.1f}GB"
        else:
            row += f" {size_gb:>6.1f}GB"
    print(row)

print(f"""
  RAM requirements:
  - GGUF model needs ~1.1x file size in RAM (model + KV cache + overhead)
  - A 4GB GGUF file needs ~4.5GB RAM to run
  - Context window increases RAM usage (KV cache)

  Rule of thumb for choosing quantization:
  - 16GB RAM: Q4_K_M up to ~8B params, Q2_K for ~13B
  - 32GB RAM: Q4_K_M up to ~13B params, Q5_K_M up to ~8B
  - 64GB RAM: Q4_K_M for 70B (barely)
  - GPU VRAM: Same math, but faster inference
""")

# =====================================================================
# PART 9: Full Workflow Example
# =====================================================================

print("=" * 70)
print("PART 9: Complete Workflow -- Fine-Tune to GGUF to Ollama")
print("=" * 70)

print(f"""
  End-to-end: Fine-tune a model, convert to GGUF, run with Ollama.

  Step 1: Fine-tune (Module 05)
  -------------------------------------------------------
  # Using QLoRA (Module 05, Step 05)
  model = AutoModelForCausalLM.from_pretrained(
      "meta-llama/Llama-3.2-1B",
      quantization_config=bnb_config,
  )
  model = get_peft_model(model, lora_config)
  trainer.train()

  Step 2: Merge adapter (Module 05, Step 06)
  -------------------------------------------------------
  model = model.merge_and_unload()
  model.save_pretrained("merged-model")
  tokenizer.save_pretrained("merged-model")

  Step 3: Convert to GGUF
  -------------------------------------------------------
  python llama.cpp/convert_hf_to_gguf.py merged-model \\
      --outfile merged-model-f16.gguf --outtype f16

  Step 4: Quantize
  -------------------------------------------------------
  ./llama.cpp/llama-quantize \\
      merged-model-f16.gguf \\
      merged-model-q4km.gguf \\
      Q4_K_M

  Step 5: Create Ollama model
  -------------------------------------------------------
  cat > Modelfile <<'EOF'
  FROM ./merged-model-q4km.gguf
  SYSTEM "You are my custom fine-tuned assistant."
  PARAMETER temperature 0.7
  EOF

  ollama create my-finetuned-model -f Modelfile

  Step 6: Run!
  -------------------------------------------------------
  ollama run my-finetuned-model

  This pipeline takes you from raw training data to a model
  running locally on any machine, no GPU required.
""")

# =====================================================================
# PART 10: Summary
# =====================================================================

print("=" * 70)
print("PART 10: Summary")
print("=" * 70)

print(f"""
  GGUF and llama.cpp Key Points:
  -------------------------------------------------------

  1. GGUF is a single-file format containing weights, tokenizer,
     and metadata. No separate config files needed.

  2. llama.cpp runs inference in pure C/C++ -- no Python, PyTorch,
     or CUDA required. Works on CPUs, GPUs, and even phones.

  3. K-quant types (Q4_K_M, Q5_K_M, etc.) adaptively allocate
     bits across layers -- giving more to sensitive layers and
     less to robust ones. Better quality than uniform quantization.

  4. Recommended quantization types:
     - Q5_K_M: Best quality-size balance (recommended default)
     - Q4_K_M: Most popular, good quality at smaller size
     - Q3_K_M: When memory is very tight
     - IQ4_XS: Best quality at 4-bit (needs importance matrix)

  5. Ollama makes running GGUF models trivially easy:
     ollama run llama3.2:1b  -- that's it!

  6. The full pipeline (fine-tune -> merge -> GGUF -> Ollama)
     lets you create custom models anyone can run locally.

  7. For most users, GGUF + Ollama is the easiest way to run
     LLMs locally. For programmatic use, llama-cpp-python
     provides a Python API.

  Comparison with GPU quantization (GPTQ/AWQ):
  - GPTQ/AWQ: GPU-only, faster inference, integrated with vLLM/TGI
  - GGUF: CPU + GPU, single file, works everywhere, Ollama ecosystem
  - Both achieve excellent quality at 4-bit
  - Choose based on deployment: server (GPTQ/AWQ) vs local (GGUF)
""")

print("=" * 70)
print("DONE!")
print("=" * 70)
