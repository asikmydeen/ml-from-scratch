# Step 06: Merge and Export

## Prerequisites
- Module 05, Steps 03-05 (LoRA, PEFT, QLoRA)
- Understanding of model file formats
- Familiarity with Ollama (optional, for GGUF)

## The Big Idea

After fine-tuning with LoRA, you have two pieces: a large base model and a tiny adapter. For deployment, you usually want a single, self-contained model file. **Merging** combines the base model weights with the LoRA adapter into one model that runs without the PEFT library. This is simpler to deploy, has zero inference overhead, and works with any framework that supports the base model format.

Beyond merging, you may want to **export** your model to different formats for different deployment targets. **Safetensors** is the standard format for Hugging Face models (safe, fast, memory-efficient). **GGUF** is the format used by llama.cpp and Ollama for efficient CPU and mixed CPU/GPU inference -- perfect for running models on laptops or edge devices. You can also push your merged model to the Hugging Face Hub with a model card so others can use it.

The typical workflow after fine-tuning is: merge adapter into base model -> save as safetensors -> optionally convert to GGUF -> optionally create an Ollama Modelfile -> push to Hub. This step covers all of these.

## Key Concepts

### 1. Why Merge?

```
Before merging (two pieces):
  Base model (google/gemma-2-2b)    ~5 GB
  + LoRA adapter                    ~50 MB
  Requires: transformers + peft

After merging (one piece):
  Merged model                      ~5 GB
  Requires: only transformers
  Benefit: simpler deployment, no PEFT dependency

Merging is simple math:
  W_merged = W_base + (alpha/r) * A @ B
  For each targeted layer, add the LoRA update to the base weight.
```

### 2. The Merge Process

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

# Load base + adapter
base = AutoModelForCausalLM.from_pretrained("google/gemma-2-2b")
model = PeftModel.from_pretrained(base, "path/to/adapter")

# Merge LoRA weights into base model
model = model.merge_and_unload()
# Now model is a regular transformers model (no PEFT wrapper)

# Save the merged model
model.save_pretrained("merged_model/")
tokenizer.save_pretrained("merged_model/")
```

### 3. Model Formats

| Format          | Extension        | Used By                 | Best For              |
|----------------|------------------|-------------------------|-----------------------|
| Safetensors    | `.safetensors`   | HuggingFace, vLLM       | GPU inference, Hub    |
| PyTorch        | `.bin`           | PyTorch, older HF       | Legacy compatibility  |
| GGUF           | `.gguf`          | llama.cpp, Ollama       | CPU inference, edge   |
| ONNX           | `.onnx`          | ONNX Runtime            | Cross-platform deploy |
| TensorRT       | `.engine`        | NVIDIA TensorRT         | Maximum GPU speed     |

### 4. GGUF Format

```
GGUF = GPT-Generated Unified Format

Created for llama.cpp project. Designed for:
  - CPU inference (no GPU required)
  - Quantized models (Q4, Q5, Q8)
  - Single-file distribution
  - Memory-mapped loading (instant start)

Quantization types in GGUF:
  Q2_K:   2-bit (smallest, lowest quality)
  Q4_0:   4-bit (basic, fast)
  Q4_K_M: 4-bit (medium quality, best balance)
  Q5_K_M: 5-bit (good quality, moderate size)
  Q6_K:   6-bit (high quality)
  Q8_0:   8-bit (near-original quality)
  F16:    16-bit (original quality, large)

The K suffix means "k-quant" -- uses multiple quantization levels
  within the same model for better quality.
```

### 5. Creating an Ollama Model

```
# Ollama Modelfile
FROM ./my_model.gguf

SYSTEM "You are a helpful assistant."

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER num_predict 512

TEMPLATE "### Instruction:\n{{ .Prompt }}\n\n### Response:\n"
```

```bash
# Create the Ollama model
ollama create my-model -f Modelfile

# Run it
ollama run my-model "What is machine learning?"
```

### 6. Pushing to Hugging Face Hub

```python
# Login first
from huggingface_hub import login
login()  # Enter your token

# Push model
model.push_to_hub("username/my-fine-tuned-model")
tokenizer.push_to_hub("username/my-fine-tuned-model")

# Or push just the adapter
model.push_to_hub("username/my-lora-adapter")
```

### 7. Model Card

Every model on the Hub should have a README.md model card:

```markdown
---
license: apache-2.0
base_model: google/gemma-2-2b
tags:
  - fine-tuned
  - lora
  - instruction-following
---

# My Fine-Tuned Model

## Description
Gemma 2B fine-tuned on instruction data using QLoRA.

## Training
- Base model: google/gemma-2-2b
- Method: QLoRA (r=16, alpha=32)
- Dataset: Custom instruction dataset (1000 examples)
- Hardware: NVIDIA L40S

## Usage
```python
model = AutoModelForCausalLM.from_pretrained("username/my-model")
```

## Limitations
- Small model, limited reasoning
- Only trained on English
```

## Code Walkthrough

**Files:**
- `merge_and_export.py` -- Loads a base model + LoRA adapter, merges them, saves the merged model, demonstrates GGUF conversion concepts, and creates an Ollama Modelfile

### merge_and_export.py
This script covers the full post-training pipeline. It merges a LoRA adapter into a base model (or simulates the process if no adapter exists), saves in safetensors format, shows how GGUF conversion works, and creates a ready-to-use Ollama Modelfile. The script handles the case where you have a real adapter from previous steps, or creates a minimal demonstration with a fresh model.

## How to Run

```bash
cd module05_finetuning/step06_merge_and_export/
python merge_and_export.py
```

## Exercises

1. **Full Pipeline**: Complete steps 04-05-06 end to end: LoRA fine-tune a model (step 04), merge the adapter (this step), and load the merged model to verify it produces the same output as base+adapter.

2. **Format Comparison**: Save the same model in safetensors and PyTorch bin format. Compare file sizes. Which loads faster? (Use `time.time()` to measure.)

3. **GGUF Exploration**: Download a GGUF model from the Hub (e.g., TheBloke/Llama-2-7B-GGUF). Load it with llama-cpp-python. Compare inference speed with the HuggingFace version.

4. **Ollama Deployment**: If Ollama is installed, create a Modelfile for a fine-tuned model and test it with `ollama run`. Experiment with different system prompts and parameters.

5. **Model Card**: Write a complete model card for a model you fine-tuned. Include: base model, training data, method, hardware, limitations, and usage examples. Push it to a Hugging Face Space.

## Key Takeaway

Merging and export are the final steps in the fine-tuning pipeline. Merging combines the base model and LoRA adapter into a single model that deploys without PEFT dependencies. Exporting to GGUF enables efficient CPU inference through llama.cpp and Ollama. The complete workflow is: fine-tune with LoRA/QLoRA -> merge adapter -> save as safetensors -> optionally convert to GGUF -> create Ollama Modelfile -> push to Hub. Mastering this pipeline lets you go from training to deployment in minutes.
