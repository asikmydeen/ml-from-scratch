"""
Module 05, Step 06: Merge and Export
=====================================

After fine-tuning with LoRA, merge adapter into base model and export:
  1. Load base model + LoRA adapter
  2. Merge weights (base + LoRA -> single model)
  3. Save as safetensors
  4. Create Ollama Modelfile (for GGUF deployment)
  5. Show Hub upload process
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
import json
import time
import shutil

# =====================================================================
# Setup
# =====================================================================

print("=" * 70)
print("Merge and Export: LoRA Adapter -> Deployable Model")
print("=" * 70)

device = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = "./merged_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================================================
# PART 1: Load Base Model + LoRA Adapter
# =====================================================================

print("\n" + "=" * 70)
print("PART 1: Loading Base Model and Adapter")
print("=" * 70)

MODEL_NAME = "gpt2"
ADAPTER_PATH = "../step04_lora_practice/lora_output/adapter"

# Check if we have a real adapter from step 04
has_adapter = os.path.exists(ADAPTER_PATH) and os.path.exists(
    os.path.join(ADAPTER_PATH, "adapter_config.json")
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

if has_adapter:
    print(f"\nFound LoRA adapter at: {ADAPTER_PATH}")
    try:
        from peft import PeftModel

        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float32,
        )

        print(f"Loading adapter...")
        model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
        print(f"  Base model + adapter loaded successfully!")

        # Show the model structure before merging
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"\n  Before merging:")
        print(f"    Model type: PeftModel (has adapter)")
        print(f"    Total params: {total:,}")
        print(f"    Trainable (LoRA): {trainable:,}")

        HAS_PEFT_MODEL = True

    except ImportError:
        print("  PEFT not installed. Loading base model only.")
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
        HAS_PEFT_MODEL = False
else:
    print(f"\nNo adapter found at {ADAPTER_PATH}")
    print(f"Loading base model only (will demonstrate merge concepts)")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    HAS_PEFT_MODEL = False

total_params = sum(p.numel() for p in model.parameters())
print(f"\nModel: {MODEL_NAME}")
print(f"Parameters: {total_params:,}")

# =====================================================================
# PART 2: Merge Adapter into Base Model
# =====================================================================

print("\n" + "=" * 70)
print("PART 2: Merging LoRA Adapter into Base Model")
print("=" * 70)

if HAS_PEFT_MODEL:
    print(f"\nMerging LoRA weights into base model...")
    print(f"  This computes: W_merged = W_base + (alpha/r) * A @ B")
    print(f"  For every targeted layer in the model.")

    start_time = time.time()
    model = model.merge_and_unload()
    merge_time = time.time() - start_time

    print(f"\n  Merge completed in {merge_time:.2f}s!")
    print(f"  Model type: {type(model).__name__} (regular transformers model)")
    print(f"  No PEFT dependency needed anymore!")

    total_after = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_after:,} (same as before merge)")
else:
    print(f"\n  No adapter to merge. Demonstrating the concept with base model.")
    print(f"""
  The merge process:
    1. For each layer that had LoRA applied:
       W_merged = W_original + (alpha/r) * A @ B

    2. The merged weight replaces the original weight

    3. The LoRA matrices (A, B) are discarded

    4. The PEFT wrapper is removed

    Result: A standard model that produces the same output
    as base + adapter, but without the PEFT dependency.
""")

# =====================================================================
# PART 3: Test the Merged Model
# =====================================================================

print("\n" + "=" * 70)
print("PART 3: Testing the Merged Model")
print("=" * 70)

model.to(device)

test_prompts = [
    "### Instruction:\nWhat is machine learning?\n\n### Response:\n",
    "### Instruction:\nExplain gravity.\n\n### Response:\n",
]

for prompt in test_prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=60, do_sample=True,
            temperature=0.7, pad_token_id=tokenizer.pad_token_id,
        )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = text[len(prompt):].strip()[:150]
    if "### Instruction:" in response:
        response = response[:response.index("### Instruction:")].strip()
    instruction = prompt.split("### Instruction:\n")[1].split("\n")[0]
    print(f"\n  Q: {instruction}")
    print(f"  A: {response}")

# =====================================================================
# PART 4: Save as Safetensors
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 4: Saving as Safetensors")
print("=" * 70)

merged_path = os.path.join(OUTPUT_DIR, "merged_model")
os.makedirs(merged_path, exist_ok=True)

print(f"\nSaving merged model to: {merged_path}")
model.save_pretrained(merged_path)
tokenizer.save_pretrained(merged_path)

print(f"\nSaved files:")
total_size = 0
for f in sorted(os.listdir(merged_path)):
    filepath = os.path.join(merged_path, f)
    size = os.path.getsize(filepath)
    total_size += size
    print(f"  {f:45s}  {size / 1e6:8.2f} MB")
print(f"  {'TOTAL':45s}  {total_size / 1e6:8.2f} MB")

# Verify we can load the saved model
print(f"\nVerifying: loading saved model...")
reloaded = AutoModelForCausalLM.from_pretrained(merged_path)
reloaded_params = sum(p.numel() for p in reloaded.parameters())
print(f"  Loaded successfully! Parameters: {reloaded_params:,}")
del reloaded

# =====================================================================
# PART 5: GGUF Conversion Guide
# =====================================================================

print("\n" + "=" * 70)
print("PART 5: GGUF Conversion for llama.cpp / Ollama")
print("=" * 70)

# Check if llama.cpp conversion tools are available
llama_cpp_convert = None
possible_paths = [
    os.path.expanduser("~/llama.cpp/convert_hf_to_gguf.py"),
    "/usr/local/bin/convert_hf_to_gguf.py",
]
for path in possible_paths:
    if os.path.exists(path):
        llama_cpp_convert = path
        break

if llama_cpp_convert:
    print(f"\n  Found llama.cpp converter: {llama_cpp_convert}")
    print(f"\n  To convert to GGUF, run:")
    print(f"    python {llama_cpp_convert} {merged_path} --outtype f16")
else:
    print(f"""
  llama.cpp not found. To install and convert:

  1. Clone llama.cpp:
     git clone https://github.com/ggerganov/llama.cpp
     cd llama.cpp && make

  2. Convert HuggingFace model to GGUF:
     python convert_hf_to_gguf.py {merged_path} --outtype f16

  3. Quantize (optional, recommended):
     ./quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M

  GGUF quantization types:
    Q4_0:   4-bit, fastest, lowest quality
    Q4_K_M: 4-bit k-quant, good balance (RECOMMENDED)
    Q5_K_M: 5-bit k-quant, higher quality
    Q8_0:   8-bit, near-original quality
    F16:    16-bit, original quality
""")

# =====================================================================
# PART 6: Create Ollama Modelfile
# =====================================================================

print("\n" + "=" * 70)
print("PART 6: Creating Ollama Modelfile")
print("=" * 70)

modelfile_content = """# Ollama Modelfile for fine-tuned model
# Created by merge_and_export.py

# Point to the GGUF file (update path after conversion)
FROM ./model-Q4_K_M.gguf

# System prompt
SYSTEM "You are a helpful, accurate, and concise assistant."

# Generation parameters
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER num_predict 512
PARAMETER repeat_penalty 1.1

# Chat template (matches our training format)
TEMPLATE \"\"\"### Instruction:
{{ .Prompt }}

### Response:
\"\"\"

# Stop tokens
PARAMETER stop "### Instruction:"
PARAMETER stop "### Response:"
"""

modelfile_path = os.path.join(OUTPUT_DIR, "Modelfile")
with open(modelfile_path, "w") as f:
    f.write(modelfile_content)

print(f"\nOllama Modelfile saved to: {modelfile_path}")
print(f"\nModelfile contents:")
print(modelfile_content)

# Check if Ollama is installed
ollama_installed = shutil.which("ollama") is not None

if ollama_installed:
    print(f"Ollama is installed! To use this model:")
    print(f"  1. Convert to GGUF (see Part 5)")
    print(f"  2. cd {OUTPUT_DIR}")
    print(f"  3. ollama create my-finetuned-model -f Modelfile")
    print(f"  4. ollama run my-finetuned-model")
else:
    print(f"Ollama not installed. To install:")
    print(f"  curl -fsSL https://ollama.com/install.sh | sh")

# =====================================================================
# PART 7: Create Model Card
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 7: Creating Model Card")
print("=" * 70)

gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

model_card = f"""---
license: mit
base_model: {MODEL_NAME}
tags:
  - fine-tuned
  - lora
  - instruction-following
  - text-generation
pipeline_tag: text-generation
---

# Fine-Tuned {MODEL_NAME.upper()} for Instruction Following

## Description
{MODEL_NAME} fine-tuned on instruction-response data using LoRA (Low-Rank Adaptation).

## Training Details
- **Base model**: {MODEL_NAME}
- **Method**: LoRA (r=16, alpha=32)
- **Training data**: Custom instruction-response pairs
- **Hardware**: {gpu_name}

## Usage
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("path/to/merged_model")
tokenizer = AutoTokenizer.from_pretrained("path/to/merged_model")

prompt = "### Instruction:\\nWhat is ML?\\n\\n### Response:\\n"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Limitations
- Small base model, limited reasoning
- Trained on small dataset
- English only
"""

model_card_path = os.path.join(merged_path, "README.md")
with open(model_card_path, "w") as f:
    f.write(model_card)

print(f"Model card saved to: {model_card_path}")

# =====================================================================
# PART 8: Hub Upload Instructions
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 8: Uploading to Hugging Face Hub")
print("=" * 70)

print(f"""
To push your model to the Hugging Face Hub:

  1. Create an account at huggingface.co
  2. Create an access token at huggingface.co/settings/tokens
  3. Login:
     from huggingface_hub import login
     login()  # Paste your token

  4. Push the model:
     model.push_to_hub("your-username/my-finetuned-model")
     tokenizer.push_to_hub("your-username/my-finetuned-model")

  Your model will be at:
    https://huggingface.co/your-username/my-finetuned-model
""")

# =====================================================================
# Summary
# =====================================================================

print("=" * 70)
print("SUMMARY: Complete Export Pipeline")
print("=" * 70)
print(f"""
Files created:
  {merged_path}/           -- Merged model (safetensors)
  {modelfile_path}         -- Ollama Modelfile
  {model_card_path}        -- Model card

Deployment options:
  1. HuggingFace (Python):  Load with transformers library
  2. vLLM (Server):         Fast serving with safetensors
  3. Ollama (Local):        Convert to GGUF, use Modelfile
  4. llama.cpp (C++):       Convert to GGUF, run anywhere

The complete pipeline:
  Train (LoRA/QLoRA) -> Merge -> Save -> Export -> Deploy
""")

print("=" * 70)
print("DONE!")
print("=" * 70)
