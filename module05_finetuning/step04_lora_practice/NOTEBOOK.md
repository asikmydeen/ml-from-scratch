# Step 04: LoRA in Practice

## Prerequisites
- Module 05, Step 03 (LoRA theory and math)
- Module 04 (Hugging Face ecosystem)
- Understanding of fine-tuning workflow

## The Big Idea

The PEFT (Parameter-Efficient Fine-Tuning) library makes LoRA practical. Instead of manually decomposing weight matrices, you configure a `LoraConfig`, call `get_peft_model()`, and train as usual. PEFT handles everything: identifying target layers, inserting LoRA matrices, freezing the base model, and saving only the tiny adapter weights. The saved adapter is typically 10-50MB instead of several GB for the full model.

The workflow is straightforward: load a pre-trained model, wrap it with PEFT, train on your data, and save the adapter. At inference time, you can either load the base model plus adapter separately (flexible -- swap adapters for different tasks) or merge the adapter into the base model (faster inference, no PEFT dependency needed). You can even combine multiple adapters for multi-task models.

This step is hands-on practice. You will apply LoRA to a real model, see the parameter count drop dramatically, fine-tune on a dataset, and save an adapter that is 100x smaller than the full model.

## Key Concepts

### 1. PEFT Library Overview

```
from peft import LoraConfig, get_peft_model, TaskType

config = LoraConfig(
    r=16,                          # Rank
    lora_alpha=32,                 # Scaling factor
    target_modules=["q_proj", "v_proj"],  # Which layers
    lora_dropout=0.05,             # Dropout on LoRA layers
    bias="none",                   # Don't train bias terms
    task_type=TaskType.CAUSAL_LM,  # Task type
)

model = get_peft_model(base_model, config)
# Now only LoRA parameters are trainable!
```

### 2. Target Modules

```
Transformer Attention Layer:
  q_proj  (Query projection)   <-- Common target
  k_proj  (Key projection)     <-- Optional
  v_proj  (Value projection)   <-- Common target
  o_proj  (Output projection)  <-- Optional

MLP Layer:
  gate_proj / up_proj          <-- Sometimes targeted
  down_proj                    <-- Sometimes targeted

Common configurations:
  ["q_proj", "v_proj"]                -- Minimum, fast
  ["q_proj", "k_proj", "v_proj", "o_proj"]  -- Attention only
  "all-linear"                        -- All linear layers (PEFT shortcut)
```

### 3. Rank Selection Guidelines

| Rank (r) | Trainable Params | Quality   | Speed   | Use When                  |
|----------|-----------------|-----------|---------|---------------------------|
| 4        | Very few        | Decent    | Fastest | Quick experiments          |
| 8        | Few             | Good      | Fast    | General purpose default    |
| 16       | Moderate        | Very good | Normal  | When quality matters       |
| 32       | More            | Excellent | Slower  | Complex tasks              |
| 64       | Many            | Near full | Slowest | Diminishing returns        |

### 4. Saving and Loading Adapters

```
Training produces:
  base_model/        (GB -- NOT saved by PEFT, already on Hub)
  adapter_model/     (MB -- only this is saved)
    adapter_config.json    (~1 KB)
    adapter_model.safetensors (~10-50 MB)

Loading at inference:
  # Option 1: Load separately (flexible)
  base = AutoModel.from_pretrained("google/gemma-2-2b")
  model = PeftModel.from_pretrained(base, "path/to/adapter")

  # Option 2: Merge (faster inference, no PEFT needed)
  model = model.merge_and_unload()
  model.save_pretrained("merged_model/")
```

### 5. Adapter Composition

```
Multiple adapters on the same base model:

Base Model (frozen)
     |
     +-- Adapter A: sentiment classifier
     +-- Adapter B: code generator
     +-- Adapter C: language translator

Each adapter is only 10-50 MB!
You can swap adapters at runtime without reloading the base model.

model.load_adapter("adapter_A")   # Switch to sentiment
model.load_adapter("adapter_B")   # Switch to code generation
```

### 6. LoRA Training Tips

- Start with r=8 or r=16 and target Q/V projections
- Learning rate: 1e-4 to 2e-4 (higher than full fine-tuning)
- Train for 1-3 epochs on instruction data
- Use gradient accumulation if batch size is limited by memory
- Set lora_dropout=0.05 for regularization
- Monitor both training loss AND generation quality

## Code Walkthrough

**Files:**
- `lora_finetuning.py` -- Applies LoRA to a model using PEFT, shows parameter counts before/after, fine-tunes on instruction data, and saves the adapter

### lora_finetuning.py
This script demonstrates the complete LoRA workflow: load a base model, apply LoRA configuration, inspect the trainable parameter reduction, fine-tune on a small instruction dataset, compare generation quality before and after, and save the tiny adapter file. The script clearly shows the dramatic difference between full model size and adapter size.

## How to Run

```bash
cd module05_finetuning/step04_lora_practice/

# Install PEFT if needed
pip install peft

python lora_finetuning.py
```

## Exercises

1. **Rank Sweep**: Train with r=4, 8, 16, 32 on the same data. Compare final training loss and generation quality. What rank gives the best quality-per-parameter?

2. **Target Module Comparison**: Train with `["q_proj", "v_proj"]` vs `["q_proj", "k_proj", "v_proj", "o_proj"]` vs `"all-linear"`. How does targeting more layers affect quality and training time?

3. **Adapter Size Analysis**: After training, compare the saved adapter file size to the full model size. Calculate the compression ratio. How many adapters could you store in the space of one full model?

4. **Multiple Adapters**: Train two different adapters on different tasks (e.g., sentiment analysis and text summarization) on the same base model. Switch between them at inference time.

5. **Alpha Tuning**: Keep r=16 fixed and try alpha values of 8, 16, 32, 64. How does the alpha/r ratio affect training stability and final quality?

## Key Takeaway

The PEFT library makes LoRA practical with just a few lines of code. The workflow is: configure (LoraConfig) -> apply (get_peft_model) -> train -> save adapter. The adapter is tiny (10-50MB vs GB for full models), and you can swap adapters at runtime for different tasks. Start with r=16, target Q/V projections, and use a slightly higher learning rate than full fine-tuning. This is the standard way to fine-tune large language models in 2024-2025.
