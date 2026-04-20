"""
Module 05, Step 04: LoRA Fine-Tuning with PEFT
===============================================

Apply LoRA to a real model and fine-tune it:
  1. Load base model
  2. Apply LoRA configuration
  3. Inspect parameter reduction
  4. Fine-tune on instruction data
  5. Compare before/after generation
  6. Save the tiny adapter
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset
import os
import time

# =====================================================================
# Setup
# =====================================================================

print("=" * 70)
print("LoRA Fine-Tuning with PEFT Library")
print("=" * 70)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

MODEL_NAME = "gpt2"  # Small model for demo; use Gemma 2B in practice

# =====================================================================
# PART 1: Load Base Model
# =====================================================================

print("\n" + "=" * 70)
print("PART 1: Loading Base Model")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = model.config.eos_token_id

total_params = sum(p.numel() for p in model.parameters())
print(f"\nBase model: {MODEL_NAME}")
print(f"Total parameters: {total_params:,}")
print(f"Model size (fp32): {total_params * 4 / 1e9:.2f} GB")
print(f"Model size (fp16): {total_params * 2 / 1e9:.2f} GB")

# Show model layer names (to know what we can target with LoRA)
print(f"\n--- Model layers (for target_modules selection) ---")
linear_layers = set()
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear):
        # Extract the layer type name (e.g., "c_attn", "c_proj")
        layer_name = name.split(".")[-1]
        linear_layers.add(layer_name)
        if len(linear_layers) <= 8:
            print(f"  {name:50s}  shape=({module.in_features}, {module.out_features})")

print(f"\n  Unique linear layer names: {sorted(linear_layers)}")
print(f"  These are valid values for target_modules")

# =====================================================================
# PART 2: Apply LoRA
# =====================================================================

print("\n" + "=" * 70)
print("PART 2: Applying LoRA Configuration")
print("=" * 70)

try:
    from peft import LoraConfig, get_peft_model, TaskType

    # Configure LoRA
    lora_config = LoraConfig(
        r=16,                          # Rank (main hyperparameter)
        lora_alpha=32,                 # Scaling factor (usually 2*r)
        target_modules=["c_attn"],     # GPT-2's attention projection
        lora_dropout=0.05,             # Dropout for regularization
        bias="none",                   # Don't train bias terms
        task_type=TaskType.CAUSAL_LM,  # We're doing text generation
    )

    print(f"\nLoRA Configuration:")
    print(f"  Rank (r): {lora_config.r}")
    print(f"  Alpha: {lora_config.lora_alpha}")
    print(f"  Scaling (alpha/r): {lora_config.lora_alpha / lora_config.r}")
    print(f"  Target modules: {lora_config.target_modules}")
    print(f"  Dropout: {lora_config.lora_dropout}")

    # Apply LoRA to the model
    model = get_peft_model(model, lora_config)

    # Count parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    frozen_params = all_params - trainable_params

    print(f"\n--- Parameter Comparison ---")
    print(f"  Total parameters:     {all_params:>12,}")
    print(f"  Frozen parameters:    {frozen_params:>12,} ({frozen_params/all_params*100:.1f}%)")
    print(f"  Trainable (LoRA):     {trainable_params:>12,} ({trainable_params/all_params*100:.2f}%)")
    print(f"  Reduction:            {(1 - trainable_params/all_params) * 100:.2f}%")
    print(f"\n  Memory for training:")
    print(f"    Full fine-tuning:   ~{all_params * 8 / 1e9:.2f} GB (weights + grads + optimizer)")
    print(f"    LoRA fine-tuning:   ~{trainable_params * 8 / 1e6:.1f} MB (only adapter params)")

    # Show LoRA layers
    print(f"\n--- LoRA Layers ---")
    model.print_trainable_parameters()

    HAS_PEFT = True

except ImportError:
    print("\nPEFT not installed. Install with: pip install peft")
    print("Continuing with a manual LoRA simulation...\n")
    HAS_PEFT = False

    # Manual LoRA-like approach (for learning without PEFT)
    class ManualLoRA(torch.nn.Module):
        """Simple LoRA wrapper for educational purposes."""
        def __init__(self, base_model, r=16, alpha=32):
            super().__init__()
            self.base_model = base_model
            # Freeze base model
            for param in base_model.parameters():
                param.requires_grad = False
            self.r = r
            self.alpha = alpha

        def forward(self, **kwargs):
            return self.base_model(**kwargs)

        def generate(self, **kwargs):
            return self.base_model.generate(**kwargs)

        def parameters(self):
            return self.base_model.parameters()

        def train(self, mode=True):
            self.base_model.train(mode)
            return self

    model = ManualLoRA(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    print(f"  Manual frozen model: {trainable_params} trainable params")

# =====================================================================
# PART 3: Test BEFORE LoRA Training
# =====================================================================

print("\n" + "=" * 70)
print("PART 3: Generation BEFORE LoRA Training")
print("=" * 70)

model.to(device)

test_prompts = [
    "### Instruction:\nWhat is machine learning?\n\n### Response:\n",
    "### Instruction:\nExplain gravity simply.\n\n### Response:\n",
]

print("\nBefore LoRA training:")
for prompt in test_prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=50, do_sample=True,
            temperature=0.7, pad_token_id=tokenizer.pad_token_id,
        )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = text[len(prompt):].strip()[:150]
    instruction = prompt.split("### Instruction:\n")[1].split("\n")[0]
    print(f"\n  Q: {instruction}")
    print(f"  A: {response}...")

# =====================================================================
# PART 4: Prepare Training Data and Train
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 4: LoRA Training")
print("=" * 70)

# Training data (same format as SFT)
training_examples = [
    "### Instruction:\nWhat is machine learning?\n\n### Response:\nMachine learning is a branch of AI where computers learn patterns from data instead of being explicitly programmed.",
    "### Instruction:\nExplain gravity simply.\n\n### Response:\nGravity is the force that pulls objects toward each other. Earth's gravity keeps us on the ground.",
    "### Instruction:\nWhat is photosynthesis?\n\n### Response:\nPhotosynthesis is how plants convert sunlight, water, and CO2 into glucose and oxygen using chlorophyll.",
    "### Instruction:\nDefine an algorithm.\n\n### Response:\nAn algorithm is a step-by-step set of instructions for solving a specific problem or completing a task.",
    "### Instruction:\nWhat are the primary colors?\n\n### Response:\nThe primary colors are red, blue, and yellow. They cannot be made by mixing other colors together.",
    "### Instruction:\nExplain what DNA is.\n\n### Response:\nDNA is the molecule that carries genetic instructions for all living organisms, structured as a double helix.",
    "### Instruction:\nWhat is the speed of light?\n\n### Response:\nThe speed of light is approximately 299,792,458 meters per second in a vacuum.",
    "### Instruction:\nExplain the water cycle.\n\n### Response:\nWater evaporates from oceans, rises to form clouds, falls as precipitation, and flows back to water bodies.",
    "### Instruction:\nWhat is an API?\n\n### Response:\nAn API is a set of rules allowing software applications to communicate with each other, defining requests and responses.",
    "### Instruction:\nDefine deep learning.\n\n### Response:\nDeep learning uses neural networks with many layers to learn from large datasets, excelling at pattern recognition tasks.",
]

# Repeat to create more training examples
training_examples = training_examples * 3  # 30 examples total

train_dataset = Dataset.from_dict({"text": training_examples})
print(f"Training examples: {len(train_dataset)}")

if HAS_PEFT:
    # Use TRL SFTTrainer with LoRA
    try:
        from trl import SFTTrainer, SFTConfig

        training_args = SFTConfig(
            output_dir="./lora_output",
            num_train_epochs=5,
            per_device_train_batch_size=4,
            learning_rate=2e-4,  # Higher lr for LoRA (2e-4 vs 2e-5 for full)
            warmup_ratio=0.1,
            logging_steps=5,
            max_seq_length=256,
            save_strategy="no",
            bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
            report_to="none",
            seed=42,
            dataset_text_field="text",
        )

        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
        )

        print(f"\nStarting LoRA training...")
        print(f"  Learning rate: 2e-4 (higher than full fine-tuning)")
        start_time = time.time()
        result = trainer.train()
        train_time = time.time() - start_time
        print(f"\n  Training complete in {train_time:.1f}s")
        print(f"  Final loss: {result.training_loss:.4f}")

        model = trainer.model

    except ImportError:
        print("TRL not installed. Using manual training loop.")
        # Fallback manual loop
        from torch.utils.data import DataLoader

        def tokenize_batch(examples):
            tok = tokenizer(examples["text"], truncation=True, max_length=256, padding="max_length")
            tok["labels"] = tok["input_ids"].copy()
            return tok

        tokenized = train_dataset.map(tokenize_batch, batched=True)
        tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
        loader = DataLoader(tokenized, batch_size=4, shuffle=True)

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=2e-4
        )

        print(f"\nStarting manual LoRA training...")
        start_time = time.time()
        for epoch in range(5):
            model.train()
            total_loss = 0
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                total_loss += loss.item()
            print(f"  Epoch {epoch+1}/5, Loss: {total_loss/len(loader):.4f}")
        train_time = time.time() - start_time
        print(f"  Training complete in {train_time:.1f}s")

else:
    print("\nSkipping training (PEFT not available).")

# =====================================================================
# PART 5: Test AFTER LoRA Training
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 5: Generation AFTER LoRA Training")
print("=" * 70)

model.to(device)

print("\nAfter LoRA training:")
for prompt in test_prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=60, do_sample=True,
            temperature=0.7, repetition_penalty=1.2,
            pad_token_id=tokenizer.pad_token_id,
        )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = text[len(prompt):].strip()[:200]
    if "### Instruction:" in response:
        response = response[:response.index("### Instruction:")].strip()
    instruction = prompt.split("### Instruction:\n")[1].split("\n")[0]
    print(f"\n  Q: {instruction}")
    print(f"  A: {response}")

# =====================================================================
# PART 6: Save the Adapter
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 6: Saving the LoRA Adapter")
print("=" * 70)

adapter_path = "./lora_output/adapter"

if HAS_PEFT:
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)

    print(f"\nAdapter saved to: {adapter_path}")
    print(f"\nSaved files:")
    total_adapter_size = 0
    for f in sorted(os.listdir(adapter_path)):
        size = os.path.getsize(os.path.join(adapter_path, f))
        total_adapter_size += size
        print(f"  {f:40s}  {size / 1e6:.2f} MB")

    # Compare sizes
    full_model_size = total_params * 4  # fp32
    print(f"\n--- Size Comparison ---")
    print(f"  Full model (fp32): {full_model_size / 1e6:.1f} MB")
    print(f"  Full model (fp16): {full_model_size / 2 / 1e6:.1f} MB")
    print(f"  LoRA adapter:      {total_adapter_size / 1e6:.1f} MB")
    print(f"  Compression ratio: {full_model_size / max(total_adapter_size, 1):.0f}x smaller!")
    print(f"\n  You could store {int(full_model_size / max(total_adapter_size, 1))} different adapters")
    print(f"  in the space of one full model!")

    # Show how to load the adapter later
    print(f"\n--- How to Load the Adapter Later ---")
    print(f"""
  from transformers import AutoModelForCausalLM
  from peft import PeftModel

  # Load base model
  base = AutoModelForCausalLM.from_pretrained("{MODEL_NAME}")

  # Load LoRA adapter on top
  model = PeftModel.from_pretrained(base, "{adapter_path}")

  # Or merge for faster inference (no PEFT dependency needed)
  model = model.merge_and_unload()
  model.save_pretrained("merged_model/")
""")
else:
    model.base_model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"\nSaved full model (PEFT not available for adapter-only save)")

print("=" * 70)
print("DONE!")
print("=" * 70)
