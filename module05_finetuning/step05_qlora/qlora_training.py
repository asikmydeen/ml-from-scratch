"""
Module 05, Step 05: QLoRA Training
===================================

QLoRA = 4-bit quantized base model + LoRA adapters
This makes fine-tuning large models possible on consumer GPUs.

  1. Load model in 4-bit (NF4) -- huge memory savings
  2. Apply LoRA adapters (in bf16)
  3. Train (only LoRA params get gradients)
  4. Compare memory with full fine-tuning
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from datasets import Dataset
import os
import time

# =====================================================================
# Setup
# =====================================================================

print("=" * 70)
print("QLoRA Training: 4-bit Base Model + LoRA Adapters")
print("=" * 70)

if not torch.cuda.is_available():
    print("\n  ERROR: QLoRA requires a CUDA GPU (bitsandbytes needs CUDA).")
    print("  This script demonstrates the concepts but cannot run on CPU.")
    print("  On CPU, refer to steps 03-04 for standard LoRA training.")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
if device == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1e9
    print(f"GPU: {gpu_name}")
    print(f"GPU Memory: {gpu_mem:.1f} GB")

# Try to use Gemma 2B (good quality), fall back to GPT-2
MODEL_CHOICES = [
    "google/gemma-2-2b",
    "gpt2",
]

# =====================================================================
# PART 1: Memory Comparison -- fp16 vs 4-bit
# =====================================================================

print("\n" + "=" * 70)
print("PART 1: Memory Comparison (fp16 vs 4-bit)")
print("=" * 70)

if device == "cuda":
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # First, show fp16 memory usage
    for model_name in MODEL_CHOICES:
        try:
            print(f"\n--- Loading {model_name} in fp16 ---")
            torch.cuda.empty_cache()
            mem_before = torch.cuda.memory_allocated() / 1e9

            model_fp16 = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto",
            )

            mem_after = torch.cuda.memory_allocated() / 1e9
            fp16_mem = mem_after - mem_before
            total_params = sum(p.numel() for p in model_fp16.parameters())

            print(f"  Parameters: {total_params:,}")
            print(f"  GPU Memory (fp16): {fp16_mem:.2f} GB")

            del model_fp16
            torch.cuda.empty_cache()

            # Now load in 4-bit
            print(f"\n--- Loading {model_name} in 4-bit (NF4) ---")
            mem_before = torch.cuda.memory_allocated() / 1e9

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )

            model_4bit = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map="auto",
            )

            mem_after = torch.cuda.memory_allocated() / 1e9
            int4_mem = mem_after - mem_before

            print(f"  GPU Memory (4-bit): {int4_mem:.2f} GB")
            print(f"  Memory savings: {fp16_mem / max(int4_mem, 0.01):.1f}x less memory!")
            print(f"  Saved: {fp16_mem - int4_mem:.2f} GB")

            # Keep this model for training
            SELECTED_MODEL = model_name
            break

        except Exception as e:
            print(f"  Failed: {e}")
            if 'model_4bit' in dir():
                del model_4bit
            torch.cuda.empty_cache()
            continue

else:
    print("\n  Skipping memory comparison (no GPU)")
    print("  Loading GPT-2 for demonstration...")
    SELECTED_MODEL = "gpt2"
    model_4bit = AutoModelForCausalLM.from_pretrained(SELECTED_MODEL)
    total_params = sum(p.numel() for p in model_4bit.parameters())

# =====================================================================
# PART 2: Apply LoRA on Top of Quantized Model
# =====================================================================

print("\n" + "=" * 70)
print("PART 2: Applying LoRA to 4-bit Model")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(SELECTED_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    model_4bit.config.pad_token_id = model_4bit.config.eos_token_id

try:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType

    # Prepare model for k-bit training
    # This handles gradient checkpointing and layer norm conversion
    model_4bit = prepare_model_for_kbit_training(model_4bit)

    # Determine target modules based on model architecture
    if "gemma" in SELECTED_MODEL:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    elif "gpt2" in SELECTED_MODEL:
        target_modules = ["c_attn", "c_proj"]
    else:
        target_modules = ["q_proj", "v_proj"]

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model_4bit, lora_config)

    print(f"\nQLoRA Configuration:")
    print(f"  Base model: {SELECTED_MODEL} (4-bit NF4)")
    print(f"  LoRA rank: {lora_config.r}")
    print(f"  LoRA alpha: {lora_config.lora_alpha}")
    print(f"  Target modules: {target_modules}")

    # Parameter breakdown
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\n  Total parameters:     {total:,}")
    print(f"  Trainable (LoRA):     {trainable:,} ({trainable/total*100:.2f}%)")
    print(f"  Frozen (4-bit base):  {total - trainable:,} ({(total-trainable)/total*100:.2f}%)")

    model.print_trainable_parameters()

    if device == "cuda":
        mem_with_lora = torch.cuda.memory_allocated() / 1e9
        print(f"\n  GPU memory with LoRA: {mem_with_lora:.2f} GB")

    HAS_PEFT = True

except ImportError:
    print("\n  PEFT not installed. Install with: pip install peft")
    model = model_4bit
    HAS_PEFT = False

# =====================================================================
# PART 3: QLoRA Training
# =====================================================================

print("\n" + "=" * 70)
print("PART 3: QLoRA Training")
print("=" * 70)

# Training data
training_texts = [
    "### Instruction:\nWhat is machine learning?\n\n### Response:\nMachine learning is a branch of AI where computers learn patterns from data instead of being explicitly programmed. Systems improve through experience.",
    "### Instruction:\nExplain quantum computing.\n\n### Response:\nQuantum computing uses quantum bits (qubits) that can be 0, 1, or both simultaneously. This parallelism lets quantum computers solve certain problems exponentially faster than classical computers.",
    "### Instruction:\nWhat is blockchain?\n\n### Response:\nBlockchain is a distributed ledger technology where transactions are recorded in blocks linked together cryptographically. It enables secure, transparent record-keeping without a central authority.",
    "### Instruction:\nDefine neural network.\n\n### Response:\nA neural network is a computing system of interconnected nodes organized in layers. Data flows through these layers, with connections adjusted during training to recognize patterns and make predictions.",
    "### Instruction:\nWhat is cloud computing?\n\n### Response:\nCloud computing delivers computing services over the internet: servers, storage, databases, networking, software. Users pay for what they use, avoiding the cost of owning and maintaining physical infrastructure.",
    "### Instruction:\nExplain photosynthesis.\n\n### Response:\nPhotosynthesis is the process by which plants convert sunlight, water, and carbon dioxide into glucose and oxygen. It occurs in chloroplasts using chlorophyll, the green pigment.",
    "### Instruction:\nWhat is an algorithm?\n\n### Response:\nAn algorithm is a precise sequence of steps to solve a problem. In computing, algorithms define how data is processed, from simple sorting to complex machine learning.",
    "### Instruction:\nDescribe the water cycle.\n\n### Response:\nThe water cycle circulates water through Earth's systems: evaporation from water bodies, condensation into clouds, precipitation as rain or snow, and collection back into rivers and oceans.",
] * 4  # Repeat for more training data

train_dataset = Dataset.from_dict({"text": training_texts})
print(f"Training examples: {len(train_dataset)}")

if HAS_PEFT:
    try:
        from trl import SFTTrainer, SFTConfig

        training_args = SFTConfig(
            output_dir="./qlora_output",
            num_train_epochs=3,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,  # Effective batch size = 8
            learning_rate=2e-4,
            warmup_ratio=0.03,
            logging_steps=5,
            max_seq_length=256,
            save_strategy="no",
            optim="paged_adamw_8bit",  # Paged optimizer (part of QLoRA recipe)
            bf16=device == "cuda" and torch.cuda.is_bf16_supported(),
            fp16=device == "cuda" and not torch.cuda.is_bf16_supported(),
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

        print(f"\nTraining with QLoRA:")
        print(f"  Optimizer: paged_adamw_8bit (part of QLoRA recipe)")
        print(f"  Batch size: 2 x 4 accumulation = 8 effective")
        print(f"  Learning rate: 2e-4")

        if device == "cuda":
            mem_before_train = torch.cuda.memory_allocated() / 1e9

        start_time = time.time()
        result = trainer.train()
        train_time = time.time() - start_time

        if device == "cuda":
            mem_peak = torch.cuda.max_memory_allocated() / 1e9
            print(f"\n  Peak GPU memory during training: {mem_peak:.2f} GB")

        print(f"  Training time: {train_time:.1f}s")
        print(f"  Final loss: {result.training_loss:.4f}")

        model = trainer.model

    except ImportError:
        print("  TRL not installed for training. Skipping training step.")

# =====================================================================
# PART 4: Test the QLoRA Model
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 4: Testing QLoRA Model")
print("=" * 70)

test_prompts = [
    "### Instruction:\nWhat is artificial intelligence?\n\n### Response:\n",
    "### Instruction:\nExplain how the internet works.\n\n### Response:\n",
    "### Instruction:\nWhat is DNA?\n\n### Response:\n",
]

for prompt in test_prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=80, do_sample=True,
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
# PART 5: Save Adapter
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 5: Saving QLoRA Adapter")
print("=" * 70)

adapter_path = "./qlora_output/adapter"
if HAS_PEFT:
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)

    print(f"\nAdapter saved to: {adapter_path}")
    total_size = 0
    for f in sorted(os.listdir(adapter_path)):
        size = os.path.getsize(os.path.join(adapter_path, f))
        total_size += size
        print(f"  {f:40s}  {size / 1e6:.2f} MB")
    print(f"  {'TOTAL':40s}  {total_size / 1e6:.2f} MB")

# =====================================================================
# PART 6: Memory Summary
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 6: QLoRA Memory Summary")
print("=" * 70)

if device == "cuda":
    print(f"""
  GPU: {gpu_name} ({gpu_mem:.0f} GB)

  Memory usage:
    Model (4-bit):    ~{int4_mem if 'int4_mem' in dir() else '?'} GB
    + LoRA adapters:  ~0.05 GB
    Peak training:    ~{mem_peak if 'mem_peak' in dir() else '?'} GB

  Compared to full fine-tuning:
    Model (fp16):     ~{fp16_mem if 'fp16_mem' in dir() else '?'} GB
    + Gradients:      ~same as model
    + Optimizer:      ~2x model (Adam)
    Estimated total:  ~{fp16_mem * 4 if 'fp16_mem' in dir() else '?'} GB

  QLoRA makes this possible on a {gpu_mem:.0f}GB GPU!
""")

print(f"""
QLoRA Recipe Summary:
  1. BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")
  2. prepare_model_for_kbit_training(model)
  3. LoraConfig(r=16, target_modules=[...])
  4. SFTTrainer(optim="paged_adamw_8bit", ...)
  5. Save adapter (tiny file, ~10-50MB)

  The base model stays in 4-bit (frozen).
  Only the LoRA params (bf16) are trained.
  Result: 10x memory reduction vs full fine-tuning.
""")

print("=" * 70)
print("DONE!")
print("=" * 70)
