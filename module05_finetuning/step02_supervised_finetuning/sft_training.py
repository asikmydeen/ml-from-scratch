"""
Module 05, Step 02: Supervised Fine-Tuning with TRL
====================================================

Fine-tune a language model to follow instructions using SFTTrainer.
This demonstrates:
  1. Loading a pre-trained causal LM
  2. Preparing instruction data
  3. Training with SFTTrainer (handles loss masking)
  4. Comparing before/after generation quality
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset
import time

# =====================================================================
# Setup
# =====================================================================

print("=" * 70)
print("Supervised Fine-Tuning (SFT) with TRL")
print("=" * 70)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# We use GPT-2 for this demo (small enough to train quickly)
# In practice, you'd use Gemma 2B, Llama 3 8B, etc.
MODEL_NAME = "gpt2"

# =====================================================================
# PART 1: Load Model and Tokenizer
# =====================================================================

print("\n" + "=" * 70)
print("PART 1: Loading Pre-trained Model")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# GPT-2 doesn't have a pad token; set it to eos
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = model.config.eos_token_id

total_params = sum(p.numel() for p in model.parameters())
print(f"\nModel: {MODEL_NAME}")
print(f"Parameters: {total_params:,}")
print(f"Vocab size: {tokenizer.vocab_size:,}")

# =====================================================================
# PART 2: Test BEFORE fine-tuning
# =====================================================================

print("\n" + "=" * 70)
print("PART 2: Generation BEFORE SFT (raw pre-trained model)")
print("=" * 70)

test_prompts = [
    "### Instruction:\nWhat is machine learning?\n\n### Response:\n",
    "### Instruction:\nWrite a haiku about programming.\n\n### Response:\n",
    "### Instruction:\nExplain gravity in simple terms.\n\n### Response:\n",
]

model.to(device)

print("\nBefore SFT, the model doesn't know how to follow instructions:")
for prompt in test_prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=60,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = text[len(prompt):].strip()
    instruction = prompt.split("### Instruction:\n")[1].split("\n")[0]
    print(f"\n  Q: {instruction}")
    print(f"  A: {response[:150]}...")

# Move back to CPU for training setup
model.to("cpu")

# =====================================================================
# PART 3: Prepare SFT Training Data
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 3: Preparing Training Data")
print("=" * 70)

# Instruction-response training examples
training_examples = [
    {"instruction": "What is machine learning?", "input": "", "output": "Machine learning is a branch of artificial intelligence where computers learn patterns from data instead of being explicitly programmed. The system improves its performance through experience."},
    {"instruction": "Explain what a neural network is.", "input": "", "output": "A neural network is a computing system inspired by the human brain. It consists of interconnected nodes organized in layers that process information and learn to recognize patterns in data."},
    {"instruction": "What is the capital of France?", "input": "", "output": "The capital of France is Paris. It is the largest city in France and serves as the country's political, economic, and cultural center."},
    {"instruction": "Write a haiku about programming.", "input": "", "output": "Lines of code compile\nBugs emerge from shadowed depths\nDebugger reveals"},
    {"instruction": "Summarize the following text.", "input": "Python was created by Guido van Rossum and first released in 1991. It emphasizes code readability with significant whitespace.", "output": "Python is a readable programming language created by Guido van Rossum in 1991, known for its use of significant whitespace."},
    {"instruction": "Explain gravity in simple terms.", "input": "", "output": "Gravity is the force that pulls objects toward each other. The Earth's gravity keeps us on the ground and causes things to fall when dropped. The heavier an object, the stronger its gravitational pull."},
    {"instruction": "What are the primary colors?", "input": "", "output": "The primary colors are red, blue, and yellow. These colors cannot be created by mixing other colors together, but they can be combined to create all other colors."},
    {"instruction": "Convert Celsius to Fahrenheit.", "input": "100 degrees Celsius", "output": "100 degrees Celsius equals 212 degrees Fahrenheit. The conversion formula is F = (C * 9/5) + 32, so F = (100 * 9/5) + 32 = 180 + 32 = 212."},
    {"instruction": "What is photosynthesis?", "input": "", "output": "Photosynthesis is the process by which plants convert sunlight, water, and carbon dioxide into glucose and oxygen. It takes place in chloroplasts using chlorophyll, the green pigment in leaves."},
    {"instruction": "List three benefits of exercise.", "input": "", "output": "Three benefits of exercise are:\n1. Improved cardiovascular health - strengthens the heart and improves circulation\n2. Better mental health - reduces stress, anxiety, and depression through endorphin release\n3. Weight management - burns calories and builds muscle, increasing metabolism"},
    {"instruction": "What is an algorithm?", "input": "", "output": "An algorithm is a step-by-step set of instructions for solving a problem or completing a task. In computing, algorithms are the foundation of all programs, defining the exact sequence of operations the computer should perform."},
    {"instruction": "Explain the water cycle.", "input": "", "output": "The water cycle describes how water moves continuously through Earth's systems. Water evaporates from oceans and lakes, rises to form clouds (condensation), falls as rain or snow (precipitation), and flows back to bodies of water through rivers and underground streams."},
    {"instruction": "What is DNA?", "input": "", "output": "DNA (deoxyribonucleic acid) is the molecule that carries genetic instructions for all living organisms. It has a double helix structure and contains the code that determines traits like eye color, height, and susceptibility to certain diseases."},
    {"instruction": "Write a short poem about the ocean.", "input": "", "output": "Waves crash upon the shore so wide,\nSalt and foam on every tide,\nDeep blue waters, endless sea,\nHolding ancient mystery."},
    {"instruction": "Explain what an API is.", "input": "", "output": "An API (Application Programming Interface) is a set of rules that allows different software applications to communicate with each other. It defines what requests can be made, what data formats to use, and what responses to expect, acting as a bridge between different systems."},
    # Repeat variations to give the model more examples
    {"instruction": "What is deep learning?", "input": "", "output": "Deep learning is a subset of machine learning that uses neural networks with many layers (deep architectures) to learn from large amounts of data. It excels at tasks like image recognition, natural language processing, and speech recognition."},
    {"instruction": "Define artificial intelligence.", "input": "", "output": "Artificial intelligence (AI) is the simulation of human intelligence by computer systems. It includes capabilities like learning from experience, understanding language, recognizing patterns, and making decisions."},
    {"instruction": "What is the speed of light?", "input": "", "output": "The speed of light in a vacuum is approximately 299,792,458 meters per second (about 186,282 miles per second). This is the fastest speed at which information or matter can travel in the universe."},
    {"instruction": "Explain what a database is.", "input": "", "output": "A database is an organized collection of structured data stored electronically. It allows efficient storage, retrieval, and manipulation of data. Common types include relational databases (SQL) and document databases (NoSQL)."},
    {"instruction": "What is the Pythagorean theorem?", "input": "", "output": "The Pythagorean theorem states that in a right triangle, the square of the hypotenuse (the longest side) equals the sum of squares of the other two sides: a^2 + b^2 = c^2. For example, a triangle with sides 3 and 4 has a hypotenuse of 5."},
]

# Format for SFT
def format_example(example):
    if example["input"]:
        text = (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Input:\n{example['input']}\n\n"
            f"### Response:\n{example['output']}"
        )
    else:
        text = (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Response:\n{example['output']}"
        )
    return {"text": text}

formatted = [format_example(ex) for ex in training_examples]
train_dataset = Dataset.from_list(formatted)

print(f"Training examples: {len(train_dataset)}")
print(f"\nExample formatted text:")
print(train_dataset[0]["text"][:300])
print("...")

# =====================================================================
# PART 4: SFT Training
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 4: Running SFT Training")
print("=" * 70)

# Try to use TRL's SFTTrainer (the recommended way)
try:
    from trl import SFTTrainer, SFTConfig

    print("\nUsing TRL SFTTrainer")

    training_args = SFTConfig(
        output_dir="./sft_output",
        num_train_epochs=5,          # More epochs since small dataset
        per_device_train_batch_size=4,
        learning_rate=5e-5,
        warmup_ratio=0.1,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        max_seq_length=256,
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

    print(f"\nTraining configuration:")
    print(f"  Epochs: {training_args.num_train_epochs}")
    print(f"  Batch size: {training_args.per_device_train_batch_size}")
    print(f"  Learning rate: {training_args.learning_rate}")
    print(f"  Max seq length: {training_args.max_seq_length}")

    print(f"\nStarting training...")
    start_time = time.time()
    train_result = trainer.train()
    train_time = time.time() - start_time

    print(f"\n  Training complete!")
    print(f"  Time: {train_time:.1f}s ({train_time/60:.1f} min)")
    print(f"  Final loss: {train_result.training_loss:.4f}")

    # Get the trained model
    model = trainer.model

except ImportError:
    print("\nTRL not installed. Using manual training loop instead.")
    print("Install TRL with: pip install trl")
    print("\nFalling back to manual SFT training loop...\n")

    # Manual SFT training loop (educational -- shows what SFTTrainer does)
    from torch.utils.data import DataLoader

    # Tokenize the dataset
    def tokenize_for_training(examples):
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            max_length=256,
            padding="max_length",
            return_tensors=None,
        )
        # For causal LM, labels = input_ids (shifted internally by the model)
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    tokenized_dataset = train_dataset.map(tokenize_for_training, batched=True)
    tokenized_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    dataloader = DataLoader(tokenized_dataset, batch_size=4, shuffle=True)

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)

    print(f"Starting manual training loop...")
    start_time = time.time()

    for epoch in range(5):
        model.train()
        total_loss = 0
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"  Epoch {epoch + 1}/5, Loss: {avg_loss:.4f}")

    train_time = time.time() - start_time
    print(f"\n  Training complete! Time: {train_time:.1f}s")

# =====================================================================
# PART 5: Test AFTER fine-tuning
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 5: Generation AFTER SFT")
print("=" * 70)

model.to(device)

print("\nAfter SFT, the model should follow instructions better:")
for prompt in test_prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.pad_token_id,
        )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = text[len(prompt):].strip()
    # Clean up: stop at next instruction marker
    if "### Instruction:" in response:
        response = response[:response.index("### Instruction:")].strip()
    instruction = prompt.split("### Instruction:\n")[1].split("\n")[0]
    print(f"\n  Q: {instruction}")
    print(f"  A: {response[:200]}...")

# Test with novel instructions (not in training data)
print(f"\n\n--- Novel Instructions (not in training data) ---")
novel_prompts = [
    "### Instruction:\nWhat is the largest planet in our solar system?\n\n### Response:\n",
    "### Instruction:\nExplain what a compiler does.\n\n### Response:\n",
    "### Instruction:\nName three types of renewable energy.\n\n### Response:\n",
]

for prompt in novel_prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.pad_token_id,
        )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = text[len(prompt):].strip()
    if "### Instruction:" in response:
        response = response[:response.index("### Instruction:")].strip()
    instruction = prompt.split("### Instruction:\n")[1].split("\n")[0]
    print(f"\n  Q: {instruction}")
    print(f"  A: {response[:200]}...")

# =====================================================================
# PART 6: Save the Model
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 6: Saving the Fine-Tuned Model")
print("=" * 70)

save_path = "./sft_output/final_model"
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
print(f"\nModel saved to: {save_path}")

# List saved files
import os
print(f"\nSaved files:")
for f in sorted(os.listdir(save_path)):
    size = os.path.getsize(os.path.join(save_path, f))
    print(f"  {f:40s}  {size / 1e6:.1f} MB")

print(f"""
Notes:
  - GPT-2 is a small model (124M params), so SFT quality is limited
  - With a larger model (Gemma 2B, Llama 3 8B), results would be much better
  - We used only {len(training_examples)} examples. Real SFT uses 10K-100K+
  - The model learned the instruction format, which is the key achievement
  - Quality improves with: more data, larger models, better data quality
""")

print("=" * 70)
print("DONE!")
print("=" * 70)
