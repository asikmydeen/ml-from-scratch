# Step 02: Supervised Fine-Tuning (SFT)

## Prerequisites
- Module 05, Step 01 (Transfer learning concepts)
- Module 04 (Hugging Face ecosystem)
- Understanding of causal language models (predicting next token)

## The Big Idea

A pre-trained language model knows a lot about language, but it does not know how to follow instructions. If you ask GPT-2 "What is the capital of France?", it might continue with "What is the capital of Germany? What is the capital of Spain?" because it was trained to predict the next token in web text, not to answer questions. **Supervised Fine-Tuning (SFT)** teaches a model to follow instructions by training it on examples of (instruction, response) pairs.

The process is conceptually simple: you collect a dataset of conversations where a human gives an instruction and a helpful response is provided. Then you fine-tune the model to produce those responses given those instructions. The model is still doing next-token prediction, but now the training data is specifically formatted conversations rather than raw web text. After SFT, the model learns the pattern: "when a user asks something, I should provide a helpful answer."

A critical detail is **loss masking**: during training, you only compute the loss on the **response tokens**, not the instruction tokens. The model sees the instruction as context (like a prompt at inference time), but it only gets "graded" on how well it predicts the response. This prevents the model from wasting capacity learning to reproduce instructions and focuses all learning on generating good responses.

## Key Concepts

### 1. Instruction-Response Format

```
Before SFT (raw pre-training):
  Input:  "The capital of France is"
  Model:  "a city with a population of..."  (continues the text)

After SFT:
  Input:  "### Instruction: What is the capital of France?\n### Response:"
  Model:  "The capital of France is Paris."  (answers the question)
```

The model learns this format from the training data.

### 2. Chat Templates

Modern models use structured chat templates:

```
# Llama-style:
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a helpful assistant.
<|start_header_id|>user<|end_header_id|>
What is the capital of France?
<|start_header_id|>assistant<|end_header_id|>
The capital of France is Paris.

# ChatML-style (used by many models):
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
The capital of France is Paris.<|im_end|>
```

### 3. Loss Masking

```
Token sequence:  [Instruction tokens...] [Response tokens...]

Loss mask:       [0  0  0  0  0  0  0]  [1  1  1  1  1  1]

Loss computed:   Not these ^^^^^^^^^^^^  Only these ^^^^^^^

Why? The instruction is INPUT (context). The response is OUTPUT (what we train on).
If we compute loss on instructions, the model wastes capacity memorizing them.
```

### 4. SFT Dataset Structure

```json
[
  {
    "instruction": "Summarize the following text.",
    "input": "Machine learning is a branch of AI that...",
    "output": "ML is an AI subfield where systems learn from data."
  },
  {
    "instruction": "Translate to French.",
    "input": "Hello, how are you?",
    "output": "Bonjour, comment allez-vous?"
  },
  {
    "instruction": "Write a haiku about programming.",
    "input": "",
    "output": "Code flows like water\nBugs hide in the semicolons\nStack overflow saves"
  }
]
```

### 5. Popular SFT Datasets

| Dataset         | Size    | Source                | Quality    |
|----------------|---------|----------------------|------------|
| Alpaca          | 52K     | GPT-4 generated      | Good       |
| OpenAssistant   | 160K    | Human-written         | Very good  |
| Dolly           | 15K     | Databricks employees  | Good       |
| ShareGPT        | 90K     | User-shared convos    | Variable   |
| UltraChat       | 1.5M    | GPT-3.5 generated     | Good       |
| SlimOrca        | 500K    | Filtered OpenOrca     | Very good  |

### 6. TRL Library (SFTTrainer)

The TRL (Transformer Reinforcement Learning) library provides `SFTTrainer`:

```python
from trl import SFTTrainer, SFTConfig

trainer = SFTTrainer(
    model=model,
    args=SFTConfig(
        output_dir="./sft_output",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        learning_rate=2e-5,
        max_seq_length=512,
    ),
    train_dataset=dataset,
)
trainer.train()
```

SFTTrainer handles: chat template formatting, loss masking on prompts, packing multiple examples into one sequence, and all the standard Trainer features.

### 7. Training Hyperparameters for SFT

| Parameter          | Typical Value    | Notes                                |
|-------------------|-----------------|---------------------------------------|
| Learning rate     | 1e-5 to 5e-5    | Lower than classification fine-tuning |
| Epochs            | 1-3              | More epochs can cause overfitting     |
| Batch size        | 4-16             | Limited by GPU memory                 |
| Max seq length    | 512-2048         | Longer = more memory, better context  |
| Warmup ratio      | 0.03-0.1         | Gentle start                          |
| Weight decay      | 0.0-0.01         | Light regularization                  |
| Gradient accum    | 4-16             | Simulates larger batch size           |

## Code Walkthrough

**Files:**
- `prepare_sft_data.py` -- Takes a raw dataset, formats it for SFT with proper chat templates, handles instruction/input/output formatting, and saves in the right format
- `sft_training.py` -- Fine-tunes a small model on instruction data using TRL's SFTTrainer with loss masking and proper configuration

### prepare_sft_data.py
This script shows how to prepare data for SFT. It takes raw instruction-response pairs, formats them using chat templates, handles edge cases (empty inputs, multi-turn conversations), and saves the formatted dataset. Understanding data preparation is critical because garbage data leads to garbage models.

### sft_training.py
This script runs the actual SFT training. It loads a small model, applies the SFTTrainer with proper configuration, and trains on formatted instruction data. It shows training loss, generates sample outputs before and after training, and saves the fine-tuned model.

## How to Run

```bash
cd module05_finetuning/step02_supervised_finetuning/

# First, prepare the dataset
python prepare_sft_data.py

# Then, run SFT training
python sft_training.py
```

## Exercises

1. **Data Quality**: Create 50 instruction-response pairs by hand for a specific domain (e.g., cooking, coding, math). Format them for SFT. Quality of the data matters more than quantity.

2. **Template Comparison**: Format the same dataset with different chat templates (Alpaca, ChatML, Llama). Does the template choice affect training? Generate outputs with each and compare.

3. **Loss Masking Impact**: Train once with loss masking (only compute loss on responses) and once without (compute loss on everything). Compare the models' generation quality. Does loss masking matter?

4. **Epoch Experiment**: Train for 1, 3, 5, and 10 epochs on the same data. At what point does the model start overfitting (memorizing training examples instead of generalizing)?

5. **Data Scaling**: Train with 100, 500, 2000, and 10000 examples. Plot training loss and generation quality. How many examples do you need for a noticeable improvement?

## Key Takeaway

Supervised Fine-Tuning transforms a raw language model into an instruction-following assistant. The key ingredients are: a dataset of (instruction, response) pairs, proper chat template formatting, loss masking so the model only trains on response generation, and careful hyperparameter selection (low learning rate, few epochs). The TRL library's SFTTrainer handles the tricky details, letting you focus on data quality -- which is ultimately the most important factor in SFT success.
