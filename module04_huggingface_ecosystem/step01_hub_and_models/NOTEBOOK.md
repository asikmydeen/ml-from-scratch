# Step 01: The Hugging Face Hub and Models

## Prerequisites
- Basic Python (installing packages, importing libraries)
- Understanding of what a neural network is (Module 01-02)
- Knowing what a "model" does (takes input, produces output)

## The Big Idea

Hugging Face Hub is the **GitHub of machine learning**. Just as developers share code on GitHub, ML researchers and companies share trained models on the Hugging Face Hub (huggingface.co). As of 2025, there are over 800,000 models on the Hub, covering everything from text generation to image classification to speech recognition.

Why does this matter? Training a large language model from scratch costs millions of dollars in compute. But downloading a pre-trained model from the Hub is free and takes minutes. This democratization of AI is one of the most important developments in the field -- anyone with a laptop can now use state-of-the-art models that took months of GPU time to create.

The Hub is not just a file hosting service. Each model comes with a **model card** (documentation explaining what the model does, how it was trained, its limitations), version control (like git), an API for easy downloading, and often a live demo you can try in your browser. Understanding how to navigate the Hub, pick the right model for your task, and load it into your code is the first essential skill for working with modern ML.

## Key Concepts

### 1. Model Naming Convention

Every model on the Hub follows the pattern `organization/model-name`:

```
google/gemma-2-2b          -- Google's Gemma 2 model, 2 billion parameters
meta-llama/Llama-3.2-3B    -- Meta's Llama 3.2, 3 billion parameters
microsoft/phi-4            -- Microsoft's Phi-4 model
mistralai/Mistral-7B-v0.3  -- Mistral AI's 7 billion parameter model
Qwen/Qwen2.5-7B           -- Alibaba's Qwen 2.5, 7 billion parameters
distilbert/distilbert-base-uncased -- DistilBERT (smaller BERT)
```

The organization (before the `/`) tells you who made it. The model name (after the `/`) usually encodes: the model family, the size, and sometimes the variant (base, instruct, chat, etc.).

### 2. Model Types by Task

Models are organized by what task they perform:

| Task                    | What It Does                        | Example Model                    |
|-------------------------|-------------------------------------|----------------------------------|
| `text-generation`       | Generate text (GPT-style)           | `google/gemma-2-2b`             |
| `text-classification`   | Classify text into categories       | `distilbert-base-uncased-finetuned-sst-2-english` |
| `question-answering`    | Answer questions given context      | `distilbert-base-cased-distilled-squad` |
| `summarization`         | Summarize long text                 | `facebook/bart-large-cnn`       |
| `translation`           | Translate between languages         | `Helsinki-NLP/opus-mt-en-fr`    |
| `fill-mask`             | Predict masked words (BERT-style)   | `bert-base-uncased`             |
| `token-classification`  | Label each token (NER, POS)         | `dslim/bert-base-NER`           |
| `image-classification`  | Classify images                     | `google/vit-base-patch16-224`   |
| `text-to-image`         | Generate images from text           | `stabilityai/stable-diffusion-xl-base-1.0` |

### 3. Model Cards

Every model on the Hub should have a **model card** -- a README.md that documents:

```
+------------------------------------------+
|           MODEL CARD CONTENTS            |
+------------------------------------------+
| - Model description and architecture     |
| - Intended use cases                     |
| - Training data and procedure            |
| - Evaluation results (benchmarks)        |
| - Limitations and biases                 |
| - How to use (code examples)             |
| - License                                |
| - Citation information                   |
+------------------------------------------+
```

Good model cards are essential for responsible AI use. They tell you what a model was trained on (so you know its biases), what it is good at, and what it should NOT be used for.

### 4. Model Sizes and Memory Requirements

A model's parameter count directly determines how much memory it needs:

```
Parameters    fp32      fp16/bf16    int8      int4
----------    -------   ---------    ------    ------
125M          500 MB    250 MB       125 MB    63 MB
1B            4 GB      2 GB         1 GB      500 MB
3B            12 GB     6 GB         3 GB      1.5 GB
7B            28 GB     14 GB        7 GB      3.5 GB
13B           52 GB     26 GB        13 GB     6.5 GB
70B           280 GB    140 GB       70 GB     35 GB
```

Rule of thumb: **each parameter = 4 bytes (fp32) or 2 bytes (fp16)**. For inference, you also need memory for activations (roughly 20% extra). For training, you need 4-8x the model size.

### 5. Popular Model Families (2024-2025)

| Family   | Organization | Sizes               | Key Feature                          |
|----------|-------------|----------------------|--------------------------------------|
| Llama    | Meta        | 1B, 3B, 8B, 70B, 405B | Open weights, strong all-around   |
| Gemma    | Google      | 2B, 9B, 27B         | Efficient, good for fine-tuning      |
| Mistral  | Mistral AI  | 7B, 8x7B (MoE)      | Punches above its weight class       |
| Phi      | Microsoft   | 3.8B, 14B           | Small but surprisingly capable       |
| Qwen     | Alibaba     | 0.5B to 72B         | Strong multilingual, especially CJK  |

### 6. Downloading Models

The `transformers` library handles downloading automatically:

```
Your Code                    Hugging Face Hub
   |                              |
   |  AutoModel.from_pretrained   |
   |  ("google/gemma-2-2b")       |
   |----------------------------->|
   |                              |
   |     Downloads weights,       |
   |     config, tokenizer        |
   |<-----------------------------|
   |                              |
   |  Cached in ~/.cache/         |
   |  huggingface/hub/            |
```

Models are cached locally after the first download, so subsequent loads are fast. The cache lives in `~/.cache/huggingface/hub/` by default.

### 7. Model Configuration

Every model has a `config.json` that defines its architecture:

```json
{
  "model_type": "gemma2",
  "hidden_size": 2304,
  "num_hidden_layers": 26,
  "num_attention_heads": 8,
  "intermediate_size": 16384,
  "vocab_size": 256000,
  "max_position_embeddings": 8192
}
```

This tells you everything about the model's structure without loading the weights.

## Code Walkthrough

**Files:**
- `explore_hub.py` -- Uses the `huggingface_hub` library to programmatically browse models, download a small model, inspect its config, and count parameters
- `load_model.py` -- Loads a text-generation model, runs inference, and shows the full pipeline from download to generated output

### explore_hub.py
This script demonstrates the programmatic side of the Hub. It lists models filtered by task, downloads DistilBERT (a small 66M parameter model perfect for learning), inspects the model's configuration, and counts trainable parameters. You will see how model metadata maps to what you read on the Hub website.

### load_model.py
This script is the "hello world" of Hugging Face -- loading a text-generation model and producing output. It loads a small model (Gemma 2B or similar), tokenizes a prompt, generates a response, and prints everything at each stage so you can see the full pipeline: text -> tokens -> model -> tokens -> text.

## How to Run

```bash
cd module04_huggingface_ecosystem/step01_hub_and_models/

# First, explore the Hub programmatically
python explore_hub.py

# Then, load a model and run inference
python load_model.py
```

Note: The first run will download model files (DistilBERT ~250MB, Gemma-2B ~5GB). Subsequent runs use the cached files and are much faster.

## Exercises

1. **Browse the Hub**: Go to huggingface.co/models, filter by "text-generation" and sort by "Most downloads". Pick three models and read their model cards. What training data did they use? What are their stated limitations?

2. **Size Comparison**: Modify `explore_hub.py` to list the top 5 models for "image-classification". How do their parameter counts compare to text-generation models?

3. **Config Detective**: Load the config for `meta-llama/Llama-3.2-3B` (just the config, not the full model) using `AutoConfig.from_pretrained()`. How many layers does it have? What is the hidden size? How does this compare to DistilBERT?

4. **Memory Calculator**: Write a function that takes a model's parameter count and returns the memory needed in GB for fp32, fp16, int8, and int4. Test it on models with 125M, 7B, and 70B parameters.

5. **Find Your Model**: Think of a task you want to solve (translate English to Spanish, classify movie reviews, etc.). Search the Hub for a suitable model. Document: the model name, its size, its license, and one limitation from the model card.

## Key Takeaway

The Hugging Face Hub is the central repository for the ML community, hosting hundreds of thousands of pre-trained models that you can download and use for free. Understanding model naming conventions, sizes, and how to read model cards lets you pick the right model for your task. The `transformers` and `huggingface_hub` libraries make it trivial to download and load these models -- the hard part is not the code, it is choosing wisely among the options.
