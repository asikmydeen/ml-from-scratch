# Step 03: Ollama Custom Models — Local Models Made Simple

## Prerequisites
- Ollama installed and running (`ollama serve`)
- Basic understanding of model quantization
- Familiarity with system prompts and templates
- Basic Python scripting

## The Big Idea

Ollama is the simplest way to run language models locally. It handles model downloading, quantization, serving, and API access in one tool. While vLLM is the choice for production serving at scale, Ollama is perfect for local development, experimentation, and personal use. Its killer feature is the Modelfile — a Dockerfile-like configuration file that lets you create custom models with specific system prompts, parameters, and templates.

You can take any HuggingFace model, quantize it, wrap it with a custom system prompt and behavior, and serve it locally through an OpenAI-compatible API — all in a few lines. This makes Ollama ideal for building specialized assistants (coding helper, writing editor, domain expert) that run entirely on your machine with no API costs and no data leaving your network.

Ollama also manages model storage and provides a simple API for querying models, listing available models, and managing the lifecycle. Its REST API at `localhost:11434` is straightforward to use from Python, and the official `ollama` Python library makes it even easier. Understanding Ollama is essential for local LLM development and prototyping.

## Key Concepts

### 1. Modelfile Syntax

```
# A Modelfile defines a custom model

# Base model (required)
FROM llama3.2:3b

# System prompt (sets the model's behavior)
SYSTEM """You are a Python coding assistant. You only help with
Python programming questions. You always include code examples
with comments. You never discuss other programming languages."""

# Parameters (override defaults)
PARAMETER temperature 0.3
PARAMETER top_p 0.9
PARAMETER num_predict 500
PARAMETER stop "<|eot_id|>"

# Template (how messages are formatted)
TEMPLATE """{{ if .System }}<|start_header_id|>system<|end_header_id|>
{{ .System }}<|eot_id|>{{ end }}{{ if .Prompt }}<|start_header_id|>user<|end_header_id|>
{{ .Prompt }}<|eot_id|>{{ end }}<|start_header_id|>assistant<|end_header_id|>
{{ .Response }}<|eot_id|>"""

# License (optional metadata)
LICENSE "MIT"
```

### 2. Key Modelfile Instructions

```
Instruction  | Purpose                           | Example
-------------|-----------------------------------|--------------------------
FROM         | Base model or GGUF file           | FROM llama3:8b
SYSTEM       | System prompt                     | SYSTEM "You are helpful"
PARAMETER    | Override generation parameters     | PARAMETER temperature 0.5
TEMPLATE     | Chat template format              | TEMPLATE "{{ .Prompt }}"
ADAPTER      | Apply LoRA adapter                | ADAPTER ./adapter.gguf
LICENSE      | License metadata                  | LICENSE "Apache 2.0"
MESSAGE      | Pre-seed conversation history     | MESSAGE user "Hi"

Parameters:
  temperature    Float [0, 2]    Randomness
  top_p          Float [0, 1]    Nucleus sampling
  top_k          Int [1, 100]    Top-k sampling
  num_predict    Int             Max tokens to generate
  num_ctx        Int             Context window size
  repeat_penalty Float           Repetition penalty
  stop           String          Stop sequence
  seed           Int             Random seed (reproducibility)
```

### 3. Creating Custom Models

```bash
# 1. Write a Modelfile
cat > Modelfile << 'EOF'
FROM llama3.2:3b
SYSTEM "You are a senior Python developer..."
PARAMETER temperature 0.2
EOF

# 2. Create the model
ollama create python-expert -f Modelfile

# 3. Run it
ollama run python-expert "How do I read a CSV file?"

# 4. List models
ollama list

# 5. Remove when done
ollama rm python-expert
```

### 4. Ollama REST API

```
Base URL: http://localhost:11434

Endpoints:
  POST /api/generate     Generate a completion
  POST /api/chat         Chat completion
  GET  /api/tags         List models
  POST /api/show         Show model info
  POST /api/create       Create a model
  DELETE /api/delete      Delete a model
  POST /api/pull         Pull a model
  POST /api/push         Push a model
  POST /api/embeddings   Generate embeddings

Example:
  curl http://localhost:11434/api/generate -d '{
    "model": "llama3.2:3b",
    "prompt": "Why is the sky blue?",
    "stream": false
  }'
```

### 5. Python Library

```python
import ollama

# Chat
response = ollama.chat(
    model='llama3.2:3b',
    messages=[
        {'role': 'user', 'content': 'What is Python?'}
    ]
)
print(response['message']['content'])

# Streaming
for chunk in ollama.chat(
    model='llama3.2:3b',
    messages=[{'role': 'user', 'content': 'Tell me a story'}],
    stream=True,
):
    print(chunk['message']['content'], end='')

# Embeddings
result = ollama.embeddings(
    model='llama3.2:3b',
    prompt='Machine learning is fascinating'
)
print(f"Embedding dim: {len(result['embedding'])}")
```

### 6. Use Cases for Custom Models

```
Use Case              | System Prompt Focus           | Temperature
----------------------|-------------------------------|----------
Code assistant        | Only code, always examples    | 0.2
Writing editor        | Grammar, style, clarity       | 0.3
Science tutor         | Accurate, explain simply      | 0.4
Creative writer       | Vivid, imaginative, no limits | 0.9
Data analyst          | SQL, pandas, visualization    | 0.2
Customer support      | Polite, helpful, company info | 0.3
Language translator   | Accurate translation          | 0.1
Brainstorming buddy   | Wild ideas, no judgment       | 1.0
```

### 7. Model Management

```
# Download a model
ollama pull llama3.2:3b

# List all models (with sizes)
ollama list

# Show model details
ollama show llama3.2:3b

# Copy/rename a model
ollama cp llama3.2:3b my-llama

# Remove a model
ollama rm my-llama

# Models are stored in ~/.ollama/models/
# Manifests, blobs, and layers
```

## Code Walkthrough

**Files:**
- `ollama_custom.py` — Creates custom Ollama models with Modelfiles, queries them via the Python API, compares responses with different temperature and top_p settings, demonstrates streaming, and shows how to manage models programmatically.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module15_deployment/step03_ollama_custom_models/

# Ensure Ollama is running
ollama serve &  # If not already running

# Run the demo
python ollama_custom.py
```

Expected runtime: 3-5 minutes (depends on model download).

## Exercises

1. **Specialized Assistants**: Create three custom models with different personas (e.g., code reviewer, creative writer, math tutor). Compare their responses to the same prompt.

2. **Temperature Sweep**: Query the same prompt at temperatures 0.0, 0.3, 0.5, 0.7, 1.0, 1.5. How does the output change? At what temperature does quality degrade?

3. **Context Window**: Set different num_ctx values (512, 1024, 2048, 4096). Send a long prompt and see how context size affects the response quality.

4. **System Prompt Engineering**: Experiment with different system prompts for the same task. Which phrasing produces the best results?

5. **Model Comparison**: Create Modelfiles from two different base models (e.g., llama3.2:3b and gemma2:2b). Compare their responses on 10 diverse prompts.

## Key Takeaway

Ollama makes local LLM usage simple and accessible. Its Modelfile system lets you create custom models with specific behaviors, parameters, and templates in minutes. For local development, prototyping, and personal use, Ollama is the fastest path from idea to working model. Use it to prototype custom assistants, then move to vLLM or TGI when you need production-scale serving.
