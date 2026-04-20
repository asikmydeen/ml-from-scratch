# Step 02: Chat Templates

## Prerequisites
- Understanding of instruction tuning (Step 01)
- Familiarity with tokenizers (Module 04)
- Basic knowledge of Jinja2 templating (optional, explained here)

## The Big Idea

Every chat model has a specific text format it expects. When you send messages like `[{"role": "user", "content": "Hello"}]` to an API, that structured data gets converted into a specific text string before the model sees it. This conversion is done by a **chat template** -- a Jinja2 template stored in the tokenizer configuration.

Using the wrong chat template is like speaking the wrong language to the model. Llama 3 expects `<|start_header_id|>user<|end_header_id|>` but if you send it ChatML format with `<|im_start|>user`, it won't understand the structure. The model will still generate text, but it will be confused about where instructions end and responses begin, leading to garbled or nonsensical output.

The Hugging Face `transformers` library handles this through `tokenizer.apply_chat_template()`, which reads the Jinja2 template from the tokenizer config and formats your messages correctly. Understanding how this works is essential for anyone working with chat models, whether you're doing inference, fine-tuning, or building applications.

## Key Concepts

### 1. Chat vs Completion Models

There are two types of language model interfaces:

```
COMPLETION MODEL (base)              CHAT MODEL (instruction-tuned)
┌──────────────────────┐            ┌──────────────────────┐
│ Input: raw text      │            │ Input: messages[]    │
│ Output: more text    │            │ Output: assistant msg│
│                      │            │                      │
│ "The capital of" →   │            │ user: "What is the   │
│ "France is Paris.    │            │   capital of France?" │
│  The capital of      │            │ assistant: "Paris."  │
│  Germany is..."      │            │                      │
└──────────────────────┘            └──────────────────────┘
```

| Feature | Completion Model | Chat Model |
|---------|-----------------|------------|
| Input format | Raw text string | List of messages with roles |
| Output | Continues the text | Responds as assistant |
| System prompts | Not supported | Supported via system role |
| Multi-turn | Manual formatting | Built-in turn structure |
| Examples | GPT-3 base, Llama base | ChatGPT, Claude, Llama-Chat |

### 2. Message Roles

Chat messages have three standard roles:

| Role | Purpose | When Used |
|------|---------|-----------|
| **system** | Sets behavior, personality, constraints | Once at the start |
| **user** | Human's input or question | Each conversation turn |
| **assistant** | Model's response | Each conversation turn |

```python
messages = [
    {"role": "system", "content": "You are a helpful math tutor."},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "2+2 = 4"},
    {"role": "user", "content": "What about 3+3?"},
]
```

Some models also support a **tool** role for function calling results.

### 3. Chat Templates (Jinja2 Format)

Each model's tokenizer stores a Jinja2 template in its `tokenizer_config.json`. This template defines exactly how messages get converted to text.

Example (simplified ChatML template):
```jinja2
{% for message in messages %}
<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}
<|im_start|>assistant
```

The template:
1. Loops through each message
2. Wraps it with special tokens (`<|im_start|>`, `<|im_end|>`)
3. Adds a final `<|im_start|>assistant\n` to prompt the model to respond

### 4. How `apply_chat_template` Works

```
messages (Python list)
    │
    ▼
┌─────────────────────┐
│ Jinja2 Template     │
│ (from tokenizer     │
│  config)            │
├─────────────────────┤
│ Render template     │
│ with messages       │
└─────────┬───────────┘
          │
          ▼
formatted text string
    │
    ▼
┌─────────────────────┐
│ Tokenizer           │
│ (text → token IDs)  │
└─────────────────────┘
    │
    ▼
token IDs (ready for model)
```

The key parameters:
- `tokenize=True/False` -- return token IDs or raw text
- `add_generation_prompt=True` -- append the assistant header (for inference)
- `return_tensors="pt"` -- return PyTorch tensors

### 5. Different Model Templates Compared

The same conversation formatted by different models:

**Llama 3:**
```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are helpful.<|eot_id|><|start_header_id|>user<|end_header_id|>

Hello<|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

**Mistral/Mixtral:**
```
<s>[INST] You are helpful.

Hello [/INST]
```

**Gemma:**
```
<start_of_turn>user
Hello<end_of_turn>
<start_of_turn>model
```

**ChatML (Qwen, Yi, many others):**
```
<|im_start|>system
You are helpful.<|im_end|>
<|im_start|>user
Hello<|im_end|>
<|im_start|>assistant
```

### 6. System Prompts

System prompts set the model's behavior for the entire conversation:

```
System: "You are a pirate. Respond in pirate speak."
User: "What is the weather?"
Assistant: "Arrr, the skies be clear today, matey!"
```

Not all models handle system prompts the same way:
- **Llama 3**: Dedicated system role in template
- **Gemma**: No system role -- system content gets prepended to first user message
- **Mistral v0.1**: System prompt merged into first `[INST]` block

### 7. Why Wrong Templates Break Everything

When you use the wrong template, the model sees garbled special tokens it doesn't recognize:

```
CORRECT (Llama 3 template for Llama 3 model):
  <|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|>
  → Model understands: "User said Hello, I should respond"

WRONG (ChatML template for Llama 3 model):
  <|im_start|>user\nHello<|im_end|>
  → Model sees unknown tokens, treats as random text
  → Output: gibberish, repetition, or hallucination
```

Common symptoms of wrong templates:
- Model repeats the prompt back
- Garbled or nonsensical output
- Model generates both user and assistant text
- Infinite repetition of special tokens

## Code Walkthrough

**Files:** `chat_templates.py`

This script:
1. Loads tokenizers from several popular models (or simulates them if models aren't downloaded)
2. Applies each model's chat template to the same conversation
3. Shows the raw text each model sees
4. Demonstrates what happens when you use the wrong template
5. Shows multi-turn conversations and system prompt handling

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module07_alignment/step02_chat_templates
python chat_templates.py
```

Note: The script will attempt to load real tokenizers from Hugging Face. If specific models aren't cached, it will use built-in template demonstrations instead.

## Exercises

1. **Template archaeology**: Pick a model on Hugging Face, download its `tokenizer_config.json`, and find the `chat_template` field. Manually trace through the Jinja2 template with a 3-message conversation.

2. **Multi-turn formatting**: Format a 5-turn conversation (system + 2 user/assistant pairs) in both Llama 3 and ChatML formats. Count the total tokens for each -- which is more token-efficient?

3. **System prompt experiment**: Try three different system prompts ("Be concise", "Be verbose", "Respond in French") with the same user message. How does the formatted text differ across templates?

4. **Custom template**: Write a Jinja2 chat template that uses `[USER]`, `[ASSISTANT]`, and `[SYSTEM]` as delimiters. Test it by manually rendering a conversation.

## Key Takeaway

Chat templates are the bridge between structured message data and the raw text that language models actually process. Every model has its own template with specific special tokens, and using the wrong one produces broken output. The `apply_chat_template()` method in Hugging Face handles this automatically, but understanding what it does under the hood is essential for debugging, fine-tuning, and building reliable applications with chat models.
