# Step 04: Hugging Face Pipelines

## Prerequisites
- Module 04, Steps 01-03 (Hub, Tokenizers, Datasets)
- Understanding that models take tokens in and produce predictions out

## The Big Idea

Pipelines are the **highest-level API** in the Hugging Face ecosystem. They wrap the entire workflow -- tokenization, model inference, and post-processing -- into a single function call. Instead of manually loading a tokenizer, encoding text, running the model, and decoding output, you just call `pipeline("sentiment-analysis")("I love this movie!")` and get back `[{'label': 'POSITIVE', 'score': 0.99}]`.

Think of pipelines as the "microwave" of ML -- you put food in, press a button, and get a result. You do not need to know about wattage, magnetrons, or rotating platters. Under the hood, every pipeline does the same three steps: **tokenize** (convert input to numbers) -> **model forward pass** (compute predictions) -> **post-process** (convert numbers back to human-readable output). Understanding this three-step flow is important because it is exactly what you will do manually when pipelines are not flexible enough.

Pipelines support dozens of tasks: text generation, classification, summarization, translation, question answering, image classification, audio processing, and more. They automatically select a default model for each task, but you can always specify your own model. This makes them perfect for prototyping and quick experiments.

## Key Concepts

### 1. Pipeline Architecture

Every pipeline follows the same pattern internally:

```
User Input (text, image, audio)
        |
        v
+------------------+
| Tokenizer /      |
| Feature Extractor|    Step 1: Convert to model input
| (Pre-processing) |
+------------------+
        |
        v
+------------------+
| Model            |    Step 2: Forward pass
| (Transformer)    |
+------------------+
        |
        v
+------------------+
| Post-processing  |    Step 3: Convert to human output
| (Decode, format) |
+------------------+
        |
        v
Structured Output (labels, scores, text)
```

### 2. Available Pipeline Tasks

| Task                      | Input         | Output              | Example Use Case             |
|---------------------------|---------------|---------------------|------------------------------|
| `sentiment-analysis`      | Text          | Label + score       | Review analysis              |
| `text-generation`         | Prompt        | Generated text      | Chatbots, writing            |
| `summarization`           | Long text     | Short summary       | Article summarization        |
| `translation_xx_to_yy`    | Text          | Translated text     | Language translation         |
| `question-answering`      | Question+Context | Answer + span    | Customer support             |
| `zero-shot-classification`| Text + Labels | Label rankings      | Flexible classification      |
| `fill-mask`               | Text with [MASK]| Top predictions   | Word prediction              |
| `text2text-generation`    | Text          | Text                | Rewriting, style transfer    |
| `token-classification`    | Text          | Token labels (NER)  | Named entity recognition     |
| `text-classification`     | Text          | Label + score       | Topic classification         |
| `image-classification`    | Image         | Label + score       | Object recognition           |
| `automatic-speech-recognition` | Audio    | Transcribed text    | Voice-to-text               |

### 3. Default Models

When you create a pipeline without specifying a model, it picks a default:

```
pipeline("sentiment-analysis")
  -> uses "distilbert-base-uncased-finetuned-sst-2-english"

pipeline("text-generation")
  -> uses "gpt2"

pipeline("summarization")
  -> uses "sart-large-cnn" (or similar)

pipeline("question-answering")
  -> uses "distilbert-base-cased-distilled-squad"
```

You can always override: `pipeline("text-generation", model="google/gemma-2-2b")`

### 4. Zero-Shot Classification

One of the most powerful pipelines -- classify text into ANY categories without training:

```
classifier = pipeline("zero-shot-classification")

result = classifier(
    "The stock market crashed today",
    candidate_labels=["politics", "finance", "sports", "technology"]
)
# Output: {'labels': ['finance', ...], 'scores': [0.95, ...]}
```

This works because the model (usually a Natural Language Inference model) can reason about whether a text "entails" a label. No fine-tuning needed.

### 5. Pipeline Parameters

Common parameters across pipelines:

```python
pipe = pipeline(
    task="text-generation",
    model="gpt2",              # Specify model
    device=0,                   # GPU index (0 = first GPU), -1 = CPU
    torch_dtype=torch.bfloat16, # Precision
    batch_size=8,               # For processing multiple inputs
)
```

Generation-specific parameters:
```python
pipe(prompt,
    max_new_tokens=100,  # Maximum tokens to generate
    temperature=0.7,     # Randomness (0 = deterministic, 1 = creative)
    top_p=0.9,           # Nucleus sampling threshold
    do_sample=True,      # Enable sampling (vs greedy)
)
```

### 6. When to Use Pipelines vs Direct Model Access

```
Use Pipelines when:                 Use Direct Model Access when:
+---------------------------+       +---------------------------+
| - Quick prototyping       |       | - Custom pre/post process |
| - Standard tasks          |       | - Training / fine-tuning  |
| - Demo / proof of concept |       | - Batch optimization      |
| - Comparing models        |       | - Accessing hidden states |
| - Simple deployment       |       | - Custom loss functions   |
+---------------------------+       +---------------------------+
```

Pipelines are great for getting started, but real applications often need direct model access for flexibility.

### 7. Chaining Pipelines

You can chain pipelines for multi-step workflows:

```
Text -> Summarizer -> Translator -> Final Output

"A long English article..."
  -> summarize -> "Brief English summary"
    -> translate_en_to_fr -> "Resume bref en francais"
```

## Code Walkthrough

**Files:**
- `pipeline_tour.py` -- Demonstrations of 6+ pipeline types: sentiment analysis, text generation, summarization, question answering, zero-shot classification, and fill-mask. Shows inputs, outputs, and parameters for each.

### pipeline_tour.py
This script is a guided tour of the most useful pipeline types. Each section creates a pipeline, runs it on example inputs, and explains the output. You will see how different tasks require different inputs (just text for sentiment, question+context for QA) and produce different outputs (labels and scores, generated text, extracted answers). The script uses small models that run quickly on CPU or GPU.

## How to Run

```bash
cd module04_huggingface_ecosystem/step04_pipelines/
python pipeline_tour.py
```

Note: First run downloads several small models (~500MB total). Subsequent runs use cached models.

## Exercises

1. **Sentiment Showdown**: Run the sentiment analysis pipeline on 10 movie reviews you write yourself (5 positive, 5 negative). Does the model get them all right? Try to find an edge case it gets wrong.

2. **Zero-Shot Creativity**: Use the zero-shot classification pipeline to classify news headlines into categories you define. Try unusual categories (e.g., "boring", "exciting", "controversial"). How well does it work for subjective labels?

3. **Summarization Comparison**: Find a long news article. Run it through the summarization pipeline with `max_length=50`, `max_length=100`, and `max_length=200`. Compare the summaries. At what length does quality plateau?

4. **Pipeline Internals**: Create a sentiment analysis pipeline, then manually replicate its steps: (a) get the tokenizer with `pipe.tokenizer`, (b) tokenize the input, (c) run `pipe.model(**tokens)`, (d) apply softmax to get probabilities. Verify you get the same result as the pipeline.

5. **Speed Test**: Time the text-generation pipeline with `device="cpu"` vs `device=0` (GPU). How much faster is GPU inference? How does batch_size affect throughput?

## Key Takeaway

Pipelines are the fastest way to go from zero to working ML in Hugging Face. They handle tokenization, model inference, and output formatting in a single function call, supporting dozens of tasks from sentiment analysis to image classification. Use them for prototyping and quick experiments; switch to direct model access when you need more control. The three-step pattern they encapsulate (preprocess -> model -> postprocess) is the fundamental pattern of all ML inference.
