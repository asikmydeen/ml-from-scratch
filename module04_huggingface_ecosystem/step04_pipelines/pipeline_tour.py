"""
Module 04, Step 04: Hugging Face Pipeline Tour
===============================================

This script demonstrates 6+ pipeline types:
  1. Sentiment Analysis
  2. Text Generation
  3. Summarization
  4. Question Answering
  5. Zero-Shot Classification
  6. Fill-Mask (BERT-style word prediction)

Each pipeline wraps: tokenize -> model -> post-process
into a single, easy-to-use function call.
"""

from transformers import pipeline
import torch
import time

# Detect available device
device = 0 if torch.cuda.is_available() else -1
device_name = "GPU" if device == 0 else "CPU"
print(f"Using device: {device_name}")
print()

# =====================================================================
# PIPELINE 1: Sentiment Analysis
# =====================================================================

print("=" * 70)
print("PIPELINE 1: Sentiment Analysis")
print("=" * 70)
print("Task: Classify text as POSITIVE or NEGATIVE")
print("Default model: distilbert-base-uncased-finetuned-sst-2-english\n")

# Create the pipeline (downloads model on first use)
sentiment = pipeline("sentiment-analysis", device=device)

# Single input
texts = [
    "I absolutely love this movie! The acting was superb.",
    "This was the worst experience of my life. Terrible service.",
    "The food was okay, nothing special but not bad either.",
    "What a beautiful day to learn about machine learning!",
    "I'm not sure how I feel about this product.",
]

print("Results:")
for text in texts:
    result = sentiment(text)[0]
    print(f"  [{result['label']:>8s} {result['score']:.3f}] \"{text}\"")

# Batch processing (more efficient)
print(f"\n--- Batch processing ---")
start = time.time()
results = sentiment(texts)
elapsed = time.time() - start
print(f"  Processed {len(texts)} texts in {elapsed:.3f}s")

# Show that the pipeline is just tokenizer -> model -> softmax
print(f"\n--- Pipeline internals ---")
print(f"  Tokenizer: {type(sentiment.tokenizer).__name__}")
print(f"  Model: {type(sentiment.model).__name__}")
print(f"  Model name: {sentiment.model.config._name_or_path}")

# Clean up to free memory
del sentiment

# =====================================================================
# PIPELINE 2: Text Generation
# =====================================================================

print("\n\n" + "=" * 70)
print("PIPELINE 2: Text Generation")
print("=" * 70)
print("Task: Generate text continuation from a prompt")
print("Default model: gpt2 (124M params)\n")

generator = pipeline("text-generation", device=device)

prompts = [
    "The future of artificial intelligence is",
    "Once upon a time in a magical forest",
    "The best way to learn programming is",
]

for prompt in prompts:
    print(f"Prompt: \"{prompt}\"")
    result = generator(
        prompt,
        max_new_tokens=40,      # Generate up to 40 new tokens
        do_sample=True,         # Use sampling (not greedy)
        temperature=0.7,        # Moderate randomness
        num_return_sequences=1, # Generate 1 completion
    )
    generated = result[0]["generated_text"]
    # Highlight the new text
    new_text = generated[len(prompt):]
    print(f"  Generated: \"{prompt}\033[1m{new_text}\033[0m\"")
    print()

# Show effect of temperature
print("--- Temperature Comparison ---")
prompt = "Machine learning is"
for temp in [0.1, 0.5, 1.0, 1.5]:
    result = generator(prompt, max_new_tokens=30, do_sample=True, temperature=temp)
    text = result[0]["generated_text"]
    print(f"  temp={temp}: \"{text}\"")

del generator

# =====================================================================
# PIPELINE 3: Summarization
# =====================================================================

print("\n\n" + "=" * 70)
print("PIPELINE 3: Summarization")
print("=" * 70)
print("Task: Condense long text into a short summary")
print("Default model: sshleifer/distilbart-cnn-12-6\n")

summarizer = pipeline("summarization", device=device)

article = """
Machine learning is a branch of artificial intelligence that focuses on building
systems that learn from data. Unlike traditional programming where you write
explicit rules, machine learning algorithms identify patterns in data and use
those patterns to make predictions or decisions. The field has seen tremendous
growth in recent years, driven by increases in computing power, availability of
large datasets, and breakthroughs in algorithm design. Deep learning, a subset
of machine learning that uses neural networks with many layers, has been
particularly transformative. It has achieved human-level performance in tasks
like image recognition, natural language processing, and game playing. Companies
across every industry are now adopting machine learning to automate processes,
gain insights from data, and create new products and services. However, the
technology also raises important questions about privacy, fairness, transparency,
and the future of work.
"""

print(f"Original text ({len(article.split())} words):")
print(f"  {article[:150].strip()}...")

# Different summary lengths
for max_len in [30, 60, 100]:
    result = summarizer(article, max_length=max_len, min_length=10, do_sample=False)
    summary = result[0]["summary_text"]
    print(f"\n  Summary (max_length={max_len}, {len(summary.split())} words):")
    print(f"  \"{summary}\"")

del summarizer

# =====================================================================
# PIPELINE 4: Question Answering
# =====================================================================

print("\n\n" + "=" * 70)
print("PIPELINE 4: Question Answering (Extractive)")
print("=" * 70)
print("Task: Find the answer to a question within a given context")
print("Default model: distilbert-base-cased-distilled-squad\n")

qa = pipeline("question-answering", device=device)

context = """
The Transformer architecture was introduced in the paper "Attention Is All You Need"
by Vaswani et al. in 2017. It replaced recurrent neural networks (RNNs) as the
dominant architecture for natural language processing. The key innovation was the
self-attention mechanism, which allows the model to look at all positions in the
input sequence simultaneously, rather than processing tokens one at a time.
Transformers are the foundation of modern language models like BERT, GPT, and
LLaMA. The original Transformer was designed for machine translation and was
trained on the WMT 2014 English-German dataset.
"""

questions = [
    "Who introduced the Transformer architecture?",
    "When was the Transformer paper published?",
    "What did the Transformer replace?",
    "What is the key innovation of Transformers?",
    "What was the original Transformer designed for?",
]

print(f"Context (first 100 chars): \"{context[:100].strip()}...\"")
print()

for question in questions:
    result = qa(question=question, context=context)
    print(f"  Q: {question}")
    print(f"  A: \"{result['answer']}\" (confidence: {result['score']:.3f})")
    print(f"     (found at position {result['start']}-{result['end']})")
    print()

del qa

# =====================================================================
# PIPELINE 5: Zero-Shot Classification
# =====================================================================

print("\n" + "=" * 70)
print("PIPELINE 5: Zero-Shot Classification")
print("=" * 70)
print("Task: Classify text into ANY categories (no training needed!)")
print("Default model: facebook/bart-large-mnli\n")

zero_shot = pipeline("zero-shot-classification", device=device)

# Example 1: News classification
text = "NASA's Perseverance rover has discovered organic molecules on Mars"
labels = ["science", "politics", "sports", "entertainment", "technology"]

result = zero_shot(text, candidate_labels=labels)
print(f"Text: \"{text}\"")
print(f"Labels ranked by confidence:")
for label, score in zip(result["labels"], result["scores"]):
    bar = "#" * int(score * 40)
    print(f"  {label:15s} {score:.3f} {bar}")

# Example 2: Emotion detection (custom labels)
print()
text = "I just got promoted at work and I'm over the moon!"
labels = ["happiness", "sadness", "anger", "fear", "surprise"]

result = zero_shot(text, candidate_labels=labels)
print(f"Text: \"{text}\"")
print(f"Labels ranked by confidence:")
for label, score in zip(result["labels"], result["scores"]):
    bar = "#" * int(score * 40)
    print(f"  {label:15s} {score:.3f} {bar}")

# Example 3: Multi-label (text can belong to multiple categories)
print()
text = "This Python tutorial covers both machine learning and web development"
labels = ["education", "programming", "machine learning", "web development", "data science"]

result = zero_shot(text, candidate_labels=labels, multi_label=True)
print(f"Text: \"{text}\"")
print(f"Multi-label scores (each independent):")
for label, score in zip(result["labels"], result["scores"]):
    bar = "#" * int(score * 40)
    check = "YES" if score > 0.5 else "no "
    print(f"  [{check}] {label:20s} {score:.3f} {bar}")

del zero_shot

# =====================================================================
# PIPELINE 6: Fill-Mask (Masked Language Modeling)
# =====================================================================

print("\n\n" + "=" * 70)
print("PIPELINE 6: Fill-Mask (Word Prediction)")
print("=" * 70)
print("Task: Predict the masked word in a sentence")
print("Default model: distilbert-base-uncased (or similar)\n")

fill_mask = pipeline("fill-mask", device=device)

masked_sentences = [
    "Machine learning is a branch of [MASK] intelligence.",
    "The capital of France is [MASK].",
    "Python is a popular [MASK] language.",
    "Transformers use [MASK] mechanisms to process sequences.",
    "The cat sat on the [MASK].",
]

for sentence in masked_sentences:
    print(f"Input: \"{sentence}\"")
    results = fill_mask(sentence, top_k=5)
    print(f"  Top 5 predictions:")
    for r in results:
        print(f"    {r['score']:.3f}  \"{r['token_str']}\"  ->  \"{r['sequence']}\"")
    print()

del fill_mask

# =====================================================================
# BONUS: Token Classification (NER)
# =====================================================================

print("=" * 70)
print("BONUS: Token Classification (Named Entity Recognition)")
print("=" * 70)
print("Task: Label each token (person, organization, location, etc.)\n")

ner = pipeline("token-classification", aggregation_strategy="simple", device=device)

texts = [
    "Elon Musk is the CEO of Tesla and SpaceX, based in Austin, Texas.",
    "Google DeepMind published a paper about AlphaFold in the journal Nature.",
]

for text in texts:
    print(f"Text: \"{text}\"")
    results = ner(text)
    if results:
        for entity in results:
            print(f"  [{entity['entity_group']:>4s}] \"{entity['word']}\" (score: {entity['score']:.3f})")
    else:
        print("  No entities found")
    print()

del ner

# =====================================================================
# SUMMARY
# =====================================================================

print("\n" + "=" * 70)
print("SUMMARY: Pipeline Tour Complete!")
print("=" * 70)
print("""
Pipelines demonstrated:
  1. sentiment-analysis  -- Classify text as positive/negative
  2. text-generation     -- Continue a text prompt
  3. summarization       -- Condense long text
  4. question-answering  -- Extract answers from context
  5. zero-shot-classification -- Classify into ANY labels
  6. fill-mask           -- Predict masked words
  7. token-classification (NER) -- Label entities in text

All pipelines follow the same pattern:
  Input -> Tokenize -> Model -> Post-process -> Output

Use pipelines for quick experiments.
Use direct model access for production and custom workflows.
""")
