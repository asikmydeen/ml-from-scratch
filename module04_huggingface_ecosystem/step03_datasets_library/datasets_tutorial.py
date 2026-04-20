"""
Module 04, Step 03: Hugging Face Datasets Tutorial
===================================================

This script demonstrates the datasets library:
  1. Loading datasets from the Hub
  2. Inspecting structure and contents
  3. Filter, map, select, shuffle operations
  4. Creating custom datasets
  5. Streaming large datasets

The datasets library uses Apache Arrow under the hood, which means
it can handle datasets much larger than your RAM.
"""

from datasets import load_dataset, Dataset, DatasetDict, Features, Value, ClassLabel
import time
import json
import os
import tempfile

# =====================================================================
# PART 1: Loading and Inspecting a Dataset
# =====================================================================

print("=" * 70)
print("PART 1: Loading the IMDB Dataset")
print("=" * 70)

# IMDB: 50,000 movie reviews labeled as positive (1) or negative (0)
print("\nDownloading IMDB dataset (cached after first download)...")
dataset = load_dataset("imdb")

# What did we get?
print(f"\nDataset type: {type(dataset)}")
print(f"Splits available: {list(dataset.keys())}")
print(f"\nFull dataset:")
print(dataset)

# Inspect the training split
train = dataset["train"]
print(f"\n--- Training Split ---")
print(f"  Number of examples: {len(train):,}")
print(f"  Column names: {train.column_names}")
print(f"  Features: {train.features}")

# Look at a single example
print(f"\n--- First Example ---")
example = train[0]
print(f"  Label: {example['label']} ({'positive' if example['label'] == 1 else 'negative'})")
print(f"  Text (first 200 chars): {example['text'][:200]}...")

# Access multiple examples
print(f"\n--- First 5 Labels ---")
print(f"  {train[:5]['label']}")

# Access an entire column
print(f"\n--- Label Distribution ---")
labels = train["label"]
n_positive = sum(1 for l in labels if l == 1)
n_negative = sum(1 for l in labels if l == 0)
print(f"  Positive reviews: {n_positive:,}")
print(f"  Negative reviews: {n_negative:,}")

# =====================================================================
# PART 2: Loading Specific Splits and Subsets
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 2: Loading Specific Splits and Subsets")
print("=" * 70)

# Load just the test split
test = load_dataset("imdb", split="test")
print(f"\nTest split: {len(test):,} examples")

# Load a small subset (great for quick experiments)
small = load_dataset("imdb", split="train[:100]")
print(f"First 100 training examples: {len(small):,} examples")

# Load a percentage
ten_pct = load_dataset("imdb", split="train[:10%]")
print(f"10%% of training: {len(ten_pct):,} examples")

# Load a range
middle = load_dataset("imdb", split="train[1000:2000]")
print(f"Examples 1000-2000: {len(middle):,} examples")

# =====================================================================
# PART 3: Filter Operation
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 3: Filtering Data")
print("=" * 70)

# Filter: keep only rows that match a condition
print("\n--- Filter: only positive reviews ---")
start = time.time()
positive_only = train.filter(lambda x: x["label"] == 1)
elapsed = time.time() - start
print(f"  Original size: {len(train):,}")
print(f"  After filter (label==1): {len(positive_only):,}")
print(f"  Time: {elapsed:.2f}s")

# Filter with more complex condition
print("\n--- Filter: short negative reviews (< 500 chars) ---")
short_negative = train.filter(
    lambda x: x["label"] == 0 and len(x["text"]) < 500
)
print(f"  Short negative reviews: {len(short_negative):,}")
print(f"  Example: '{short_negative[0]['text'][:100]}...'")

# Filter with batched processing (faster for large datasets)
print("\n--- Batched filter: reviews mentioning 'excellent' ---")
start = time.time()
excellent = train.filter(
    lambda batch: ["excellent" in text.lower() for text in batch["text"]],
    batched=True
)
elapsed = time.time() - start
print(f"  Reviews mentioning 'excellent': {len(excellent):,}")
print(f"  Time (batched): {elapsed:.2f}s")

# =====================================================================
# PART 4: Map Operation (Transform Data)
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 4: Map (Transforming Data)")
print("=" * 70)

# Use a small subset for speed
small_train = load_dataset("imdb", split="train[:1000]")

# Map: apply a function to every row
# Example: add a "text_length" column

def add_length(example):
    """Add a column with the text length."""
    example["text_length"] = len(example["text"])
    example["word_count"] = len(example["text"].split())
    return example

print("\n--- Map: adding text_length and word_count columns ---")
start = time.time()
enriched = small_train.map(add_length)
elapsed = time.time() - start
print(f"  New columns: {enriched.column_names}")
print(f"  Time: {elapsed:.2f}s")
print(f"  Example lengths: {enriched[:5]['text_length']}")
print(f"  Example word counts: {enriched[:5]['word_count']}")

# Batched map (much faster for tokenization)
def batch_add_length(batch):
    """Process a batch of examples at once (faster)."""
    batch["text_length"] = [len(text) for text in batch["text"]]
    batch["word_count"] = [len(text.split()) for text in batch["text"]]
    return batch

print("\n--- Batched Map (faster) ---")
start = time.time()
enriched_batched = small_train.map(batch_add_length, batched=True)
elapsed = time.time() - start
print(f"  Time (batched): {elapsed:.2f}s")

# Map with tokenization (the most common use case)
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

def tokenize_function(examples):
    """Tokenize a batch of texts."""
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=128,
    )

print("\n--- Map: tokenizing all texts ---")
start = time.time()
tokenized = small_train.map(tokenize_function, batched=True)
elapsed = time.time() - start
print(f"  New columns: {tokenized.column_names}")
print(f"  Time: {elapsed:.2f}s")
print(f"  First example input_ids (first 10): {tokenized[0]['input_ids'][:10]}")

# =====================================================================
# PART 5: Select, Shuffle, Sort
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 5: Select, Shuffle, Sort")
print("=" * 70)

# Select: pick specific rows by index
print("\n--- Select: pick rows 0, 10, 100, 500 ---")
selected = small_train.select([0, 10, 100, 500])
print(f"  Selected {len(selected)} examples")
for i, ex in enumerate(selected):
    print(f"  [{i}] label={ex['label']}, text='{ex['text'][:60]}...'")

# Shuffle: randomize order
print("\n--- Shuffle ---")
shuffled = small_train.shuffle(seed=42)
print(f"  First 5 labels before shuffle: {small_train[:5]['label']}")
print(f"  First 5 labels after shuffle:  {shuffled[:5]['label']}")

# Sort: by a column
print("\n--- Sort by text length ---")
# First add length column
with_length = small_train.map(lambda x: {"length": len(x["text"])})
sorted_ds = with_length.sort("length")
print(f"  Shortest text: {sorted_ds[0]['length']} chars")
print(f"  Longest text:  {sorted_ds[-1]['length']} chars")
print(f"  Shortest: '{sorted_ds[0]['text'][:80]}...'")

# =====================================================================
# PART 6: Creating Custom Datasets
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 6: Creating Custom Datasets")
print("=" * 70)

# --- From a Python dictionary ---
print("\n--- From Python Dictionary ---")
my_data = {
    "text": [
        "I love this product! Best purchase ever.",
        "Terrible quality, broke after one day.",
        "Pretty good for the price, would recommend.",
        "Waste of money. Do not buy.",
        "Excellent service and fast delivery!",
    ],
    "label": [1, 0, 1, 0, 1],
    "rating": [5, 1, 4, 1, 5],
}
custom_dataset = Dataset.from_dict(my_data)
print(f"  Created dataset: {custom_dataset}")
print(f"  Columns: {custom_dataset.column_names}")
print(f"  First example: {custom_dataset[0]}")

# --- From JSON ---
print("\n--- From JSON file ---")
# Create a temporary JSON file
json_data = [
    {"question": "What is Python?", "answer": "A programming language", "difficulty": "easy"},
    {"question": "What is a transformer?", "answer": "An attention-based neural network", "difficulty": "medium"},
    {"question": "What is LoRA?", "answer": "Low-Rank Adaptation for efficient fine-tuning", "difficulty": "hard"},
]

# Write to temp file
tmp_dir = tempfile.mkdtemp()
json_path = os.path.join(tmp_dir, "qa_data.jsonl")
with open(json_path, "w") as f:
    for item in json_data:
        f.write(json.dumps(item) + "\n")

json_dataset = load_dataset("json", data_files=json_path, split="train")
print(f"  Loaded from JSON: {json_dataset}")
print(f"  Example: {json_dataset[0]}")

# --- From CSV ---
print("\n--- From CSV file ---")
csv_path = os.path.join(tmp_dir, "data.csv")
with open(csv_path, "w") as f:
    f.write("text,label\n")
    f.write("Great movie,positive\n")
    f.write("Boring film,negative\n")
    f.write("Amazing acting,positive\n")

csv_dataset = load_dataset("csv", data_files=csv_path, split="train")
print(f"  Loaded from CSV: {csv_dataset}")
print(f"  Example: {csv_dataset[0]}")

# --- Creating a DatasetDict with train/test splits ---
print("\n--- Creating Train/Test Splits ---")
full = Dataset.from_dict({
    "text": [f"Example {i}" for i in range(100)],
    "label": [i % 2 for i in range(100)],
})

# Split into train (80%) and test (20%)
split = full.train_test_split(test_size=0.2, seed=42)
print(f"  Full dataset: {len(full)} examples")
print(f"  Train split: {len(split['train'])} examples")
print(f"  Test split: {len(split['test'])} examples")

# =====================================================================
# PART 7: Streaming Large Datasets
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 7: Streaming Large Datasets")
print("=" * 70)

# Streaming mode downloads data on-the-fly (no disk storage needed)
# Perfect for datasets that are too large to download entirely

print("\nLoading WikiText-2 in streaming mode...")
stream_dataset = load_dataset(
    "wikitext",
    "wikitext-2-raw-v1",
    split="train",
    streaming=True
)

print(f"  Type: {type(stream_dataset)}")
print(f"  (No length available in streaming mode)")

# Iterate through first 10 examples
print(f"\n--- First 5 non-empty examples (streaming) ---")
count = 0
for example in stream_dataset:
    if example["text"].strip():  # Skip empty lines
        print(f"  [{count}] '{example['text'][:80]}...'")
        count += 1
        if count >= 5:
            break

# Streaming with map/filter (applied lazily)
print(f"\n--- Streaming with lazy filter + map ---")
filtered_stream = stream_dataset.filter(lambda x: len(x["text"]) > 100)
mapped_stream = filtered_stream.map(lambda x: {"length": len(x["text"]), **x})

count = 0
for example in mapped_stream:
    print(f"  [{count}] length={example['length']}, text='{example['text'][:60]}...'")
    count += 1
    if count >= 3:
        break

print(f"\n  Key advantage: streaming uses minimal RAM and disk space!")
print(f"  Tradeoff: no random access, no len(), must iterate sequentially.")

# =====================================================================
# PART 8: Dataset Format Conversion
# =====================================================================

print("\n\n" + "=" * 70)
print("PART 8: Format Conversion")
print("=" * 70)

# Datasets can be converted to different formats for different ML frameworks
small = load_dataset("imdb", split="train[:100]")

# Convert to Pandas DataFrame
print("\n--- To Pandas DataFrame ---")
df = small.to_pandas()
print(f"  Type: {type(df)}")
print(f"  Shape: {df.shape}")
print(f"  Columns: {list(df.columns)}")
print(f"  Label distribution:\n{df['label'].value_counts().to_string()}")

# Set format for PyTorch
print("\n--- Set PyTorch Format ---")
small_pt = small.with_format("torch")
example = small_pt[0]
print(f"  Label type: {type(example['label'])}")
print(f"  Label value: {example['label']}")

# Save and load from disk
print("\n--- Save to Disk ---")
save_path = os.path.join(tmp_dir, "my_processed_dataset")
small.save_to_disk(save_path)
print(f"  Saved to: {save_path}")

from datasets import load_from_disk
reloaded = load_from_disk(save_path)
print(f"  Reloaded: {reloaded}")
print(f"  Same data? {reloaded[0] == small[0]}")

# Clean up temp directory
import shutil
shutil.rmtree(tmp_dir)

print("\n\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print("""
Key takeaways:
  1. load_dataset() downloads, caches, and serves datasets from the Hub
  2. Datasets have splits (train/validation/test) -- never train on test data
  3. filter() keeps matching rows, map() transforms rows, select() picks by index
  4. Batched operations (batched=True) are much faster than row-by-row
  5. Streaming mode lets you work with datasets larger than your disk
  6. You can create custom datasets from dicts, CSV, JSON, or DataFrames
  7. The Arrow backend means datasets larger than RAM still work fine
""")
