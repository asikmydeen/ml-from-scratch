# Step 03: The Datasets Library

## Prerequisites
- Python basics (lists, dictionaries, iteration)
- Module 04, Step 01 (Hugging Face Hub)
- Understanding what training data is

## The Big Idea

Data is the fuel that powers machine learning. The Hugging Face `datasets` library provides a unified interface to access, process, and manage datasets for ML. It hosts over 100,000 datasets on the Hub, from tiny benchmarks to multi-terabyte web crawls, and it handles all the messy details: downloading, caching, memory-efficient processing, and format conversion.

What makes this library special is its **Apache Arrow backend**. Instead of loading entire datasets into RAM (which would be impossible for datasets like C4 at 800GB), it uses memory-mapped files. This means you can work with datasets far larger than your RAM -- the library reads data from disk on demand, as if it were in memory. A dataset with 100 million rows might only use a few hundred MB of RAM.

The library also provides powerful transformation tools: `map()` to apply a function to every row, `filter()` to select rows, `select()` to pick specific indices, and `shuffle()` to randomize order. These operations are lazy when possible and cached automatically -- if you run the same map twice, it loads the cached result instead of recomputing.

## Key Concepts

### 1. Dataset Splits

Datasets are organized into splits for proper ML evaluation:

```
+--------------------------------------------------+
|                  Full Dataset                     |
+--------------------------------------------------+
|                                                    |
|  +-----------+  +-----------+  +-----------+      |
|  |  Train    |  |Validation |  |   Test    |      |
|  |  (80%)    |  |  (10%)    |  |  (10%)    |      |
|  |           |  |           |  |           |      |
|  | Used to   |  | Used to   |  | Used for  |      |
|  | train the |  | tune      |  | final     |      |
|  | model     |  | hyperparams| | evaluation|      |
|  +-----------+  +-----------+  +-----------+      |
+--------------------------------------------------+

  Training data: model learns from this
  Validation data: you check progress during training
  Test data: final, held-out evaluation (NEVER train on this)
```

### 2. Loading Datasets

```python
from datasets import load_dataset

# Load from the Hub (downloads and caches automatically)
dataset = load_dataset("imdb")              # Movie reviews
dataset = load_dataset("squad")             # Question answering
dataset = load_dataset("wikitext", "wikitext-2-raw-v1")  # With config

# Load specific splits
train = load_dataset("imdb", split="train")
test  = load_dataset("imdb", split="test")

# Load a subset (for quick experimentation)
small = load_dataset("imdb", split="train[:1000]")
```

### 3. Dataset Structure

```
DatasetDict (like a dictionary of splits)
  |
  +-- "train": Dataset (25,000 rows)
  |     |-- "text":  ["This movie was...", "I loved...", ...]
  |     +-- "label": [0, 1, 1, 0, ...]
  |
  +-- "test": Dataset (25,000 rows)
        |-- "text":  ["Terrible film...", "Great acting...", ...]
        +-- "label": [0, 1, ...]

Access patterns:
  dataset["train"]           -> Dataset object
  dataset["train"][0]        -> {"text": "...", "label": 0}
  dataset["train"]["text"]   -> ["...", "...", ...]  (all texts)
  dataset["train"][0:5]      -> first 5 examples
```

### 4. Streaming Large Datasets

For datasets too large to download entirely (C4 is ~800GB):

```python
# Streaming mode -- data is downloaded on the fly
dataset = load_dataset("c4", "en", split="train", streaming=True)

# Iterate over examples one at a time (minimal memory)
for example in dataset:
    process(example)
    break  # just the first one
```

Streaming uses almost zero disk space and minimal RAM. The tradeoff is that you cannot random-access or get the dataset length.

### 5. Map, Filter, Select Operations

```
Original:  [row0, row1, row2, row3, row4, row5]

filter(lambda x: x["label"] == 1):
           [row1, row2, row5]           -- keep matching rows

map(tokenize_function):
           [tok0, tok1, tok2, tok3, tok4, tok5]  -- transform each row

select([0, 3, 4]):
           [row0, row3, row4]           -- pick by index

shuffle():
           [row4, row1, row5, row0, row3, row2]  -- randomize order
```

### 6. Popular Datasets

| Dataset      | Task                | Size        | Description                              |
|--------------|---------------------|-------------|------------------------------------------|
| IMDB         | Sentiment           | 50K reviews | Movie review sentiment classification    |
| SQuAD        | Question Answering  | 100K QA     | Reading comprehension questions           |
| GLUE/SuperGLUE | NLU Benchmark    | Various     | Suite of NLU tasks                       |
| C4           | Pre-training        | 800GB       | Cleaned Common Crawl (used for T5)      |
| RedPajama    | Pre-training        | 1.2T tokens | Open reproduction of LLaMA data          |
| OpenAssistant| Chat/Instruction    | 160K msgs   | Human-written assistant conversations    |
| Alpaca       | Instruction         | 52K         | GPT-4 generated instruction-following    |
| WikiText     | Language Modeling   | 100M tokens | Clean Wikipedia text                     |

### 7. Creating Custom Datasets

You can create datasets from your own data:

```python
from datasets import Dataset, DatasetDict

# From a Python dictionary
data = {"text": ["Hello", "World"], "label": [0, 1]}
dataset = Dataset.from_dict(data)

# From a CSV file
dataset = load_dataset("csv", data_files="my_data.csv")

# From JSON lines
dataset = load_dataset("json", data_files="my_data.jsonl")

# From a Pandas DataFrame
import pandas as pd
df = pd.DataFrame({"text": ["a", "b"], "label": [0, 1]})
dataset = Dataset.from_pandas(df)
```

## Code Walkthrough

**Files:**
- `datasets_tutorial.py` -- Complete tutorial: loading datasets from the Hub, inspecting structure, filter/map/transform operations, creating custom datasets from scratch, and streaming large datasets

### datasets_tutorial.py
This script walks through the entire datasets workflow. It starts by loading the IMDB dataset and inspecting its structure. Then it demonstrates all the key operations: filtering by label, mapping a tokenization function, selecting subsets, and shuffling. It creates a custom dataset from a Python dictionary and from a local file. Finally, it demonstrates streaming mode for working with large datasets without downloading them entirely.

## How to Run

```bash
cd module04_huggingface_ecosystem/step03_datasets_library/
python datasets_tutorial.py
```

Note: First run downloads the IMDB dataset (~80MB). Subsequent runs use the cache.

## Exercises

1. **Dataset Explorer**: Load the `squad` dataset. Print (a) the number of examples in train/validation, (b) the column names, (c) the first 3 examples. How is it structured differently from IMDB?

2. **Filtering Challenge**: Load IMDB and create a subset of only negative reviews (`label=0`) that contain the word "terrible". How many reviews match?

3. **Custom Dataset**: Create a dataset from a list of 10 sentences you write, with labels "positive" and "negative". Save it as JSON, then load it back with `load_dataset`.

4. **Map Performance**: Load WikiText-2. Use `map()` to add a column "word_count" with the number of words in each text. Time it with and without `num_proc=4` (multiprocessing). How much faster is parallel map?

5. **Streaming Practice**: Load the C4 dataset in streaming mode. Iterate through the first 100 examples and compute the average text length (in characters). How much disk space did this use? (Answer: almost none.)

## Key Takeaway

The Hugging Face `datasets` library solves the data management problem for ML. Its Arrow-backed, memory-mapped approach lets you work with datasets of any size, and its Hub integration gives you instant access to thousands of community datasets. The core workflow is always: load, inspect, transform (map/filter), and feed to your model. Master these operations and you will never struggle with data loading again.
