# Step 02: Sentence Embeddings

## Prerequisites
- Completed Step 01 (Word2Vec from Scratch)
- Understanding of word embeddings and cosine similarity
- Basic familiarity with transformers (Module 03)

## Big Idea

Word embeddings represent individual words, but we need to represent **entire sentences and paragraphs** as single vectors for tasks like semantic search, clustering, and retrieval. Sentence embeddings solve this by mapping variable-length text to fixed-size vectors where **semantically similar texts are close together in vector space**.

The key challenge: how do you go from word-level representations to a single vector for a whole sentence? Naive approaches (averaging word vectors) lose word order and meaning. Modern approaches use transformer encoders trained with **contrastive learning** to produce embeddings that capture the full meaning of a sentence.

## Key Concepts

### 1. From Words to Sentences

The simplest approach is averaging word vectors, but this loses crucial information:

```
"The cat sat on the mat"  ->  avg(cat, sat, mat, ...)
"The mat sat on the cat"  ->  avg(mat, sat, cat, ...)  <- SAME VECTOR!
```

Better approaches:
- **CLS token pooling**: Use the [CLS] token output from BERT
- **Mean pooling**: Average all token outputs (weighted by attention mask)
- **Max pooling**: Take element-wise max across token outputs

Mean pooling over transformer outputs is the current best practice:

```
Input tokens:  [CLS] The  cat  sat  on  the  mat  [SEP]
Hidden states:  h0   h1   h2   h3   h4  h5   h6   h7
                  \    |    |    |    |   |    |   /
                   -------- MEAN POOLING ---------
                              |
                    sentence_embedding (384D)
```

### 2. Sentence-BERT (SBERT)

SBERT (Reimers & Gurevych, 2019) was the breakthrough that made sentence embeddings practical. Key insight: fine-tune a Siamese BERT network with **contrastive objectives**.

Architecture:
```
Sentence A ──> BERT ──> Pool ──> embedding_a ──┐
                                                 ├──> similarity
Sentence B ──> BERT ──> Pool ──> embedding_b ──┘
```

Both sentences share the **same BERT weights** (Siamese network). This produces embeddings where cosine similarity reflects semantic similarity.

| Approach           | Speed (14K sentences) | Quality (STS) |
|-------------------|----------------------|---------------|
| BERT CLS token     | Fast                 | Poor (29.2)   |
| BERT mean pooling  | Fast                 | Mediocre (46.4)|
| SBERT              | Fast                 | Good (74.9)   |
| Cross-encoder      | Very slow            | Best (87.1)   |

### 3. Training Objectives

Three main objectives for training sentence embeddings:

**Contrastive Loss (pairs)**:
```
L = (1-y) * D^2 + y * max(0, margin - D)^2

y=0: similar pair    -> minimize distance D
y=1: dissimilar pair -> push apart if D < margin
```

**Triplet Loss (anchor, positive, negative)**:
```
L = max(0, D(anchor, positive) - D(anchor, negative) + margin)

Pull anchor closer to positive than to negative
```

**Multiple Negatives Ranking (MNR) Loss** (most popular):
```
Given batch of (query, positive) pairs:
- For each query, its positive is the correct match
- All other positives in the batch are negatives
- Optimize cross-entropy over similarity scores

Efficient: N pairs give N*(N-1) negative examples for free
```

### 4. Modern Embedding Models

The field has evolved rapidly since SBERT:

| Model               | Dims | MTEB Avg | Key Feature              |
|---------------------|------|----------|--------------------------|
| all-MiniLM-L6-v2    | 384  | 56.3     | Fast, good baseline      |
| all-mpnet-base-v2   | 768  | 57.8     | Higher quality            |
| e5-large-v2         | 1024 | 62.2     | Instruction-tuned         |
| bge-large-en-v1.5   | 1024 | 63.5     | Strong general purpose    |
| nomic-embed-text    | 768  | 62.4     | Open source, Matryoshka   |
| text-embedding-3-large | 3072 | 64.6  | OpenAI, Matryoshka        |

Key innovations:
- **Instruction-tuned embeddings** (E5, GTE): Prefix queries with "query:" and documents with "passage:" for asymmetric search
- **Matryoshka embeddings**: Useful at any dimension truncation (768 -> 256 -> 128)
- **Late interaction** (ColBERT): Keep per-token embeddings for better matching

### 5. MTEB Benchmark

The Massive Text Embedding Benchmark (MTEB) standardizes evaluation:

```
MTEB Tasks:
  Classification        (accuracy)
  Clustering            (V-measure)
  Pair Classification   (AP)
  Reranking             (MAP)
  Retrieval             (nDCG@10)
  STS                   (Spearman correlation)
  Summarization         (Spearman correlation)

Overall MTEB score = average across all tasks
```

Always check the MTEB leaderboard before choosing an embedding model for production.

### 6. Practical Considerations

**Embedding dimension tradeoffs**:
```
Higher dims (1024-3072):  Better quality, more storage, slower search
Lower dims (128-384):     Faster search, less storage, slightly lower quality

Rule of thumb: Start with 384D (MiniLM), upgrade if quality insufficient
```

**Batch processing** is critical for efficiency:
```python
# SLOW: one at a time
for doc in documents:
    emb = model.encode(doc)

# FAST: batch processing
embeddings = model.encode(documents, batch_size=64)  # 10-50x faster
```

**Normalization**: Pre-normalize embeddings so dot product = cosine similarity:
```python
embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
similarity = np.dot(emb_a, emb_b)  # = cosine similarity (fast!)
```

### 7. Asymmetric vs Symmetric Search

Two types of semantic similarity tasks:

**Symmetric**: Both texts are the same "type" (sentence-sentence similarity)
```
"How old is the president?" <-> "What is the president's age?"
```

**Asymmetric**: Query and document have different lengths/styles
```
Query: "president age" -> Doc: "The current president is 81 years old..."
```

For asymmetric search, use models with query/passage prefixes:
```python
query_emb = model.encode("query: How old is the president?")
doc_emb = model.encode("passage: The current president is 81 years old...")
```

## Code Walkthrough

The script `sentence_embeddings.py` demonstrates:

1. **Bag-of-words baseline**: Average word vectors (shows why this fails)
2. **Sentence-transformer loading**: Load and use pre-trained SBERT models
3. **Semantic similarity**: Compute pairwise similarity between sentences
4. **Semantic search**: Query a document collection, rank by relevance
5. **Model comparison**: Compare embedding models on quality and speed
6. **Embedding analysis**: Inspect dimensions, norms, clustering

The code uses `sentence-transformers` when available and falls back to hash-based pseudo-embeddings for demonstration.

## How to Run

```bash
cd module09_embeddings_and_search/step02_sentence_embeddings/
python sentence_embeddings.py

# For real embeddings (recommended):
pip install sentence-transformers
python sentence_embeddings.py
```

## Exercises

1. **Pooling comparison**: Implement CLS, mean, and max pooling over BERT hidden states. Compare quality on a sentence similarity task.

2. **Domain-specific search**: Replace the document collection with domain-specific text (medical, legal, code). How well do general-purpose embeddings work? When do you need domain-specific models?

3. **Dimension reduction**: Take 768D embeddings and reduce to 128D using PCA. Measure retrieval quality loss. At what dimension does quality degrade significantly?

4. **Query prefixes**: Compare retrieval results with and without "query:"/"passage:" prefixes using an E5 or BGE model. When do prefixes help most?

## Key Takeaway

Sentence embeddings map variable-length text to fixed-size vectors where semantic similarity corresponds to vector proximity. Modern models like SBERT use contrastive learning on transformer encoders to produce high-quality embeddings. For most applications, start with `all-MiniLM-L6-v2` (fast, 384D) and upgrade to larger models only if quality is insufficient. Always benchmark on your specific data.
