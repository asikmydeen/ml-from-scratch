# Step 03: Embeddings for Retrieval

## Prerequisites
- Understanding of RAG pipeline (Step 01) and chunking (Step 02)
- Basic understanding of vectors and cosine similarity
- Familiarity with Hugging Face transformers library

## The Big Idea

Text embeddings are the backbone of modern retrieval. An embedding model converts text into a dense vector (a list of numbers) where semantically similar texts have similar vectors. Instead of matching keywords like traditional search, embedding-based retrieval matches meaning -- "How do I fix a flat tire?" matches "Changing a punctured tire" even though they share no words.

Embedding models are trained on massive datasets of similar/dissimilar text pairs. They learn to project text into a high-dimensional space where distance corresponds to semantic similarity. Modern embedding models like E5, BGE, and GTE produce vectors of 384-1024 dimensions that capture nuanced meaning including synonyms, paraphrases, and conceptual relationships.

For RAG, you embed both your documents (at chunking time) and the user's query (at query time). Then you find the document chunks whose vectors are closest to the query vector. This is fundamentally different from keyword search -- it finds relevant content even when the exact words don't match.

## Key Concepts

### 1. What Are Text Embeddings?

```
"The cat sat on the mat"  -->  [0.12, -0.34, 0.56, ..., 0.78]  (384 dims)
"A feline rested on a rug" -->  [0.11, -0.33, 0.55, ..., 0.77]  (384 dims)
"Stock prices rose today"  -->  [-0.45, 0.23, -0.12, ..., 0.34]  (384 dims)
                                      ^                    ^
                               Similar texts          Different text
                               = similar vectors       = different vector
```

### 2. Similarity Metrics

| Metric | Formula | Range | Notes |
|--------|---------|-------|-------|
| **Cosine Similarity** | dot(A,B) / (norm(A) * norm(B)) | [-1, 1] | Most common for text |
| **Dot Product** | sum(A_i * B_i) | (-inf, inf) | Faster, used with normalized vectors |
| **L2 Distance** | sqrt(sum((A_i - B_i)^2)) | [0, inf) | Lower = more similar |

Cosine similarity is the standard for text embeddings because it's normalized -- it measures the angle between vectors regardless of magnitude.

### 3. Embedding Models

| Model | Dimensions | Best For | Size |
|-------|-----------|----------|------|
| all-MiniLM-L6-v2 | 384 | Fast, good quality | 80MB |
| all-mpnet-base-v2 | 768 | Higher quality | 420MB |
| e5-large-v2 | 1024 | MTEB leader | 1.3GB |
| bge-large-en-v1.5 | 1024 | Strong retrieval | 1.3GB |
| gte-large-en-v1.5 | 1024 | Versatile | 1.3GB |
| nomic-embed-text-v1.5 | 768 | Open source, strong | 560MB |

### 4. MTEB Leaderboard

MTEB (Massive Text Embedding Benchmark) evaluates embedding models across tasks: retrieval, classification, clustering, pair classification, reranking, and STS (Semantic Text Similarity). Check huggingface.co/spaces/mteb/leaderboard for current rankings.

### 5. Query vs Document Embedding

Some models use different prefixes for queries and documents (asymmetric search):

```python
# E5 model uses prefixes
query_text = "query: What is machine learning?"
doc_text = "passage: Machine learning is a subset of AI..."

# This helps because queries are short questions
# while documents are long passages -- different distributions
```

### 6. Embedding Dimensions Tradeoff

| Dimensions | Storage | Speed | Quality |
|------------|---------|-------|---------|
| 128 | Very small | Very fast | Lower |
| 384 | Small | Fast | Good |
| 768 | Medium | Medium | Very good |
| 1024 | Large | Slower | Best |

Some models support Matryoshka embeddings -- you can truncate to fewer dimensions with graceful quality degradation.

### 7. Batch Embedding for Efficiency

Always embed in batches, not one-at-a-time:
```python
# SLOW: embed one at a time
for doc in documents:
    embedding = model.encode(doc)

# FAST: embed in batches
embeddings = model.encode(documents, batch_size=64)
```

## Code Walkthrough

**Files:** `embedding_retrieval.py`

This script:
1. Loads a sentence-transformer model
2. Embeds documents and queries
3. Computes similarity scores
4. Ranks documents by relevance
5. Shows how embedding quality affects retrieval

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module08_rag/step03_embeddings_for_retrieval
python embedding_retrieval.py
```

## Exercises

1. **Similarity exploration**: Embed 10 sentences and compute all pairwise cosine similarities. Which pairs are most/least similar?

2. **Model comparison**: Embed the same queries with two different models. Do they rank documents in the same order?

3. **Dimension reduction**: Take 768-dim embeddings and truncate to 384, 256, 128. How does retrieval quality change?

4. **Asymmetric search**: Compare retrieval with and without query/passage prefixes using an E5 model.

## Key Takeaway

Text embeddings convert text into vectors where semantic similarity corresponds to vector similarity. For RAG, this means retrieving relevant documents even when they don't share keywords with the query. The choice of embedding model, dimensions, and similarity metric all affect retrieval quality. Use sentence-transformers for easy access to state-of-the-art models, embed in batches for efficiency, and consult the MTEB leaderboard to choose the best model for your use case.
