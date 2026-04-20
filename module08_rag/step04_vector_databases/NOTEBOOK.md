# Step 04: Vector Databases

## Prerequisites
- Understanding of text embeddings (Step 03)
- Basic understanding of nearest neighbor search
- Familiarity with numpy arrays

## The Big Idea

When you have millions of document embeddings, you can't compute cosine similarity against every single one for each query -- it would be too slow. Vector databases solve this by building indexes that enable fast approximate nearest neighbor (ANN) search. Instead of checking every vector (O(n)), they use clever data structures to find the most similar vectors in milliseconds, even with billions of entries.

FAISS (Facebook AI Similarity Search) is the most widely used library for vector search. It provides multiple index types that trade off between speed, accuracy, and memory. For production systems, managed vector databases like ChromaDB, Pinecone, Weaviate, and Qdrant add features like metadata filtering, persistence, and horizontal scaling.

The choice of index type depends on your scale: brute-force search works fine for < 10K vectors, HNSW for < 1M vectors, and IVF+PQ for larger scales. Understanding these tradeoffs is essential for building RAG systems that are both accurate and fast.

## Key Concepts

### 1. Why Vector Databases?

| Scale | Brute Force Time | With ANN Index |
|-------|------------------|----------------|
| 1K vectors | 0.1ms | Not needed |
| 100K vectors | 10ms | 0.5ms |
| 1M vectors | 100ms | 1ms |
| 100M vectors | 10 seconds | 5ms |

### 2. Approximate Nearest Neighbor (ANN)

ANN algorithms find vectors that are PROBABLY the closest, not guaranteed closest. The tradeoff: slightly less accurate results in exchange for dramatically faster search. In practice, recall@10 (fraction of true top-10 results returned) is often 95-99%.

### 3. HNSW (Hierarchical Navigable Small World)

HNSW builds a multi-layer graph where each node connects to nearby vectors. Search starts at the top (sparse) layer and navigates down to find nearest neighbors. It's the most popular ANN algorithm for medium-scale deployments.

### 4. IVF (Inverted File Index)

IVF clusters vectors into groups (like a city divided into neighborhoods). At query time, only the closest clusters are searched. Combined with Product Quantization (PQ) for compression, IVF+PQ handles very large scales efficiently.

### 5. Popular Vector Databases

| Database | Type | Best For | Key Feature |
|----------|------|----------|-------------|
| **FAISS** | Library | Benchmarking, embedded use | Speed, flexibility |
| **ChromaDB** | Embedded DB | Prototyping, small projects | Simple API |
| **Pinecone** | Managed cloud | Production, scaling | Fully managed |
| **Weaviate** | Self-hosted/cloud | Hybrid search | GraphQL API |
| **Qdrant** | Self-hosted/cloud | Performance | Rust-based |
| **pgvector** | PostgreSQL ext | Existing Postgres users | SQL integration |

### 6. Metadata Filtering

Vector databases let you combine vector similarity with metadata filters:
```
Find documents similar to "machine learning"
WHERE category = "tutorial" AND date > "2024-01-01"
```

### 7. Hybrid Search

Combine vector similarity with keyword (BM25) search for best results. Vector search finds semantic matches; keyword search finds exact term matches. Hybrid combines both with configurable weights.

## Code Walkthrough

**Files:** `vector_db_demo.py`

This script:
1. Builds a vector store using FAISS (local, no setup required)
2. Indexes 1000+ document embeddings
3. Queries with different search types
4. Also shows ChromaDB API (if installed)
5. Measures and compares search speed

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module08_rag/step04_vector_databases
pip install faiss-gpu  # or faiss-cpu
pip install chromadb   # optional
python vector_db_demo.py
```

## Exercises

1. **Index type comparison**: Create FAISS Flat, IVF, and HNSW indexes with 100K random vectors. Compare search time and recall@10.

2. **Metadata filtering**: Using ChromaDB, index documents with metadata (category, date). Query with both vector similarity and metadata filters.

3. **Scale test**: Index 1M random vectors in FAISS IVF+PQ. How does search time compare to brute force?

4. **Persistence**: Save a FAISS index to disk and reload it. Verify the same queries return the same results.

## Key Takeaway

Vector databases enable fast similarity search over millions of embeddings using ANN algorithms like HNSW and IVF. FAISS is the standard library for vector search; ChromaDB, Pinecone, and others add database features. The choice depends on scale, infrastructure, and features needed. For RAG, the vector database is the retrieval engine that makes the pipeline fast enough for real-time applications.
