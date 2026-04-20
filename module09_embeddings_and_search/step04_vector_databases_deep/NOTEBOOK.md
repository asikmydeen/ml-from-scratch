# Step 04: Vector Databases (Deep Dive)

## Prerequisites
- Completed Step 03 (Similarity Search)
- Understanding of ANN algorithms (HNSW, IVF, PQ)
- Familiarity with database concepts (CRUD, indexing, filtering)

## Big Idea

A vector database is more than just a vector index. While FAISS handles the similarity search algorithm, a full vector database adds **persistence, metadata filtering, CRUD operations, hybrid search, and production features** like replication, access control, and monitoring. Understanding when to use a bare index vs a full database is key to building production search systems.

## Key Concepts

### 1. Vector Index vs Vector Database

```
Vector Index (FAISS):          Vector Database (Qdrant, Pinecone):
+-------------------+          +-----------------------------+
| ANN search        |          | ANN search                  |
| Build/query       |          | CRUD (create/read/update/   |
| Save/load binary  |          |       delete)               |
+-------------------+          | Metadata storage + filtering|
                               | Persistence (disk/cloud)    |
                               | API (REST/gRPC)             |
                               | Replication + sharding      |
                               | Access control              |
                               | Monitoring + metrics        |
                               +-----------------------------+
```

Use FAISS when: prototyping, batch processing, embeddings fit in memory, simple search.
Use a database when: production system, need CRUD, metadata filtering, persistence, multi-user.

### 2. Popular Vector Databases

| Database    | Type      | ANN Engine | Key Feature         | Best For        |
|-------------|-----------|------------|---------------------|-----------------|
| FAISS       | Library   | Multiple   | Speed, flexibility  | Research, batch |
| ChromaDB    | Embedded  | HNSW       | Simple Python API   | Prototyping     |
| Qdrant      | Server    | HNSW       | Rich filtering      | Production      |
| Pinecone    | Managed   | Proprietary| Zero ops            | Enterprise      |
| Weaviate    | Server    | HNSW       | GraphQL, modules    | Multi-modal     |
| Milvus      | Server    | Multiple   | Scalability         | Large scale     |
| pgvector    | Extension | IVF/HNSW  | PostgreSQL native   | Existing PG     |

### 3. Schema Design

Vector databases store vectors alongside structured metadata:

```
Document record:
{
    "id": "doc_001",
    "vector": [0.12, -0.34, 0.56, ...],   # 384D embedding
    "metadata": {
        "source": "ml_textbook.pdf",
        "chapter": 3,
        "topic": "neural_networks",
        "date": "2024-01-15",
        "language": "en",
        "chunk_index": 7,
    },
    "text": "Neural networks consist of..."  # Original text
}
```

Design principles:
- Store original text alongside vectors (for display)
- Include metadata for filtering (source, date, topic)
- Use chunk IDs to link back to parent documents
- Keep metadata flat (most DBs do not support nested objects)

### 4. Metadata Filtering

Pre-filter or post-filter search results using metadata:

```
Pre-filtering (filter THEN search):
  All vectors -> filter by metadata -> ANN search on subset
  Pro: Exact filter results
  Con: Smaller search space may hurt recall

Post-filtering (search THEN filter):
  All vectors -> ANN search -> filter results by metadata
  Pro: Full search space
  Con: May return fewer than k results

Hybrid (most modern DBs):
  Filter-aware ANN search (modifies graph traversal)
  Best of both worlds
```

Example queries:
```python
# Search only recent documents
results = collection.query(
    query_vector=query_emb,
    filter={"date": {"$gte": "2024-01-01"}},
    top_k=10
)

# Search specific topic
results = collection.query(
    query_vector=query_emb,
    filter={"topic": "neural_networks"},
    top_k=10
)

# Combine multiple filters
results = collection.query(
    query_vector=query_emb,
    filter={
        "$and": [
            {"language": "en"},
            {"chapter": {"$in": [3, 4, 5]}}
        ]
    },
    top_k=10
)
```

### 5. Hybrid Search (Vector + Keyword)

Combine semantic search with traditional keyword search:

```
Query: "transformer attention mechanism"

Vector search:  "Self-attention computes relationships..." (score: 0.82)
Keyword search: "The transformer uses attention..."       (score: 0.75)

Hybrid (RRF fusion):
  final_score = 1/(k + rank_vector) + 1/(k + rank_keyword)

  This captures BOTH semantic meaning AND exact keyword matches.
```

Reciprocal Rank Fusion (RRF) is the standard method:
```
RRF_score(doc) = sum( 1 / (k + rank_i(doc)) for each search method )

k = 60 (standard constant)
```

### 6. Persistence and Durability

```
In-memory only (FAISS):
  - Lost on restart
  - Must rebuild from source
  - Fastest performance

Embedded persistent (ChromaDB, LanceDB):
  - SQLite + files on disk
  - Survives restarts
  - Single-process access

Client-server (Qdrant, Milvus):
  - Dedicated server process
  - Multiple clients
  - WAL (Write-Ahead Log) for durability
  - Snapshots and backups

Managed cloud (Pinecone):
  - No infrastructure to manage
  - Automatic scaling and replication
  - Pay per use
```

### 7. Scaling Strategies

For large-scale deployments:

```
Vertical scaling (bigger machine):
  - More RAM = more vectors in memory
  - Limit: single machine resources

Sharding (split across machines):
  - Partition vectors by hash or range
  - Each shard handles a subset
  - Merge results from all shards

Replication (copies for reads):
  - Multiple read replicas
  - Write to primary, read from replicas
  - Higher throughput, fault tolerance

                    Load Balancer
                    /     |     \
              Shard 1  Shard 2  Shard 3
              /    \   /    \   /    \
           R1a   R1b R2a  R2b R3a  R3b
           (replicas for each shard)
```

## Code Walkthrough

The script `vector_db_comparison.py` builds the same search application with two backends:

1. **FAISS backend**: Raw FAISS index with numpy metadata
2. **ChromaDB backend**: Full database with CRUD and metadata filtering
3. **CRUD operations**: Create, read, update, delete documents
4. **Metadata filtering**: Filter search by document attributes
5. **Hybrid search**: Combine vector similarity with keyword matching
6. **API comparison**: Side-by-side code for both backends

## How to Run

```bash
cd module09_embeddings_and_search/step04_vector_databases_deep/
python vector_db_comparison.py

# For ChromaDB features:
pip install chromadb
python vector_db_comparison.py
```

## Exercises

1. **Persistence test**: Save a ChromaDB collection to disk, restart Python, reload and search. Verify results match.

2. **Filter performance**: Create 100K vectors with random metadata. Compare search time with and without metadata filters. How does filter selectivity affect performance?

3. **Hybrid search**: Implement Reciprocal Rank Fusion (RRF) to combine vector search and BM25 keyword search. Compare hybrid results against vector-only and keyword-only.

4. **Schema design**: Design a vector database schema for a documentation search system. Consider: document hierarchy, versioning, access control, language.

## Key Takeaway

Vector databases add persistence, CRUD, metadata filtering, and production features on top of ANN search algorithms. For prototyping, ChromaDB with its simple Python API is ideal. For production, choose based on your scale, filtering needs, and operational requirements. Always start simple (FAISS or ChromaDB) and upgrade to a full database only when you need the extra features.
