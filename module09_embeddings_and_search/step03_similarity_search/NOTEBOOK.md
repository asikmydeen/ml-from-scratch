# Step 03: Similarity Search

## Prerequisites
- Completed Step 02 (Sentence Embeddings)
- Understanding of cosine similarity and vector spaces
- Basic familiarity with algorithmic complexity (Big-O notation)

## Big Idea

Once you have embeddings, you need to **find the most similar vectors quickly**. With 1,000 documents, brute-force works fine. With 1,000,000 documents, brute-force takes too long. Approximate Nearest Neighbor (ANN) algorithms trade a small amount of accuracy for massive speed gains, making similarity search practical at scale.

The core question: **how do you find the k closest vectors to a query vector among millions of candidates without comparing against every single one?**

## Key Concepts

### 1. Exact vs Approximate Search

```
Exact (brute force):
  Query vector ──> compare with ALL N vectors ──> sort ──> top-k
  Time: O(N * D)  where D = dimension
  Recall@k: 100% (guaranteed correct)

Approximate (ANN):
  Query vector ──> compare with SUBSET ──> sort ──> top-k
  Time: O(log N) to O(sqrt(N))
  Recall@k: 95-99% (misses some results)
```

The speed-accuracy tradeoff:
```
                Recall@10
    100% |===*
         |    \
     99% |     *===*
         |          \
     95% |           *===*
         |                \_____*
     80% |
         +-----|-----|-----|----->
         0.01  0.1   1    10   ms/query
```

### 2. Index Types Overview

| Index Type | Idea | Build | Query | Recall | Memory |
|-----------|------|-------|-------|--------|--------|
| Flat      | Compare all | O(N) | O(N*D) | 100% | N*D |
| IVF       | Cluster, search nearby | O(N*K) | O(nprobe*N/K) | 95-99% | N*D |
| HNSW      | Navigable graph | O(N*logN) | O(logN) | 98-99% | N*D*1.5 |
| PQ        | Compress vectors | O(N) | O(N*M) | 85-95% | N*M |
| IVF+PQ    | Cluster + compress | O(N*K) | O(nprobe*N/K*M) | 90-97% | N*M |

### 3. IVF (Inverted File Index)

Partition vectors into clusters using k-means. At query time, only search the nearest clusters.

```
Training (k-means clustering):
  Vectors: [v1, v2, v3, ..., vN]
            |   |   |       |
            v   v   v       v
  Clusters: C1  C1  C2  ... C3
            [v1,v2] [v3,...] [vN,...]

Query:
  1. Find nearest centroids to query (nprobe)
  2. Search only vectors in those clusters
  3. Return top-k from searched subset

  nprobe=1:  Search 1 cluster   -> Fast, lower recall
  nprobe=10: Search 10 clusters -> Slower, higher recall
  nprobe=K:  Search all clusters -> Exact (= brute force)
```

Tradeoff parameters:
- `nlist`: Number of clusters (more = smaller clusters = faster search)
- `nprobe`: Number of clusters to search (more = higher recall)

### 4. HNSW (Hierarchical Navigable Small World)

Build a multi-layer graph where each node connects to nearby nodes. Navigate from coarse to fine layers.

```
Layer 2 (sparse):   A -------- D
                    /            \
Layer 1 (medium):  A --- B --- D --- E
                  / \   / \   / \   / \
Layer 0 (dense):  A-B-C-D-E-F-G-H-I-J-K

Query navigation:
  1. Start at top layer, find closest node
  2. Drop to next layer, search neighbors
  3. Repeat until bottom layer
  4. Return k nearest from bottom layer
```

Key parameters:
- `M`: Connections per node (more = better recall, more memory)
- `efConstruction`: Search width during build (more = better graph quality)
- `efSearch`: Search width at query time (more = better recall, slower)

HNSW is the **best general-purpose ANN algorithm** -- good recall, fast queries, no training step.

### 5. Product Quantization (PQ)

Compress vectors by splitting them into subvectors and quantizing each independently.

```
Original (384D float32 = 1536 bytes):
  [0.12, -0.34, 0.56, ..., 0.78]

Split into M=48 subvectors of 8 dims each:
  [0.12,-0.34,...] [0.56,0.23,...] ... [0.78,0.11,...]
       sub_1            sub_2              sub_48

Quantize each to nearest centroid (256 centroids per subspace):
  [centroid_42]    [centroid_7]     ... [centroid_183]

Compressed (48 bytes = 32x compression!):
  [42, 7, ..., 183]

Distance computation uses lookup tables:
  dist = sum(distance_table[i][code[i]] for i in range(M))
```

PQ trades accuracy for massive memory savings. Essential for billion-scale search.

### 6. Speed Benchmarks at Scale

Expected performance on a single CPU core:

```
Vectors    | Flat (ms) | IVF (ms) | HNSW (ms) | IVF+PQ (ms)
-----------|-----------|----------|-----------|------------
1,000      | 0.05      | 0.05     | 0.02      | 0.02
10,000     | 0.5       | 0.1      | 0.03      | 0.05
100,000    | 5.0       | 0.3      | 0.05      | 0.1
1,000,000  | 50.0      | 1.0      | 0.1       | 0.3
10,000,000 | 500.0     | 3.0      | 0.3       | 0.5

(384D vectors, top-10, approximate times)
```

### 7. Choosing the Right Index

Decision tree:
```
N < 10,000?
  YES -> Flat (exact search, fast enough)
  NO  -> Do you have memory for full vectors?
           YES -> HNSW (best recall/speed)
           NO  -> N < 1,000,000?
                    YES -> IVF (good balance)
                    NO  -> IVF+PQ (billion-scale)
```

Rule of thumb:
- **< 10K vectors**: Just use Flat (exact)
- **10K - 1M vectors**: HNSW (best quality, ~1.5x memory)
- **1M - 100M vectors**: IVF with HNSW quantizer
- **> 100M vectors**: IVF + PQ (compressed)

## Code Walkthrough

The script `similarity_search.py` implements and benchmarks:

1. **Brute-force search**: Exact cosine similarity search as baseline
2. **FAISS Flat index**: Exact search using FAISS (optimized brute force)
3. **FAISS IVF**: Cluster-based approximate search with nprobe tuning
4. **FAISS HNSW**: Graph-based approximate search with efSearch tuning
5. **FAISS PQ**: Compressed vectors for memory-efficient search
6. **Benchmark**: Speed and recall comparison at 1K, 10K, and 100K vectors
7. **Parameter tuning**: Shows how nprobe and efSearch affect recall

## How to Run

```bash
cd module09_embeddings_and_search/step03_similarity_search/
python similarity_search.py

# FAISS makes the demo much better:
pip install faiss-cpu   # or faiss-gpu
python similarity_search.py
```

## Exercises

1. **nprobe sweep**: For IVF with nlist=100, sweep nprobe from 1 to 100. Plot recall@10 vs query time. Where is the sweet spot?

2. **HNSW parameter study**: Fix M=32 and vary efSearch from 8 to 256. How does recall change? At what efSearch does recall plateau?

3. **PQ compression**: Compare PQ with M=8, 16, 32, 48 subquantizers on 100K vectors. What is the memory vs recall tradeoff?

4. **Scale test**: Generate 1M random vectors. Compare Flat vs HNSW vs IVF build time and query time. At what N does brute force become impractical?

5. **Real embeddings**: Embed a dataset of 10K+ sentences with sentence-transformers. Index with HNSW and IVF. Is recall different on real vs random vectors?

## Key Takeaway

Brute-force similarity search is O(N) and becomes too slow beyond ~10K vectors. HNSW provides the best general-purpose approximate search (fast builds, fast queries, high recall). For billion-scale datasets, combine IVF clustering with PQ compression. Always measure recall@k against exact search to ensure your approximation is acceptable.
