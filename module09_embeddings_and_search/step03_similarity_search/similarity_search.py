"""
Similarity Search
==================
Implement brute-force search, then use FAISS with different index types.
Benchmark speed and recall at different scales.
"""

import numpy as np
import time
from typing import List, Tuple

# ============================================================================
# Part 1: Brute-Force Search (Baseline)
# ============================================================================

def brute_force_search(query: np.ndarray, database: np.ndarray,
                       top_k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact nearest neighbor search via cosine similarity.
    Assumes normalized vectors (dot product = cosine similarity).

    Time complexity: O(N * D)
    Space complexity: O(N)
    """
    # Compute similarities with all vectors
    similarities = np.dot(database, query)

    # Get top-k indices
    if top_k >= len(similarities):
        top_indices = np.argsort(similarities)[::-1]
    else:
        # Partial sort is faster than full sort for large N
        top_indices = np.argpartition(similarities, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(similarities[top_indices])[::-1]]

    top_scores = similarities[top_indices]
    return top_indices, top_scores


def demo_brute_force():
    """Demonstrate brute-force search at different scales."""
    print("=" * 70)
    print("PART 1: BRUTE-FORCE SEARCH (BASELINE)")
    print("=" * 70)

    dim = 384  # Typical embedding dimension
    top_k = 10
    n_trials = 50  # Average over multiple queries

    print(f"\n  Dimension: {dim}, Top-k: {top_k}, Trials: {n_trials}")
    print(f"\n  {'N vectors':<15} {'Time (ms/q)':<15} {'Throughput (q/s)'}")
    print(f"  {'-'*45}")

    for n_vectors in [1000, 5000, 10000, 50000, 100000]:
        np.random.seed(42)
        database = np.random.randn(n_vectors, dim).astype(np.float32)
        # Normalize
        database = database / np.linalg.norm(database, axis=1, keepdims=True)

        query = np.random.randn(dim).astype(np.float32)
        query = query / np.linalg.norm(query)

        # Warmup
        _ = brute_force_search(query, database, top_k)

        # Benchmark
        start = time.time()
        for _ in range(n_trials):
            indices, scores = brute_force_search(query, database, top_k)
        elapsed = (time.time() - start) / n_trials * 1000

        throughput = 1000 / elapsed
        print(f"  {n_vectors:<15,} {elapsed:<15.2f} {throughput:<,.0f}")

    print(f"\n  Brute force scales linearly with N.")
    print(f"  At 100K+ vectors, latency becomes noticeable.")
    print(f"  At 1M+ vectors, we need approximate methods.")


# ============================================================================
# Part 2: FAISS Flat Index (Optimized Exact Search)
# ============================================================================

def demo_faiss_flat():
    """Show FAISS Flat index (exact, but optimized)."""
    print("\n" + "=" * 70)
    print("PART 2: FAISS FLAT INDEX (Optimized Exact)")
    print("=" * 70)

    try:
        import faiss

        dim = 384
        n_vectors = 50000
        n_queries = 100
        top_k = 10

        np.random.seed(42)
        database = np.random.randn(n_vectors, dim).astype(np.float32)
        queries = np.random.randn(n_queries, dim).astype(np.float32)

        # Normalize for cosine similarity
        faiss.normalize_L2(database)
        faiss.normalize_L2(queries)

        # Build index
        print(f"\n  Building Flat index ({n_vectors:,} vectors, {dim}D)...")
        start = time.time()
        index = faiss.IndexFlatIP(dim)  # Inner Product = cosine for normalized
        index.add(database)
        build_time = time.time() - start
        print(f"  Build time: {build_time:.3f}s")
        print(f"  Index size: {index.ntotal:,} vectors")

        # Search
        start = time.time()
        distances, indices = index.search(queries, top_k)
        search_time = (time.time() - start) / n_queries * 1000
        print(f"  Query time: {search_time:.3f} ms/query")

        # Compare with numpy brute force
        start = time.time()
        for q in queries:
            brute_force_search(q, database, top_k)
        numpy_time = (time.time() - start) / n_queries * 1000
        print(f"  NumPy brute force: {numpy_time:.3f} ms/query")
        print(f"  FAISS speedup: {numpy_time/search_time:.1f}x")

        # Show sample results
        print(f"\n  Sample query results (query 0, top 5):")
        for i in range(5):
            print(f"    {i+1}. index={indices[0][i]:<8} score={distances[0][i]:.4f}")

        return True

    except ImportError:
        print("\n  FAISS not installed. Install: pip install faiss-cpu")
        print("  FAISS Flat is 2-10x faster than numpy brute force")
        print("  because it uses optimized BLAS and SIMD instructions.")
        return False


# ============================================================================
# Part 3: IVF Index (Cluster-based ANN)
# ============================================================================

def demo_ivf():
    """Demonstrate IVF (Inverted File) index."""
    print("\n" + "=" * 70)
    print("PART 3: IVF INDEX (Cluster-based Approximate)")
    print("=" * 70)

    try:
        import faiss

        dim = 384
        n_vectors = 50000
        n_queries = 100
        top_k = 10

        np.random.seed(42)
        database = np.random.randn(n_vectors, dim).astype(np.float32)
        queries = np.random.randn(n_queries, dim).astype(np.float32)
        faiss.normalize_L2(database)
        faiss.normalize_L2(queries)

        # Ground truth from exact search
        index_flat = faiss.IndexFlatIP(dim)
        index_flat.add(database)
        D_exact, I_exact = index_flat.search(queries, top_k)

        # Build IVF index
        nlist = 100  # Number of clusters
        print(f"\n  Building IVF index (nlist={nlist})...")
        quantizer = faiss.IndexFlatIP(dim)
        index_ivf = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)

        start = time.time()
        index_ivf.train(database)
        index_ivf.add(database)
        build_time = time.time() - start
        print(f"  Build time: {build_time:.3f}s (includes k-means training)")

        # Sweep nprobe values
        print(f"\n  {'nprobe':<10} {'Time (ms/q)':<15} {'Recall@{top_k}':<15} {'Speedup vs Flat'}")
        print(f"  {'-'*55}")

        flat_time = None
        start = time.time()
        _ = index_flat.search(queries, top_k)
        flat_time = (time.time() - start) / n_queries * 1000

        for nprobe in [1, 2, 5, 10, 20, 50, 100]:
            index_ivf.nprobe = nprobe

            start = time.time()
            D_ivf, I_ivf = index_ivf.search(queries, top_k)
            query_time = (time.time() - start) / n_queries * 1000

            # Compute recall
            recall = np.mean([
                len(set(I_ivf[i]) & set(I_exact[i])) / top_k
                for i in range(n_queries)
            ])

            speedup = flat_time / query_time if query_time > 0 else float('inf')
            print(f"  {nprobe:<10} {query_time:<15.3f} {recall:<15.1%} {speedup:.1f}x")

        print(f"\n  nprobe controls the recall/speed tradeoff.")
        print(f"  nprobe=10 typically gives >95% recall with 5-10x speedup.")

    except ImportError:
        print("\n  FAISS not installed.")
        print("\n  IVF concept:")
        print("  1. Partition N vectors into K clusters (k-means)")
        print("  2. At query time, find nearest cluster centroids")
        print("  3. Search only vectors in those clusters (nprobe)")
        print("  4. nprobe=1: fast, low recall; nprobe=K: exact")


# ============================================================================
# Part 4: HNSW Index (Graph-based ANN)
# ============================================================================

def demo_hnsw():
    """Demonstrate HNSW (Hierarchical Navigable Small World) index."""
    print("\n" + "=" * 70)
    print("PART 4: HNSW INDEX (Graph-based Approximate)")
    print("=" * 70)

    try:
        import faiss

        dim = 384
        n_vectors = 50000
        n_queries = 100
        top_k = 10

        np.random.seed(42)
        database = np.random.randn(n_vectors, dim).astype(np.float32)
        queries = np.random.randn(n_queries, dim).astype(np.float32)
        faiss.normalize_L2(database)
        faiss.normalize_L2(queries)

        # Ground truth
        index_flat = faiss.IndexFlatIP(dim)
        index_flat.add(database)
        D_exact, I_exact = index_flat.search(queries, top_k)

        # Build HNSW
        M = 32  # Connections per node
        print(f"\n  Building HNSW index (M={M})...")
        index_hnsw = faiss.IndexHNSWFlat(dim, M)
        index_hnsw.hnsw.efConstruction = 40

        start = time.time()
        index_hnsw.add(database)
        build_time = time.time() - start
        print(f"  Build time: {build_time:.3f}s")

        # Sweep efSearch values
        print(f"\n  {'efSearch':<10} {'Time (ms/q)':<15} {'Recall@{top_k}':<15}")
        print(f"  {'-'*40}")

        for ef_search in [8, 16, 32, 64, 128, 256]:
            index_hnsw.hnsw.efSearch = ef_search

            start = time.time()
            D_hnsw, I_hnsw = index_hnsw.search(queries, top_k)
            query_time = (time.time() - start) / n_queries * 1000

            recall = np.mean([
                len(set(I_hnsw[i]) & set(I_exact[i])) / top_k
                for i in range(n_queries)
            ])

            print(f"  {ef_search:<10} {query_time:<15.3f} {recall:<15.1%}")

        print(f"\n  HNSW is the best general-purpose ANN algorithm.")
        print(f"  No training step needed (unlike IVF).")
        print(f"  High recall even at low efSearch values.")

    except ImportError:
        print("\n  FAISS not installed.")
        print("\n  HNSW concept:")
        print("  1. Build multi-layer graph (each vector = node)")
        print("  2. Top layers: sparse connections (long-range)")
        print("  3. Bottom layers: dense connections (local)")
        print("  4. Navigate from top to bottom to find nearest neighbors")
        print("  5. No training required, just add vectors")


# ============================================================================
# Part 5: Product Quantization (Compressed Search)
# ============================================================================

def demo_pq():
    """Demonstrate Product Quantization for memory-efficient search."""
    print("\n" + "=" * 70)
    print("PART 5: PRODUCT QUANTIZATION (Memory-Efficient)")
    print("=" * 70)

    try:
        import faiss

        dim = 384
        n_vectors = 50000
        n_queries = 100
        top_k = 10

        np.random.seed(42)
        database = np.random.randn(n_vectors, dim).astype(np.float32)
        queries = np.random.randn(n_queries, dim).astype(np.float32)
        faiss.normalize_L2(database)
        faiss.normalize_L2(queries)

        # Ground truth
        index_flat = faiss.IndexFlatIP(dim)
        index_flat.add(database)
        D_exact, I_exact = index_flat.search(queries, top_k)

        # Memory comparison
        flat_memory = n_vectors * dim * 4  # float32 = 4 bytes
        print(f"\n  Flat index memory: {flat_memory / 1e6:.1f} MB")

        # Build PQ index with different M values
        print(f"\n  {'M (subquant)':<15} {'Memory (MB)':<15} {'Compression':<15} {'Recall@{top_k}':<15} {'Time (ms/q)'}")
        print(f"  {'-'*75}")

        for m_pq in [8, 16, 32, 48]:
            # IVF + PQ for combined clustering and compression
            nlist = 100
            quantizer = faiss.IndexFlatIP(dim)
            index_pq = faiss.IndexIVFPQ(quantizer, dim, nlist, m_pq, 8)  # 8 bits per code

            index_pq.train(database)
            index_pq.add(database)
            index_pq.nprobe = 10

            # Memory: each vector stored as m_pq bytes (8 bits per subquantizer)
            pq_memory = n_vectors * m_pq  # bytes
            compression = flat_memory / pq_memory

            start = time.time()
            D_pq, I_pq = index_pq.search(queries, top_k)
            query_time = (time.time() - start) / n_queries * 1000

            recall = np.mean([
                len(set(I_pq[i]) & set(I_exact[i])) / top_k
                for i in range(n_queries)
            ])

            print(f"  {m_pq:<15} {pq_memory/1e6:<15.2f} {compression:<15.0f}x {recall:<15.1%} {query_time:.3f}")

        print(f"\n  PQ is essential for billion-scale search:")
        print(f"  1B vectors * 384D * 4B = 1.5 TB (Flat)")
        print(f"  1B vectors * 48 bytes  = 48 GB  (PQ, 32x compression)")

    except ImportError:
        print("\n  FAISS not installed.")
        print("\n  Product Quantization concept:")
        print("  1. Split each 384D vector into M subvectors")
        print("  2. Quantize each subvector to nearest centroid (256 centroids)")
        print("  3. Store only centroid IDs (1 byte each)")
        print("  4. 384D float32 (1536 bytes) -> 48 bytes (32x compression)")
        print("  5. Distance computed via lookup tables (very fast)")


# ============================================================================
# Part 6: Full Benchmark Comparison
# ============================================================================

def demo_benchmark():
    """Compare all index types."""
    print("\n" + "=" * 70)
    print("PART 6: FULL BENCHMARK COMPARISON")
    print("=" * 70)

    try:
        import faiss

        dim = 384
        top_k = 10
        n_queries = 100

        np.random.seed(42)
        queries = np.random.randn(n_queries, dim).astype(np.float32)
        faiss.normalize_L2(queries)

        for n_vectors in [10000, 50000, 100000]:
            print(f"\n  --- {n_vectors:,} vectors ({dim}D) ---")

            database = np.random.randn(n_vectors, dim).astype(np.float32)
            faiss.normalize_L2(database)

            # Exact (ground truth)
            index_flat = faiss.IndexFlatIP(dim)
            index_flat.add(database)
            start = time.time()
            D_exact, I_exact = index_flat.search(queries, top_k)
            flat_time = (time.time() - start) / n_queries * 1000

            results = [("Flat (exact)", flat_time, 1.0)]

            # IVF
            nlist = min(100, n_vectors // 100)
            quantizer = faiss.IndexFlatIP(dim)
            index_ivf = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            index_ivf.train(database)
            index_ivf.add(database)
            index_ivf.nprobe = 10

            start = time.time()
            D_ivf, I_ivf = index_ivf.search(queries, top_k)
            ivf_time = (time.time() - start) / n_queries * 1000
            ivf_recall = np.mean([len(set(I_ivf[i]) & set(I_exact[i])) / top_k for i in range(n_queries)])
            results.append(("IVF (nprobe=10)", ivf_time, ivf_recall))

            # HNSW
            index_hnsw = faiss.IndexHNSWFlat(dim, 32)
            index_hnsw.hnsw.efConstruction = 40
            index_hnsw.hnsw.efSearch = 32
            index_hnsw.add(database)

            start = time.time()
            D_hnsw, I_hnsw = index_hnsw.search(queries, top_k)
            hnsw_time = (time.time() - start) / n_queries * 1000
            hnsw_recall = np.mean([len(set(I_hnsw[i]) & set(I_exact[i])) / top_k for i in range(n_queries)])
            results.append(("HNSW (M=32)", hnsw_time, hnsw_recall))

            # IVF+PQ
            nlist_pq = min(100, n_vectors // 100)
            quantizer_pq = faiss.IndexFlatIP(dim)
            index_ivfpq = faiss.IndexIVFPQ(quantizer_pq, dim, nlist_pq, 48, 8)
            index_ivfpq.train(database)
            index_ivfpq.add(database)
            index_ivfpq.nprobe = 10

            start = time.time()
            D_pq, I_pq = index_ivfpq.search(queries, top_k)
            pq_time = (time.time() - start) / n_queries * 1000
            pq_recall = np.mean([len(set(I_pq[i]) & set(I_exact[i])) / top_k for i in range(n_queries)])
            results.append(("IVF+PQ (M=48)", pq_time, pq_recall))

            # Print comparison
            print(f"  {'Index':<25} {'Time (ms/q)':<15} {'Recall@10':<12} {'Speedup'}")
            print(f"  {'-'*60}")
            for name, t, recall in results:
                speedup = flat_time / t if t > 0 else float('inf')
                print(f"  {name:<25} {t:<15.3f} {recall:<12.1%} {speedup:.1f}x")

    except ImportError:
        print("\n  FAISS not installed. Expected comparison results:\n")

        print(f"  --- 100,000 vectors (384D) ---")
        print(f"  {'Index':<25} {'Time (ms/q)':<15} {'Recall@10':<12} {'Memory'}")
        print(f"  {'-'*60}")
        print(f"  {'Flat (exact)':<25} {'~5.0':<15} {'100%':<12} {'150 MB'}")
        print(f"  {'IVF (nprobe=10)':<25} {'~0.3':<15} {'~96%':<12} {'150 MB'}")
        print(f"  {'HNSW (M=32)':<25} {'~0.05':<15} {'~99%':<12} {'225 MB'}")
        print(f"  {'IVF+PQ (M=48)':<25} {'~0.1':<15} {'~92%':<12} {'~5 MB'}")


# ============================================================================
# Part 7: Choosing the Right Index (Decision Guide)
# ============================================================================

def show_decision_guide():
    """Help users choose the right index for their use case."""
    print("\n" + "=" * 70)
    print("PART 7: INDEX SELECTION GUIDE")
    print("=" * 70)

    print("""
  Decision tree for choosing an ANN index:

  Q: How many vectors?
  |
  +-- < 10,000
  |   -> Use Flat (exact search is fast enough)
  |
  +-- 10,000 - 1,000,000
  |   |
  |   +-- Need best recall?
  |   |   -> HNSW (M=32, efSearch=64)
  |   |
  |   +-- Need fast build?
  |   |   -> IVF (nlist=sqrt(N), nprobe=10)
  |   |
  |   +-- Memory constrained?
  |       -> IVF + PQ
  |
  +-- > 1,000,000
      |
      +-- Memory is not an issue?
      |   -> HNSW (uses ~1.5x memory)
      |
      +-- Memory constrained?
          -> IVF + PQ (essential for billion-scale)

  FAISS index factory strings (shorthand):
    "Flat"           -> Exact search
    "IVF100,Flat"    -> IVF with 100 clusters
    "HNSW32"         -> HNSW with M=32
    "IVF100,PQ48"    -> IVF + PQ with 48 subquantizers
    "IVF100,HNSW32"  -> IVF with HNSW quantizer

  Usage:
    index = faiss.index_factory(384, "IVF100,Flat", faiss.METRIC_INNER_PRODUCT)
    index.train(data)
    index.add(data)

  Key rules:
    1. Start with Flat. Only switch when it's too slow.
    2. HNSW is the safe default for most use cases.
    3. Always measure recall@k against exact search.
    4. Tune nprobe/efSearch to hit your recall target.
    5. PQ is worth it only when memory is the bottleneck.
""")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("SIMILARITY SEARCH")
    print("=" * 70)
    print("From brute force to approximate nearest neighbors.\n")

    demo_brute_force()
    demo_faiss_flat()
    demo_ivf()
    demo_hnsw()
    demo_pq()
    demo_benchmark()
    show_decision_guide()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. Brute force is O(N*D) -- works for < 10K vectors.
2. IVF clusters vectors and searches only nearby clusters.
3. HNSW builds a navigable graph -- best general-purpose ANN.
4. PQ compresses vectors 32x -- essential for billion-scale.
5. Always measure recall@k to validate approximation quality.
6. FAISS provides optimized implementations of all these algorithms.
7. Start simple (Flat), upgrade only when performance requires it.
""")
