"""
Vector Database Demo
=====================
Build a vector store using FAISS, index documents, query with different
search types. Optionally shows ChromaDB.
"""

import numpy as np
import time

# ============================================================================
# Part 1: Brute Force Search (Baseline)
# ============================================================================

def brute_force_search(query_vec, database_vecs, top_k=5):
    """
    Search by computing cosine similarity with every vector.
    O(n) -- works but doesn't scale.
    """
    # Cosine similarity via dot product (assumes normalized vectors)
    similarities = np.dot(database_vecs, query_vec)
    top_indices = np.argsort(similarities)[::-1][:top_k]
    top_scores = similarities[top_indices]
    return top_indices, top_scores


def demo_brute_force():
    """Show brute force search at different scales."""
    print("=" * 70)
    print("PART 1: BRUTE FORCE SEARCH (BASELINE)")
    print("=" * 70)

    dim = 384  # Typical embedding dimension

    for n_vectors in [1000, 10000, 100000]:
        # Generate random normalized vectors
        np.random.seed(42)
        database = np.random.randn(n_vectors, dim).astype(np.float32)
        database = database / np.linalg.norm(database, axis=1, keepdims=True)

        query = np.random.randn(dim).astype(np.float32)
        query = query / np.linalg.norm(query)

        # Time the search
        start = time.time()
        for _ in range(100):  # Average over 100 queries
            indices, scores = brute_force_search(query, database)
        elapsed = (time.time() - start) / 100 * 1000  # ms per query

        print(f"  {n_vectors:>8,} vectors: {elapsed:.2f} ms/query  (top result score: {scores[0]:.4f})")

    print("\nBrute force works for small datasets but gets slow quickly.")
    print("At 1M+ vectors, we need approximate nearest neighbor (ANN) search.\n")


# ============================================================================
# Part 2: FAISS Index Types
# ============================================================================

def demo_faiss():
    """Demonstrate FAISS with different index types."""
    print("=" * 70)
    print("PART 2: FAISS VECTOR SEARCH")
    print("=" * 70)

    try:
        import faiss

        dim = 384
        n_vectors = 50000
        n_queries = 100

        print(f"\nGenerating {n_vectors:,} random vectors ({dim}D)...")
        np.random.seed(42)
        database = np.random.randn(n_vectors, dim).astype(np.float32)
        queries = np.random.randn(n_queries, dim).astype(np.float32)

        # Normalize for cosine similarity
        faiss.normalize_L2(database)
        faiss.normalize_L2(queries)

        # --- Index Type 1: Flat (Exact, brute force) ---
        print("\n--- IndexFlatIP (Exact Search) ---")
        index_flat = faiss.IndexFlatIP(dim)  # Inner Product = cosine for normalized
        index_flat.add(database)
        print(f"  Index size: {index_flat.ntotal:,} vectors")

        start = time.time()
        D_flat, I_flat = index_flat.search(queries, 10)  # top 10
        flat_time = (time.time() - start) / n_queries * 1000
        print(f"  Search time: {flat_time:.3f} ms/query")

        # --- Index Type 2: IVF (Approximate, with clustering) ---
        print("\n--- IndexIVFFlat (Approximate: cluster-based) ---")
        nlist = 100  # Number of clusters
        quantizer = faiss.IndexFlatIP(dim)
        index_ivf = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)

        index_ivf.train(database)  # Train cluster centroids
        index_ivf.add(database)
        index_ivf.nprobe = 10  # Search 10 of 100 clusters

        start = time.time()
        D_ivf, I_ivf = index_ivf.search(queries, 10)
        ivf_time = (time.time() - start) / n_queries * 1000
        print(f"  Clusters: {nlist}, Probes: {index_ivf.nprobe}")
        print(f"  Search time: {ivf_time:.3f} ms/query")

        # Recall vs exact search
        recall = np.mean([len(set(I_ivf[i]) & set(I_flat[i])) / 10 for i in range(n_queries)])
        print(f"  Recall@10 vs exact: {recall:.1%}")

        # --- Index Type 3: HNSW (Approximate: graph-based) ---
        print("\n--- IndexHNSWFlat (Approximate: graph-based) ---")
        M = 32  # Number of connections per layer
        index_hnsw = faiss.IndexHNSWFlat(dim, M)
        index_hnsw.hnsw.efConstruction = 40
        index_hnsw.hnsw.efSearch = 16

        index_hnsw.add(database)

        start = time.time()
        D_hnsw, I_hnsw = index_hnsw.search(queries, 10)
        hnsw_time = (time.time() - start) / n_queries * 1000
        print(f"  M={M}, efSearch={index_hnsw.hnsw.efSearch}")
        print(f"  Search time: {hnsw_time:.3f} ms/query")

        recall_hnsw = np.mean([len(set(I_hnsw[i]) & set(I_flat[i])) / 10 for i in range(n_queries)])
        print(f"  Recall@10 vs exact: {recall_hnsw:.1%}")

        # Summary table
        print("\n--- Comparison ---")
        print(f"{'Index Type':<25} {'Time (ms/q)':<15} {'Recall@10':<12} {'Notes'}")
        print("-" * 70)
        print(f"{'Flat (exact)':<25} {flat_time:<15.3f} {'100%':<12} {'Guaranteed correct'}")
        print(f"{'IVF (nprobe=10)':<25} {ivf_time:<15.3f} {recall*100:<12.1f} {'Cluster-based ANN'}")
        print(f"{'HNSW (M=32)':<25} {hnsw_time:<15.3f} {recall_hnsw*100:<12.1f} {'Graph-based ANN'}")

        # --- Persistence ---
        print("\n--- Saving/Loading Index ---")
        faiss.write_index(index_flat, "/tmp/faiss_index.bin")
        loaded_index = faiss.read_index("/tmp/faiss_index.bin")
        print(f"  Saved and loaded index with {loaded_index.ntotal:,} vectors")

        D_loaded, I_loaded = loaded_index.search(queries[:1], 5)
        print(f"  Loaded index top-5 same as original: {np.array_equal(I_flat[:1, :5], I_loaded)}")

        return True

    except ImportError:
        print("\nFAISS not installed. Install with:")
        print("  pip install faiss-gpu  # (GPU version)")
        print("  pip install faiss-cpu  # (CPU version)")
        return False


# ============================================================================
# Part 3: ChromaDB Demo
# ============================================================================

def demo_chromadb():
    """Demonstrate ChromaDB for easy vector storage."""
    print("\n" + "=" * 70)
    print("PART 3: CHROMADB (Simple Vector Database)")
    print("=" * 70)

    try:
        import chromadb

        print("\nChromaDB provides a simple API for vector storage and search.\n")

        # Create in-memory client
        client = chromadb.Client()

        # Create a collection
        collection = client.create_collection(
            name="demo_docs",
            metadata={"hnsw:space": "cosine"},
        )

        # Add documents (ChromaDB handles embedding automatically if configured,
        # but here we'll add with pre-computed embeddings for clarity)
        documents = [
            "Machine learning enables computers to learn from data.",
            "Deep learning uses neural networks with many layers.",
            "Natural language processing helps computers understand text.",
            "Computer vision allows machines to interpret images.",
            "Reinforcement learning teaches agents through rewards.",
        ]

        # Simple embeddings for demo (in production, use sentence-transformers)
        np.random.seed(42)
        dim = 128
        embeddings = np.random.randn(len(documents), dim).astype(float).tolist()

        # Add documents with metadata
        collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=[
                {"topic": "ml", "difficulty": "beginner"},
                {"topic": "dl", "difficulty": "intermediate"},
                {"topic": "nlp", "difficulty": "intermediate"},
                {"topic": "cv", "difficulty": "intermediate"},
                {"topic": "rl", "difficulty": "advanced"},
            ],
            ids=[f"doc_{i}" for i in range(len(documents))],
        )

        print(f"Added {collection.count()} documents to collection.\n")

        # Query
        query_embedding = np.random.randn(dim).astype(float).tolist()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=3,
        )

        print("Query results (top 3):")
        for i, (doc, dist) in enumerate(zip(results["documents"][0], results["distances"][0])):
            print(f"  {i+1}. (distance: {dist:.4f}) {doc}")

        # Query with metadata filter
        print("\nQuery with metadata filter (topic='nlp'):")
        filtered = collection.query(
            query_embeddings=[query_embedding],
            n_results=3,
            where={"topic": "nlp"},
        )
        for doc in filtered["documents"][0]:
            print(f"  - {doc}")

        # CRUD operations
        print("\n--- CRUD Operations ---")
        print(f"  Count: {collection.count()}")

        # Get specific document
        result = collection.get(ids=["doc_0"])
        print(f"  Get doc_0: {result['documents'][0][:50]}...")

        # Update
        collection.update(
            ids=["doc_0"],
            documents=["Updated: ML allows computers to learn patterns from data."],
        )
        result = collection.get(ids=["doc_0"])
        print(f"  Updated doc_0: {result['documents'][0][:50]}...")

        # Delete
        collection.delete(ids=["doc_4"])
        print(f"  Deleted doc_4. New count: {collection.count()}")

        print("\nChromaDB is great for prototyping -- simple API, no server needed.")

    except ImportError:
        print("\nChromaDB not installed. Install with: pip install chromadb")
        print("\nChromaDB features:")
        print("  - Simple Python API")
        print("  - Automatic embedding (with sentence-transformers)")
        print("  - Metadata filtering")
        print("  - In-memory or persistent storage")
        print("  - No server required")


# ============================================================================
# Part 4: Search Speed at Scale
# ============================================================================

def benchmark_scale():
    """Benchmark search speed at different scales."""
    print("\n" + "=" * 70)
    print("PART 4: SEARCH SPEED BENCHMARK")
    print("=" * 70)

    dim = 384

    try:
        import faiss

        print(f"\n{'N vectors':<15} {'Build (s)':<12} {'Search (ms/q)':<15} {'Index type'}")
        print("-" * 55)

        for n in [1000, 10000, 50000, 100000]:
            data = np.random.randn(n, dim).astype(np.float32)
            faiss.normalize_L2(data)
            query = np.random.randn(1, dim).astype(np.float32)
            faiss.normalize_L2(query)

            # Use HNSW for all sizes
            start = time.time()
            index = faiss.IndexHNSWFlat(dim, 32)
            index.add(data)
            build_time = time.time() - start

            start = time.time()
            for _ in range(100):
                index.search(query, 10)
            search_time = (time.time() - start) / 100 * 1000

            print(f"{n:<15,} {build_time:<12.2f} {search_time:<15.3f} {'HNSW(M=32)'}")

    except ImportError:
        print("\nFAISS not installed. Showing expected performance:\n")
        print(f"{'N vectors':<15} {'Expected Search Time':<20} {'Index type'}")
        print("-" * 50)
        print(f"{'1,000':<15} {'< 0.1 ms':<20} {'Flat (exact)'}")
        print(f"{'10,000':<15} {'< 0.5 ms':<20} {'HNSW'}")
        print(f"{'100,000':<15} {'< 2 ms':<20} {'HNSW'}")
        print(f"{'1,000,000':<15} {'< 5 ms':<20} {'IVF+HNSW'}")
        print(f"{'10,000,000':<15} {'< 10 ms':<20} {'IVF+PQ'}")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("VECTOR DATABASE DEMO")
    print("=" * 70)
    print("Fast similarity search over large embedding collections.\n")

    demo_brute_force()
    faiss_available = demo_faiss()
    demo_chromadb()
    benchmark_scale()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. Brute force search is O(n) -- too slow for large collections.
2. FAISS provides ANN indexes: Flat (exact), IVF (cluster), HNSW (graph).
3. HNSW is the best general-purpose ANN algorithm (fast, high recall).
4. ChromaDB provides a simple database API with metadata filtering.
5. For production: consider Pinecone (managed) or Qdrant (self-hosted).
6. Always measure recall@k to ensure ANN quality is acceptable.
""")
