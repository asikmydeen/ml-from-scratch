"""
Vector Database Comparison
===========================
Build the same search app with FAISS and ChromaDB.
Show CRUD operations, metadata filtering, hybrid search.
"""

import numpy as np
import time
from typing import List, Dict, Optional, Tuple

# ============================================================================
# Shared Document Collection
# ============================================================================

DOCUMENTS = [
    {
        "id": "doc_001",
        "text": "Machine learning enables computers to learn patterns from data without explicit programming.",
        "metadata": {"topic": "ml", "difficulty": "beginner", "year": 2023},
    },
    {
        "id": "doc_002",
        "text": "Deep learning uses neural networks with many layers to model complex representations.",
        "metadata": {"topic": "dl", "difficulty": "intermediate", "year": 2023},
    },
    {
        "id": "doc_003",
        "text": "Natural language processing helps computers understand and generate human language.",
        "metadata": {"topic": "nlp", "difficulty": "intermediate", "year": 2024},
    },
    {
        "id": "doc_004",
        "text": "Computer vision enables machines to interpret and understand visual information from images.",
        "metadata": {"topic": "cv", "difficulty": "intermediate", "year": 2023},
    },
    {
        "id": "doc_005",
        "text": "Reinforcement learning teaches agents to make decisions through trial and error rewards.",
        "metadata": {"topic": "rl", "difficulty": "advanced", "year": 2024},
    },
    {
        "id": "doc_006",
        "text": "Transfer learning reuses pre-trained models for new tasks, reducing training time and data needs.",
        "metadata": {"topic": "ml", "difficulty": "intermediate", "year": 2024},
    },
    {
        "id": "doc_007",
        "text": "The transformer architecture uses self-attention to process sequences in parallel efficiently.",
        "metadata": {"topic": "dl", "difficulty": "advanced", "year": 2023},
    },
    {
        "id": "doc_008",
        "text": "Convolutional neural networks detect spatial patterns in images using learned filters.",
        "metadata": {"topic": "cv", "difficulty": "intermediate", "year": 2023},
    },
    {
        "id": "doc_009",
        "text": "Gradient descent optimizes model parameters by computing gradients of the loss function.",
        "metadata": {"topic": "ml", "difficulty": "beginner", "year": 2023},
    },
    {
        "id": "doc_010",
        "text": "Large language models like GPT generate human-like text using autoregressive transformers.",
        "metadata": {"topic": "nlp", "difficulty": "advanced", "year": 2024},
    },
    {
        "id": "doc_011",
        "text": "Random forests combine multiple decision trees for robust and accurate predictions.",
        "metadata": {"topic": "ml", "difficulty": "beginner", "year": 2023},
    },
    {
        "id": "doc_012",
        "text": "BERT learns bidirectional text representations using masked language modeling.",
        "metadata": {"topic": "nlp", "difficulty": "advanced", "year": 2023},
    },
    {
        "id": "doc_013",
        "text": "Data augmentation artificially increases training data diversity to prevent overfitting.",
        "metadata": {"topic": "ml", "difficulty": "beginner", "year": 2024},
    },
    {
        "id": "doc_014",
        "text": "Attention mechanisms allow models to focus on the most relevant parts of input data.",
        "metadata": {"topic": "dl", "difficulty": "intermediate", "year": 2024},
    },
    {
        "id": "doc_015",
        "text": "Word embeddings represent words as dense vectors where similar words are close together.",
        "metadata": {"topic": "nlp", "difficulty": "beginner", "year": 2023},
    },
]


def get_embeddings(texts: List[str], model=None) -> np.ndarray:
    """Embed texts using model or hash-based fallback."""
    if model is not None:
        return model.encode(texts, show_progress_bar=False, normalize_embeddings=True)

    dim = 384
    embeddings = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in text.lower().split():
            idx = hash(word) % dim
            embeddings[i, idx] += 1.0
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return (embeddings / norms).astype(np.float32)


# ============================================================================
# Part 1: FAISS Backend
# ============================================================================

class FAISSSearchEngine:
    """Search engine using raw FAISS index + numpy metadata."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.documents = []
        self.embeddings = None
        self.index = None
        self.model = None

        # Try loading sentence-transformer
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
        except ImportError:
            pass

    def add_documents(self, documents: List[Dict]):
        """Add documents to the index."""
        self.documents = list(documents)
        texts = [d["text"] for d in documents]
        self.embeddings = get_embeddings(texts, self.model)

        try:
            import faiss
            # Normalize for cosine similarity
            emb_copy = self.embeddings.copy()
            faiss.normalize_L2(emb_copy)
            self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.index.add(emb_copy)
        except ImportError:
            self.index = None

    def search(self, query: str, top_k: int = 5,
               metadata_filter: Optional[Dict] = None) -> List[Dict]:
        """Search with optional metadata filtering (post-filter)."""
        query_emb = get_embeddings([query], self.model)

        if self.index is not None:
            import faiss
            q = query_emb.copy()
            faiss.normalize_L2(q)
            # Retrieve more than needed for post-filtering
            fetch_k = min(top_k * 3, len(self.documents))
            scores, indices = self.index.search(q, fetch_k)
            candidates = [(int(indices[0][i]), float(scores[0][i]))
                          for i in range(fetch_k) if indices[0][i] >= 0]
        else:
            # Numpy fallback
            sims = np.dot(self.embeddings, query_emb.T).squeeze()
            ranked = np.argsort(sims)[::-1]
            candidates = [(int(idx), float(sims[idx])) for idx in ranked]

        # Post-filter by metadata
        results = []
        for idx, score in candidates:
            if len(results) >= top_k:
                break
            doc = self.documents[idx]
            if metadata_filter and not self._matches_filter(doc, metadata_filter):
                continue
            results.append({
                "id": doc["id"],
                "text": doc["text"],
                "metadata": doc["metadata"],
                "score": score,
            })

        return results

    def _matches_filter(self, doc: Dict, filter_dict: Dict) -> bool:
        """Check if document matches metadata filter."""
        for key, value in filter_dict.items():
            meta_val = doc.get("metadata", {}).get(key)
            if isinstance(value, dict):
                # Handle operators like $gte, $in
                for op, op_val in value.items():
                    if op == "$gte" and (meta_val is None or meta_val < op_val):
                        return False
                    if op == "$lte" and (meta_val is None or meta_val > op_val):
                        return False
                    if op == "$in" and meta_val not in op_val:
                        return False
            else:
                if meta_val != value:
                    return False
        return True

    def get_document(self, doc_id: str) -> Optional[Dict]:
        """Get a specific document by ID."""
        for doc in self.documents:
            if doc["id"] == doc_id:
                return doc
        return None

    def update_document(self, doc_id: str, new_text: str):
        """Update a document (requires re-indexing in FAISS)."""
        for i, doc in enumerate(self.documents):
            if doc["id"] == doc_id:
                doc["text"] = new_text
                # Must re-embed and re-index
                self.add_documents(self.documents)
                return True
        return False

    def delete_document(self, doc_id: str):
        """Delete a document (requires re-indexing in FAISS)."""
        self.documents = [d for d in self.documents if d["id"] != doc_id]
        if self.documents:
            self.add_documents(self.documents)
        return True


def demo_faiss_backend():
    """Demonstrate FAISS search backend."""
    print("=" * 70)
    print("PART 1: FAISS BACKEND")
    print("=" * 70)

    engine = FAISSSearchEngine()
    engine.add_documents(DOCUMENTS)

    print(f"\n  Indexed {len(DOCUMENTS)} documents")
    index_type = "FAISS" if engine.index is not None else "NumPy (FAISS not installed)"
    print(f"  Index type: {index_type}")
    model_type = "sentence-transformer" if engine.model else "hash-based pseudo-embeddings"
    print(f"  Embeddings: {model_type}")

    # Basic search
    query = "How do neural networks learn?"
    print(f"\n  Search: '{query}'")
    results = engine.search(query, top_k=3)
    for i, r in enumerate(results, 1):
        print(f"    {i}. (score: {r['score']:.4f}) [{r['metadata']['topic']}] {r['text'][:60]}...")

    # Filtered search
    print(f"\n  Search with filter (topic='nlp'):")
    results = engine.search(query, top_k=3, metadata_filter={"topic": "nlp"})
    for i, r in enumerate(results, 1):
        print(f"    {i}. (score: {r['score']:.4f}) [{r['metadata']['topic']}] {r['text'][:60]}...")

    # CRUD
    print(f"\n  CRUD operations:")
    doc = engine.get_document("doc_001")
    print(f"    GET doc_001: {doc['text'][:50]}...")

    engine.update_document("doc_001", "Updated: ML lets computers learn from data automatically.")
    doc = engine.get_document("doc_001")
    print(f"    UPDATE doc_001: {doc['text'][:50]}...")

    engine.delete_document("doc_015")
    print(f"    DELETE doc_015. Count: {len(engine.documents)}")

    print(f"\n  FAISS limitations:")
    print(f"    - No native metadata filtering (must post-filter)")
    print(f"    - Update/delete requires full re-index")
    print(f"    - No persistence API (manual save/load)")
    print(f"    - No concurrent access control")

    return engine


# ============================================================================
# Part 2: ChromaDB Backend
# ============================================================================

def demo_chromadb_backend():
    """Demonstrate ChromaDB search backend."""
    print("\n" + "=" * 70)
    print("PART 2: CHROMADB BACKEND")
    print("=" * 70)

    try:
        import chromadb

        client = chromadb.Client()  # In-memory

        # Create collection
        collection = client.create_collection(
            name="ml_docs",
            metadata={"hnsw:space": "cosine"},
        )

        # Add documents (ChromaDB can auto-embed, but we provide embeddings for consistency)
        texts = [d["text"] for d in DOCUMENTS]
        embeddings = get_embeddings(texts).tolist()

        collection.add(
            ids=[d["id"] for d in DOCUMENTS],
            documents=texts,
            embeddings=embeddings,
            metadatas=[d["metadata"] for d in DOCUMENTS],
        )

        print(f"\n  Added {collection.count()} documents to ChromaDB")

        # Basic search
        query = "How do neural networks learn?"
        query_emb = get_embeddings([query]).tolist()

        print(f"\n  Search: '{query}'")
        results = collection.query(
            query_embeddings=query_emb,
            n_results=3,
        )
        for i in range(len(results["documents"][0])):
            doc = results["documents"][0][i]
            dist = results["distances"][0][i]
            meta = results["metadatas"][0][i]
            print(f"    {i+1}. (dist: {dist:.4f}) [{meta['topic']}] {doc[:60]}...")

        # Filtered search
        print(f"\n  Search with filter (topic='nlp'):")
        results = collection.query(
            query_embeddings=query_emb,
            n_results=3,
            where={"topic": "nlp"},
        )
        for i in range(len(results["documents"][0])):
            doc = results["documents"][0][i]
            meta = results["metadatas"][0][i]
            print(f"    {i+1}. [{meta['topic']}] {doc[:60]}...")

        # Advanced filter
        print(f"\n  Search with complex filter (year >= 2024 AND difficulty != 'beginner'):")
        results = collection.query(
            query_embeddings=query_emb,
            n_results=5,
            where={
                "$and": [
                    {"year": {"$gte": 2024}},
                    {"difficulty": {"$ne": "beginner"}},
                ]
            },
        )
        for i in range(len(results["documents"][0])):
            doc = results["documents"][0][i]
            meta = results["metadatas"][0][i]
            print(f"    {i+1}. [{meta['topic']}, {meta['year']}, {meta['difficulty']}] {doc[:50]}...")

        # CRUD operations
        print(f"\n  CRUD operations:")

        # Read
        result = collection.get(ids=["doc_001"])
        print(f"    GET doc_001: {result['documents'][0][:50]}...")

        # Update
        collection.update(
            ids=["doc_001"],
            documents=["Updated: ML lets computers learn from data automatically."],
            metadatas=[{"topic": "ml", "difficulty": "beginner", "year": 2024}],
        )
        result = collection.get(ids=["doc_001"])
        print(f"    UPDATE doc_001: {result['documents'][0][:50]}...")

        # Delete
        collection.delete(ids=["doc_015"])
        print(f"    DELETE doc_015. Count: {collection.count()}")

        # Upsert (insert or update)
        collection.upsert(
            ids=["doc_016"],
            documents=["GANs generate realistic synthetic data by training two competing networks."],
            metadatas=[{"topic": "dl", "difficulty": "advanced", "year": 2024}],
            embeddings=get_embeddings(
                ["GANs generate realistic synthetic data by training two competing networks."]
            ).tolist(),
        )
        print(f"    UPSERT doc_016. Count: {collection.count()}")

        print(f"\n  ChromaDB advantages over FAISS:")
        print(f"    + Native metadata filtering (pre-filter)")
        print(f"    + Efficient CRUD (no re-index needed)")
        print(f"    + Simple Python API")
        print(f"    + Optional persistence to disk")
        print(f"    + Document storage alongside vectors")

        return collection

    except ImportError:
        print("\n  ChromaDB not installed. Install: pip install chromadb")
        print("\n  ChromaDB features (vs FAISS):")
        print("    + Simple Python API: collection.add(), query(), update(), delete()")
        print("    + Built-in metadata filtering with operators ($gt, $in, $and, $or)")
        print("    + Automatic persistence (optional)")
        print("    + Document storage alongside embeddings")
        print("    + No manual re-indexing on update/delete")
        return None


# ============================================================================
# Part 3: Hybrid Search (Vector + Keyword)
# ============================================================================

def keyword_search(query: str, documents: List[Dict], top_k: int = 10) -> List[Tuple[str, float]]:
    """Simple BM25-like keyword search."""
    query_words = set(query.lower().split())
    scores = []

    for doc in documents:
        doc_words = doc["text"].lower().split()
        doc_word_set = set(doc_words)

        # Simple TF-IDF-like scoring
        tf = sum(doc_words.count(w) for w in query_words) / max(len(doc_words), 1)
        match_ratio = len(query_words & doc_word_set) / max(len(query_words), 1)
        score = tf * 0.5 + match_ratio * 0.5

        scores.append((doc["id"], score))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


def reciprocal_rank_fusion(ranked_lists: List[List[Tuple[str, float]]],
                           k: int = 60) -> List[Tuple[str, float]]:
    """
    Reciprocal Rank Fusion (RRF) to merge multiple ranked lists.

    RRF_score(doc) = sum( 1 / (k + rank_i(doc)) for each list i )

    k=60 is the standard constant from the original RRF paper.
    """
    scores = {}

    for ranked_list in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked_list, 1):
            if doc_id not in scores:
                scores[doc_id] = 0.0
            scores[doc_id] += 1.0 / (k + rank)

    result = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return result


def demo_hybrid_search():
    """Demonstrate hybrid vector + keyword search."""
    print("\n" + "=" * 70)
    print("PART 3: HYBRID SEARCH (Vector + Keyword)")
    print("=" * 70)

    engine = FAISSSearchEngine()
    engine.add_documents(DOCUMENTS)

    queries = [
        "transformer attention mechanism",
        "how to prevent overfitting",
        "BERT masked language model",
    ]

    for query in queries:
        print(f"\n  Query: '{query}'")

        # Vector search
        vector_results = engine.search(query, top_k=5)
        vector_ranked = [(r["id"], r["score"]) for r in vector_results]

        # Keyword search
        keyword_ranked = keyword_search(query, DOCUMENTS, top_k=5)

        # Hybrid (RRF)
        hybrid_ranked = reciprocal_rank_fusion([vector_ranked, keyword_ranked])

        # Display comparison
        print(f"\n    {'Rank':<6} {'Vector Search':<30} {'Keyword Search':<30} {'Hybrid (RRF)':<30}")
        print(f"    {'-'*96}")

        for rank in range(5):
            v_id = vector_ranked[rank][0] if rank < len(vector_ranked) else "-"
            k_id = keyword_ranked[rank][0] if rank < len(keyword_ranked) else "-"
            h_id = hybrid_ranked[rank][0] if rank < len(hybrid_ranked) else "-"

            v_score = f"({vector_ranked[rank][1]:.3f})" if rank < len(vector_ranked) else ""
            k_score = f"({keyword_ranked[rank][1]:.3f})" if rank < len(keyword_ranked) else ""
            h_score = f"({hybrid_ranked[rank][1]:.4f})" if rank < len(hybrid_ranked) else ""

            print(f"    {rank+1:<6} {v_id + ' ' + v_score:<30} {k_id + ' ' + k_score:<30} {h_id + ' ' + h_score:<30}")

    print(f"\n  Hybrid search combines semantic understanding (vector)")
    print(f"  with exact keyword matching for better overall results.")


# ============================================================================
# Part 4: API Comparison
# ============================================================================

def demo_api_comparison():
    """Show side-by-side API comparison."""
    print("\n" + "=" * 70)
    print("PART 4: API COMPARISON")
    print("=" * 70)

    print("""
  Operation      | FAISS                          | ChromaDB
  ---------------+--------------------------------+----------------------------------
  Create index   | index = faiss.IndexFlatIP(dim) | collection = client.create_collection("name")
  Add vectors    | index.add(vectors)             | collection.add(ids=ids, embeddings=embs)
  Search         | D, I = index.search(q, k)      | results = collection.query(query_embeddings=q, n=k)
  Get by ID      | (manual dict lookup)           | collection.get(ids=["id"])
  Update         | (re-index all vectors)         | collection.update(ids=["id"], documents=["new"])
  Delete         | (re-index without deleted)     | collection.delete(ids=["id"])
  Filter         | (post-filter manually)         | collection.query(where={"key": "val"})
  Save/Load      | faiss.write_index(idx, path)   | client = chromadb.PersistentClient(path)
  Count          | index.ntotal                   | collection.count()

  When to use each:

  FAISS:
    + Maximum search speed and flexibility
    + Research and experimentation
    + Batch processing (embed once, search many)
    + Custom index configurations (IVF, HNSW, PQ)
    - Manual metadata management
    - Update/delete requires rebuild

  ChromaDB:
    + Simple API for rapid prototyping
    + Built-in CRUD and metadata filtering
    + Optional auto-embedding
    + Easy persistence
    - Less control over index parameters
    - Slower than raw FAISS for pure search

  Production databases (Qdrant, Pinecone, Weaviate):
    + Replication and sharding
    + Access control and multi-tenancy
    + Monitoring and metrics
    + REST/gRPC APIs for any language
    - More operational complexity
    - Managed services have ongoing costs
""")


# ============================================================================
# Part 5: Performance Comparison
# ============================================================================

def demo_performance():
    """Compare performance of FAISS vs ChromaDB."""
    print("\n" + "=" * 70)
    print("PART 5: PERFORMANCE COMPARISON")
    print("=" * 70)

    dim = 384
    n_docs = 5000
    n_queries = 50

    print(f"\n  Generating {n_docs} random documents ({dim}D)...")
    np.random.seed(42)

    # Generate random documents with metadata
    texts = [f"Document {i} about topic {i % 5}" for i in range(n_docs)]
    embeddings = np.random.randn(n_docs, dim).astype(np.float32)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    queries_emb = np.random.randn(n_queries, dim).astype(np.float32)
    queries_emb = queries_emb / np.linalg.norm(queries_emb, axis=1, keepdims=True)

    # FAISS benchmark
    print(f"\n  --- FAISS ---")
    try:
        import faiss

        start = time.time()
        index = faiss.IndexFlatIP(dim)
        emb_copy = embeddings.copy()
        faiss.normalize_L2(emb_copy)
        index.add(emb_copy)
        faiss_build = time.time() - start
        print(f"  Build time: {faiss_build*1000:.1f} ms")

        start = time.time()
        for q in queries_emb:
            q_copy = q.reshape(1, -1).copy()
            faiss.normalize_L2(q_copy)
            index.search(q_copy, 10)
        faiss_search = (time.time() - start) / n_queries * 1000
        print(f"  Search time: {faiss_search:.3f} ms/query")

    except ImportError:
        print("  FAISS not installed")
        faiss_build = None
        faiss_search = None

    # ChromaDB benchmark
    print(f"\n  --- ChromaDB ---")
    try:
        import chromadb

        start = time.time()
        client = chromadb.Client()
        collection = client.create_collection("bench", metadata={"hnsw:space": "cosine"})
        collection.add(
            ids=[f"doc_{i}" for i in range(n_docs)],
            embeddings=embeddings.tolist(),
            metadatas=[{"topic": f"topic_{i % 5}"} for i in range(n_docs)],
        )
        chroma_build = time.time() - start
        print(f"  Build time: {chroma_build*1000:.1f} ms")

        start = time.time()
        for q in queries_emb:
            collection.query(query_embeddings=[q.tolist()], n_results=10)
        chroma_search = (time.time() - start) / n_queries * 1000
        print(f"  Search time: {chroma_search:.3f} ms/query")

        # With filter
        start = time.time()
        for q in queries_emb:
            collection.query(
                query_embeddings=[q.tolist()],
                n_results=10,
                where={"topic": "topic_0"},
            )
        chroma_filter = (time.time() - start) / n_queries * 1000
        print(f"  Search + filter time: {chroma_filter:.3f} ms/query")

    except ImportError:
        print("  ChromaDB not installed")
        chroma_build = None
        chroma_search = None

    # Summary
    print(f"\n  --- Summary ({n_docs} docs, {dim}D) ---")
    print(f"  {'Backend':<15} {'Build (ms)':<15} {'Search (ms/q)':<15}")
    print(f"  {'-'*45}")
    if faiss_build is not None:
        print(f"  {'FAISS':<15} {faiss_build*1000:<15.1f} {faiss_search:<15.3f}")
    if chroma_build is not None:
        print(f"  {'ChromaDB':<15} {chroma_build*1000:<15.1f} {chroma_search:<15.3f}")


# ============================================================================
# Part 6: Persistence Demo
# ============================================================================

def demo_persistence():
    """Show how to persist and reload vector stores."""
    print("\n" + "=" * 70)
    print("PART 6: PERSISTENCE")
    print("=" * 70)

    # FAISS persistence
    print(f"\n  --- FAISS Persistence ---")
    try:
        import faiss
        import tempfile
        import os

        dim = 384
        data = np.random.randn(100, dim).astype(np.float32)
        faiss.normalize_L2(data)

        index = faiss.IndexFlatIP(dim)
        index.add(data)

        # Save
        path = os.path.join(tempfile.gettempdir(), "faiss_demo.index")
        faiss.write_index(index, path)
        size = os.path.getsize(path)
        print(f"  Saved {index.ntotal} vectors to {path}")
        print(f"  File size: {size:,} bytes ({size/1024:.1f} KB)")

        # Load
        loaded = faiss.read_index(path)
        print(f"  Loaded {loaded.ntotal} vectors from disk")

        # Verify
        q = data[:1].copy()
        D1, I1 = index.search(q, 5)
        D2, I2 = loaded.search(q, 5)
        print(f"  Results match: {np.array_equal(I1, I2)}")

        os.remove(path)

    except ImportError:
        print("  FAISS: faiss.write_index(index, 'path.bin')")
        print("         faiss.read_index('path.bin')")

    # ChromaDB persistence
    print(f"\n  --- ChromaDB Persistence ---")
    try:
        import chromadb
        import tempfile

        path = os.path.join(tempfile.gettempdir(), "chroma_demo")

        # Create persistent client
        client = chromadb.PersistentClient(path=path)
        collection = client.create_collection("persist_demo")
        collection.add(
            ids=["doc_1", "doc_2"],
            documents=["Hello world", "Machine learning"],
            embeddings=[[0.1] * 128, [0.2] * 128],
        )
        print(f"  Saved {collection.count()} documents to {path}")

        # Simulate reload
        client2 = chromadb.PersistentClient(path=path)
        collection2 = client2.get_collection("persist_demo")
        print(f"  Reloaded {collection2.count()} documents")

        result = collection2.get(ids=["doc_1"])
        print(f"  doc_1: {result['documents'][0]}")

        # Cleanup
        import shutil
        shutil.rmtree(path, ignore_errors=True)

    except ImportError:
        print("  ChromaDB: client = chromadb.PersistentClient(path='./chroma_data')")
        print("            collection = client.get_or_create_collection('name')")

    # Numpy persistence (simplest)
    print(f"\n  --- NumPy Persistence (simplest) ---")
    import tempfile
    import os

    data = np.random.randn(100, 384).astype(np.float32)
    path = os.path.join(tempfile.gettempdir(), "embeddings.npy")
    np.save(path, data)
    loaded = np.load(path)
    print(f"  Saved/loaded {loaded.shape} embeddings via np.save/load")
    print(f"  File size: {os.path.getsize(path):,} bytes")
    os.remove(path)


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("VECTOR DATABASE COMPARISON")
    print("=" * 70)
    print("FAISS vs ChromaDB: CRUD, filtering, hybrid search.\n")

    demo_faiss_backend()
    demo_chromadb_backend()
    demo_hybrid_search()
    demo_api_comparison()
    demo_performance()
    demo_persistence()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. FAISS: fastest search, but manual metadata and CRUD management.
2. ChromaDB: simple API with built-in CRUD and metadata filtering.
3. Hybrid search (RRF) combines vector and keyword search for better results.
4. Metadata filtering enables scoped search (by topic, date, source).
5. Persistence: FAISS saves binary index files; ChromaDB uses SQLite.
6. For prototyping: ChromaDB. For production: Qdrant, Pinecone, or Milvus.
7. Always start simple and upgrade when you outgrow your current solution.
""")
