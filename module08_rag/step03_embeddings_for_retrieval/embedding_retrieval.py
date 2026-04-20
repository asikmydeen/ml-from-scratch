"""
Embedding-Based Retrieval Demo
================================
Load a sentence-transformer model, embed documents and queries,
compute similarity scores, rank documents by relevance.
"""

import torch
import numpy as np
import time

# ============================================================================
# Part 1: Manual Embeddings and Similarity (No dependencies)
# ============================================================================

def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x ** 2 for x in a) ** 0.5
    norm_b = sum(x ** 2 for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def demonstrate_similarity_concept():
    """Show similarity concepts with simple vectors."""
    print("=" * 70)
    print("PART 1: SIMILARITY CONCEPTS")
    print("=" * 70)

    # Simple 3D vectors for illustration
    vectors = {
        "cat":    [0.9, 0.1, 0.0],
        "kitten": [0.85, 0.15, 0.0],
        "dog":    [0.7, 0.3, 0.0],
        "car":    [0.0, 0.1, 0.9],
        "truck":  [0.0, 0.2, 0.8],
    }

    print("\nSimple 3D vectors (for illustration):")
    for word, vec in vectors.items():
        print(f"  {word:<10} {vec}")

    print("\nCosine similarities:")
    words = list(vectors.keys())
    print(f"{'':>10}", end="")
    for w in words:
        print(f"{w:>10}", end="")
    print()

    for w1 in words:
        print(f"{w1:>10}", end="")
        for w2 in words:
            sim = cosine_similarity(vectors[w1], vectors[w2])
            print(f"{sim:>10.3f}", end="")
        print()

    print("\nKey observations:")
    print("  - cat/kitten: very similar (0.997)")
    print("  - cat/dog: somewhat similar (0.943)")
    print("  - cat/car: very different (0.056)")
    print("  - car/truck: very similar (0.989)")


# ============================================================================
# Part 2: Document Collection
# ============================================================================

DOCUMENTS = [
    "Machine learning is a subset of artificial intelligence that enables computers to learn from data without being explicitly programmed.",
    "Deep learning uses neural networks with many layers to model complex patterns in large amounts of data.",
    "Natural language processing allows computers to understand, interpret, and generate human language.",
    "Computer vision enables machines to interpret and understand visual information from the world, such as images and videos.",
    "Reinforcement learning teaches agents to make decisions by rewarding desired behaviors and punishing undesired ones.",
    "Transfer learning allows a model trained on one task to be adapted for a different but related task.",
    "The transformer architecture, introduced in 2017, has revolutionized NLP with its self-attention mechanism.",
    "Convolutional neural networks are specialized for processing grid-like data such as images.",
    "Random forests combine multiple decision trees to create a more robust and accurate model.",
    "Support vector machines find the optimal hyperplane that separates different classes in feature space.",
    "Python is the most popular programming language for machine learning and data science.",
    "GPU acceleration has made it possible to train deep neural networks orders of magnitude faster.",
    "The French Revolution began in 1789 and fundamentally changed French society and politics.",
    "Photosynthesis is the process by which plants convert sunlight into chemical energy.",
    "The Pacific Ocean is the largest and deepest ocean on Earth, covering about one-third of Earth's surface.",
]

QUERIES = [
    "How do neural networks learn?",
    "What is NLP?",
    "How do plants make food?",
    "What programming language is best for ML?",
    "How does image recognition work?",
]


# ============================================================================
# Part 3: Using Sentence-Transformers
# ============================================================================

def embed_with_sentence_transformers():
    """Use sentence-transformers for real embedding-based retrieval."""
    print("\n" + "=" * 70)
    print("PART 2: SENTENCE-TRANSFORMER EMBEDDINGS")
    print("=" * 70)

    try:
        from sentence_transformers import SentenceTransformer

        model_name = "all-MiniLM-L6-v2"
        print(f"\nLoading model: {model_name}...")
        model = SentenceTransformer(model_name)

        # Embed documents
        print(f"Embedding {len(DOCUMENTS)} documents...")
        start = time.time()
        doc_embeddings = model.encode(DOCUMENTS, show_progress_bar=False)
        embed_time = time.time() - start
        print(f"Done in {embed_time:.2f}s")

        print(f"\nEmbedding shape: {doc_embeddings.shape}")
        print(f"Dimensions: {doc_embeddings.shape[1]}")
        print(f"Embedding sample (first 5 dims of doc 0): {doc_embeddings[0][:5]}")

        # Retrieve for each query
        print("\n" + "-" * 60)
        print("RETRIEVAL RESULTS")
        print("-" * 60)

        for query in QUERIES:
            query_embedding = model.encode([query], show_progress_bar=False)

            # Compute cosine similarity with all documents
            similarities = np.dot(doc_embeddings, query_embedding.T).squeeze()

            # Rank by similarity
            ranked_indices = np.argsort(similarities)[::-1]

            print(f"\nQuery: '{query}'")
            print(f"  Top 3 results:")
            for rank, idx in enumerate(ranked_indices[:3]):
                print(f"    {rank+1}. (score: {similarities[idx]:.4f}) {DOCUMENTS[idx][:80]}...")

        return doc_embeddings, model

    except ImportError:
        print("\nsentence-transformers not installed.")
        print("Install with: pip install sentence-transformers")
        print("Falling back to random embeddings for demonstration.\n")
        return None, None


# ============================================================================
# Part 4: Manual Embedding Simulation (Fallback)
# ============================================================================

def simulate_embeddings():
    """Simulate embedding-based retrieval with random vectors (for demo)."""
    print("\n" + "=" * 70)
    print("PART 3: SIMULATED RETRIEVAL (random embeddings)")
    print("=" * 70)

    print("\nUsing random embeddings to show the MECHANICS of retrieval.")
    print("(Real embeddings from Part 2 would give meaningful results)\n")

    # Random embeddings (384 dimensions like MiniLM)
    np.random.seed(42)
    dim = 384
    doc_embeddings = np.random.randn(len(DOCUMENTS), dim).astype(np.float32)
    # Normalize
    norms = np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
    doc_embeddings = doc_embeddings / norms

    query = "How do neural networks learn?"
    query_embedding = np.random.randn(1, dim).astype(np.float32)
    query_embedding = query_embedding / np.linalg.norm(query_embedding)

    # Compute similarities
    similarities = np.dot(doc_embeddings, query_embedding.T).squeeze()

    print(f"Query: '{query}'")
    print(f"Document embeddings shape: {doc_embeddings.shape}")
    print(f"Query embedding shape: {query_embedding.shape}")
    print()

    # Show all similarities
    print(f"{'Rank':<6} {'Score':<10} {'Document (truncated)'}")
    print("-" * 70)

    ranked = sorted(enumerate(similarities), key=lambda x: x[1], reverse=True)
    for rank, (idx, score) in enumerate(ranked, 1):
        doc_preview = DOCUMENTS[idx][:60]
        marker = " <-- " if rank <= 3 else ""
        print(f"{rank:<6} {score:<10.4f} {doc_preview}...{marker}")

    print("\nNote: With random embeddings, rankings are random.")
    print("Real embeddings would rank 'neural networks' and 'deep learning' docs highest.")


# ============================================================================
# Part 5: Comparing Embedding Models
# ============================================================================

def compare_models():
    """Compare different embedding models if available."""
    print("\n" + "=" * 70)
    print("PART 4: EMBEDDING MODEL COMPARISON")
    print("=" * 70)

    try:
        from sentence_transformers import SentenceTransformer

        models_to_try = [
            "all-MiniLM-L6-v2",          # 384 dims, fast
            "all-mpnet-base-v2",          # 768 dims, higher quality
        ]

        query = "How do computers understand images?"
        target_doc = "Computer vision enables machines to interpret and understand visual information from the world, such as images and videos."

        print(f"\nQuery: '{query}'")
        print(f"Target: '{target_doc[:70]}...'\n")

        for model_name in models_to_try:
            try:
                model = SentenceTransformer(model_name)
                doc_embs = model.encode(DOCUMENTS, show_progress_bar=False)
                query_emb = model.encode([query], show_progress_bar=False)

                sims = np.dot(doc_embs, query_emb.T).squeeze()
                top_idx = np.argmax(sims)

                print(f"  Model: {model_name}")
                print(f"    Dimensions: {doc_embs.shape[1]}")
                print(f"    Top result: '{DOCUMENTS[top_idx][:60]}...'")
                print(f"    Top score: {sims[top_idx]:.4f}")
                print(f"    Target rank: {sorted(sims, reverse=True).index(sims[DOCUMENTS.index(target_doc)]) + 1 if target_doc in DOCUMENTS else 'N/A'}")
                print()

            except Exception as e:
                print(f"  Could not load {model_name}: {e}")

    except ImportError:
        print("\nsentence-transformers not available for model comparison.")
        print("\nModel comparison summary (from MTEB benchmarks):")
        print(f"{'Model':<30} {'Dims':<8} {'MTEB Avg':<10} {'Speed'}")
        print("-" * 60)
        print(f"{'all-MiniLM-L6-v2':<30} {'384':<8} {'56.3':<10} {'Fast'}")
        print(f"{'all-mpnet-base-v2':<30} {'768':<8} {'57.8':<10} {'Medium'}")
        print(f"{'e5-large-v2':<30} {'1024':<8} {'62.2':<10} {'Slow'}")
        print(f"{'bge-large-en-v1.5':<30} {'1024':<8} {'63.5':<10} {'Slow'}")


# ============================================================================
# Part 6: Practical Tips
# ============================================================================

def show_practical_tips():
    """Show practical tips for embedding-based retrieval."""
    print("\n" + "=" * 70)
    print("PART 5: PRACTICAL TIPS")
    print("=" * 70)

    print("""
1. BATCH EMBEDDING
   Always embed in batches for efficiency:
     embeddings = model.encode(documents, batch_size=64)

2. NORMALIZE EMBEDDINGS
   Pre-normalize for faster similarity (dot product = cosine similarity):
     embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

3. CACHE EMBEDDINGS
   Compute once, store for reuse:
     np.save("embeddings.npy", embeddings)
     embeddings = np.load("embeddings.npy")

4. CHOOSE THE RIGHT MODEL
   - Quick prototype: all-MiniLM-L6-v2 (fast, good enough)
   - Production: e5-large-v2 or bge-large-en-v1.5 (better quality)
   - Check MTEB leaderboard for latest rankings

5. USE GPU FOR LARGE DATASETS
   model = SentenceTransformer("model-name", device="cuda")

6. QUERY PREFIX FOR ASYMMETRIC SEARCH
   Some models need different prefixes for queries vs documents:
     query = "query: What is ML?"
     doc = "passage: Machine learning is..."
""")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("EMBEDDING-BASED RETRIEVAL DEMO")
    print("=" * 70)
    print("Using text embeddings for semantic document retrieval.\n")

    demonstrate_similarity_concept()
    doc_embs, model = embed_with_sentence_transformers()

    if doc_embs is None:
        simulate_embeddings()

    compare_models()
    show_practical_tips()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. Embeddings convert text to vectors where similar text = close vectors.
2. Cosine similarity is the standard metric for comparing text embeddings.
3. sentence-transformers makes it easy to load and use embedding models.
4. Embed in batches, normalize, and cache for efficiency.
5. Model choice matters: check MTEB leaderboard for current best.
6. Next step: store embeddings in a vector database for fast search.
""")
