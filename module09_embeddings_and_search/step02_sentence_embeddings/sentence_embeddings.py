"""
Sentence Embeddings
====================
Load sentence-transformers, embed sentences, compute similarities,
demonstrate semantic search, compare different embedding models.
"""

import numpy as np
import time
from typing import List, Tuple, Dict

# ============================================================================
# Part 1: Bag-of-Words Baseline (Why We Need Better)
# ============================================================================

def simple_bow_embedding(text: str, vocab: Dict[str, int], dim: int = 100) -> np.ndarray:
    """
    Bag-of-words pseudo-embedding.
    Maps each word to a fixed random vector, averages them.
    Loses word order entirely.
    """
    embedding = np.zeros(dim, dtype=np.float32)
    words = text.lower().split()
    for word in words:
        # Deterministic "embedding" based on hash
        idx = hash(word) % dim
        embedding[idx] += 1.0

    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding


def demo_bow_limitations():
    """Show why bag-of-words embeddings fail for semantics."""
    print("=" * 70)
    print("PART 1: BAG-OF-WORDS BASELINE (Why We Need Better)")
    print("=" * 70)

    # These pairs test different aspects of semantic understanding
    test_pairs = [
        # Semantically similar but different words
        ("The cat sat on the mat", "A feline rested on the rug"),
        # Same words, different meaning (word order matters!)
        ("The dog bit the man", "The man bit the dog"),
        # Paraphrases
        ("How old is the president?", "What is the president's age?"),
        # Related but different
        ("Machine learning uses neural networks", "Deep learning requires GPUs"),
        # Unrelated
        ("Python is a programming language", "The weather is sunny today"),
    ]

    vocab = {}
    dim = 100

    print("\n  Bag-of-words cosine similarities:")
    print(f"  {'Sentence A':<40} {'Sentence B':<40} {'Sim':>6}")
    print(f"  {'-'*86}")

    for s1, s2 in test_pairs:
        emb1 = simple_bow_embedding(s1, vocab, dim)
        emb2 = simple_bow_embedding(s2, vocab, dim)
        sim = np.dot(emb1, emb2)
        print(f"  {s1[:38]:<40} {s2[:38]:<40} {sim:>6.3f}")

    print("\n  Problems with bag-of-words:")
    print("  1. 'dog bit man' vs 'man bit dog' -> same vector (no word order)")
    print("  2. 'cat/mat' vs 'feline/rug' -> low similarity (different words)")
    print("  3. Cannot capture paraphrases or semantic meaning")


# ============================================================================
# Part 2: Sentence-Transformer Embeddings
# ============================================================================

DOCUMENTS = [
    "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
    "Deep learning uses neural networks with many layers to model complex patterns.",
    "Natural language processing helps computers understand and generate human language.",
    "Computer vision enables machines to interpret visual information from images and videos.",
    "Reinforcement learning teaches agents to make decisions through trial and error.",
    "Transfer learning reuses models trained on one task for different but related tasks.",
    "The transformer architecture revolutionized NLP with self-attention mechanisms.",
    "Convolutional neural networks are the foundation of modern computer vision.",
    "Random forests combine multiple decision trees for robust predictions.",
    "Gradient descent optimizes model parameters by following the loss gradient.",
    "Python is the most popular programming language for data science and ML.",
    "GPU acceleration makes training large neural networks feasible.",
    "The French Revolution in 1789 transformed European politics and society.",
    "Photosynthesis converts sunlight into chemical energy in plants.",
    "The Pacific Ocean is the largest body of water on Earth.",
]

QUERIES = [
    "How do neural networks learn?",
    "What is NLP?",
    "How do plants make food?",
    "Best language for machine learning?",
    "How does image recognition work?",
]


def load_embedding_model(model_name="all-MiniLM-L6-v2"):
    """Try to load a sentence-transformer model."""
    try:
        from sentence_transformers import SentenceTransformer
        print(f"  Loading model: {model_name}...")
        model = SentenceTransformer(model_name)
        print(f"  Loaded. Embedding dimension: {model.get_sentence_embedding_dimension()}")
        return model
    except ImportError:
        print("  sentence-transformers not installed.")
        print("  Install: pip install sentence-transformers")
        return None


def fallback_embeddings(texts: List[str], dim: int = 384) -> np.ndarray:
    """Hash-based pseudo-embeddings as fallback."""
    embeddings = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in text.lower().split():
            idx = hash(word) % dim
            embeddings[i, idx] += 1.0
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return embeddings / norms


def embed_texts(texts: List[str], model=None) -> np.ndarray:
    """Embed texts with model or fallback."""
    if model is not None:
        return model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return fallback_embeddings(texts)


def demo_sentence_embeddings():
    """Demonstrate sentence-transformer embeddings."""
    print("\n" + "=" * 70)
    print("PART 2: SENTENCE-TRANSFORMER EMBEDDINGS")
    print("=" * 70)

    model = load_embedding_model()
    using_real = model is not None

    if not using_real:
        print("\n  Using hash-based pseudo-embeddings for demonstration.")
        print("  Install sentence-transformers for real semantic results.\n")

    # Embed documents
    print(f"\n  Embedding {len(DOCUMENTS)} documents...")
    start = time.time()
    doc_embeddings = embed_texts(DOCUMENTS, model)
    embed_time = time.time() - start

    print(f"  Shape: {doc_embeddings.shape}")
    print(f"  Time: {embed_time:.3f}s ({embed_time/len(DOCUMENTS)*1000:.1f} ms/doc)")
    print(f"  Sample (first 5 dims of doc 0): {doc_embeddings[0][:5]}")

    # Embedding statistics
    norms = np.linalg.norm(doc_embeddings, axis=1)
    print(f"\n  Embedding statistics:")
    print(f"    Dimension: {doc_embeddings.shape[1]}")
    print(f"    Norm - mean: {norms.mean():.4f}, std: {norms.std():.4f}")
    print(f"    (Norms ~1.0 means embeddings are normalized)")

    return doc_embeddings, model


# ============================================================================
# Part 3: Semantic Similarity
# ============================================================================

def demo_semantic_similarity(model):
    """Show pairwise semantic similarity."""
    print("\n" + "=" * 70)
    print("PART 3: SEMANTIC SIMILARITY")
    print("=" * 70)

    pairs = [
        ("Machine learning uses data to make predictions",
         "ML algorithms learn patterns from datasets"),
        ("The cat sat on the mat",
         "A feline rested on the rug"),
        ("The dog bit the man",
         "The man bit the dog"),
        ("Python is great for data science",
         "Data analysis is easy with Python"),
        ("Machine learning is revolutionary",
         "The weather is nice today"),
        ("How do neural networks learn?",
         "What is the training process for deep learning?"),
    ]

    print(f"\n  Pairwise similarities:")
    print(f"  {'Sentence A':<45} {'Sentence B':<45} {'Sim':>6}")
    print(f"  {'-'*96}")

    for s1, s2 in pairs:
        emb1 = embed_texts([s1], model)[0]
        emb2 = embed_texts([s2], model)[0]
        sim = np.dot(emb1, emb2)
        marker = ""
        if sim > 0.7:
            marker = " <-- very similar"
        elif sim > 0.4:
            marker = " <-- somewhat similar"
        elif sim < 0.2:
            marker = " <-- different"
        print(f"  {s1[:43]:<45} {s2[:43]:<45} {sim:>6.3f}{marker}")


# ============================================================================
# Part 4: Semantic Search
# ============================================================================

def semantic_search(query: str, doc_embeddings: np.ndarray,
                    documents: List[str], model=None,
                    top_k: int = 5) -> List[Tuple[int, float, str]]:
    """Search documents by semantic similarity to query."""
    query_emb = embed_texts([query], model)[0]
    similarities = np.dot(doc_embeddings, query_emb)
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append((int(idx), float(similarities[idx]), documents[idx]))
    return results


def demo_semantic_search(doc_embeddings, model):
    """Demonstrate semantic search over document collection."""
    print("\n" + "=" * 70)
    print("PART 4: SEMANTIC SEARCH")
    print("=" * 70)

    for query in QUERIES:
        results = semantic_search(query, doc_embeddings, DOCUMENTS, model, top_k=3)

        print(f"\n  Query: '{query}'")
        for rank, (idx, score, doc) in enumerate(results, 1):
            print(f"    {rank}. (score: {score:.4f}) {doc[:70]}...")


# ============================================================================
# Part 5: Model Comparison
# ============================================================================

def demo_model_comparison():
    """Compare different embedding models."""
    print("\n" + "=" * 70)
    print("PART 5: EMBEDDING MODEL COMPARISON")
    print("=" * 70)

    try:
        from sentence_transformers import SentenceTransformer

        models_to_compare = [
            ("all-MiniLM-L6-v2", 384),       # Fast, good quality
            ("all-mpnet-base-v2", 768),       # Higher quality
        ]

        test_query = "How do computers understand images?"
        target_doc = "Computer vision enables machines to interpret visual information from images and videos."

        print(f"\n  Query: '{test_query}'")
        print(f"  Target: '{target_doc[:60]}...'\n")

        results = []
        for model_name, expected_dim in models_to_compare:
            try:
                print(f"  Loading {model_name}...")
                m = SentenceTransformer(model_name)

                # Embed
                start = time.time()
                doc_embs = m.encode(DOCUMENTS, show_progress_bar=False, normalize_embeddings=True)
                query_emb = m.encode([test_query], show_progress_bar=False, normalize_embeddings=True)
                elapsed = time.time() - start

                # Find target rank
                sims = np.dot(doc_embs, query_emb.T).squeeze()
                ranked = np.argsort(sims)[::-1]
                target_idx = DOCUMENTS.index(target_doc)
                target_rank = np.where(ranked == target_idx)[0][0] + 1
                top_score = sims[ranked[0]]

                print(f"    Dimension: {doc_embs.shape[1]}")
                print(f"    Embed time: {elapsed:.3f}s")
                print(f"    Target rank: {target_rank}")
                print(f"    Top score: {top_score:.4f}")
                print(f"    Top result: '{DOCUMENTS[ranked[0]][:60]}...'")
                print()

                results.append({
                    "model": model_name,
                    "dim": doc_embs.shape[1],
                    "time": elapsed,
                    "target_rank": target_rank,
                    "top_score": top_score,
                })

            except Exception as e:
                print(f"    Could not load {model_name}: {e}\n")

        if results:
            print(f"  {'Model':<25} {'Dims':<8} {'Time (s)':<10} {'Target Rank':<13} {'Top Score'}")
            print(f"  {'-'*65}")
            for r in results:
                print(f"  {r['model']:<25} {r['dim']:<8} {r['time']:<10.3f} {r['target_rank']:<13} {r['top_score']:.4f}")

    except ImportError:
        print("\n  sentence-transformers not installed. Showing reference comparison:\n")
        print(f"  {'Model':<30} {'Dims':<8} {'MTEB Avg':<10} {'Speed':<10} {'Notes'}")
        print(f"  {'-'*75}")
        print(f"  {'all-MiniLM-L6-v2':<30} {'384':<8} {'56.3':<10} {'Fast':<10} {'Best for prototyping'}")
        print(f"  {'all-mpnet-base-v2':<30} {'768':<8} {'57.8':<10} {'Medium':<10} {'Good balance'}")
        print(f"  {'e5-large-v2':<30} {'1024':<8} {'62.2':<10} {'Slow':<10} {'Instruction-tuned'}")
        print(f"  {'bge-large-en-v1.5':<30} {'1024':<8} {'63.5':<10} {'Slow':<10} {'Strong retrieval'}")
        print(f"  {'nomic-embed-text-v1.5':<30} {'768':<8} {'62.4':<10} {'Medium':<10} {'Matryoshka dims'}")
        print(f"  {'text-embedding-3-large':<30} {'3072':<8} {'64.6':<10} {'API':<10} {'OpenAI, Matryoshka'}")


# ============================================================================
# Part 6: Embedding Analysis
# ============================================================================

def demo_embedding_analysis(doc_embeddings, model):
    """Analyze embedding properties."""
    print("\n" + "=" * 70)
    print("PART 6: EMBEDDING ANALYSIS")
    print("=" * 70)

    # Pairwise similarity matrix
    print("\n  Pairwise similarity matrix (first 8 documents):")
    n_show = min(8, len(DOCUMENTS))
    sim_matrix = np.dot(doc_embeddings[:n_show], doc_embeddings[:n_show].T)

    # Header
    print(f"  {'':>5}", end="")
    for i in range(n_show):
        print(f"  D{i:>2}", end="")
    print()

    for i in range(n_show):
        print(f"  D{i:>2}:", end="")
        for j in range(n_show):
            sim = sim_matrix[i][j]
            if i == j:
                print(f"  1.0", end="")
            else:
                print(f"  {sim:.2f}"[:5], end="")
        topic = DOCUMENTS[i].split()[0:3]
        print(f"  ({' '.join(topic)}...)")

    # Cluster detection
    print(f"\n  Semantic clusters (similarity > 0.5):")
    clusters = []
    visited = set()

    for i in range(len(DOCUMENTS)):
        if i in visited:
            continue
        cluster = [i]
        visited.add(i)
        for j in range(i + 1, len(DOCUMENTS)):
            if j not in visited:
                sim = np.dot(doc_embeddings[i], doc_embeddings[j])
                if sim > 0.5:
                    cluster.append(j)
                    visited.add(j)
        if len(cluster) > 1:
            clusters.append(cluster)

    for ci, cluster in enumerate(clusters):
        print(f"\n    Cluster {ci + 1}:")
        for idx in cluster:
            print(f"      D{idx}: {DOCUMENTS[idx][:65]}...")

    if not clusters:
        print("    (No strong clusters found -- try with real embeddings)")

    # Dimensionality analysis
    print(f"\n  Dimensionality analysis:")
    print(f"    Embedding dimension: {doc_embeddings.shape[1]}")
    print(f"    Number of documents: {doc_embeddings.shape[0]}")

    # Effective dimensionality via explained variance
    try:
        from numpy.linalg import svd
        U, S, Vt = svd(doc_embeddings, full_matrices=False)
        cumvar = np.cumsum(S ** 2) / np.sum(S ** 2)
        dims_90 = np.searchsorted(cumvar, 0.90) + 1
        dims_95 = np.searchsorted(cumvar, 0.95) + 1
        dims_99 = np.searchsorted(cumvar, 0.99) + 1
        print(f"    Variance explained by first N dims:")
        print(f"      90%: {dims_90} dims")
        print(f"      95%: {dims_95} dims")
        print(f"      99%: {dims_99} dims")
        print(f"    ({doc_embeddings.shape[1]} dims total, but most variance in ~{dims_95} dims)")
    except Exception:
        pass


# ============================================================================
# Part 7: Practical Tips
# ============================================================================

def show_practical_tips():
    """Show practical tips for using sentence embeddings."""
    print("\n" + "=" * 70)
    print("PART 7: PRACTICAL TIPS")
    print("=" * 70)

    print("""
  1. BATCH EMBEDDING (Critical for speed)
     embeddings = model.encode(documents, batch_size=64)
     # 10-50x faster than one-at-a-time

  2. NORMALIZE EMBEDDINGS
     embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
     # Now dot product = cosine similarity (no division needed at query time)

  3. CACHE EMBEDDINGS
     np.save("doc_embeddings.npy", embeddings)
     embeddings = np.load("doc_embeddings.npy")
     # Embed once, reuse forever (until documents change)

  4. USE GPU
     model = SentenceTransformer("model-name", device="cuda")
     # 5-10x faster for large batches

  5. QUERY vs DOCUMENT PREFIX (for asymmetric models)
     query_emb = model.encode("query: What is ML?")
     doc_emb = model.encode("passage: Machine learning is...")
     # E5, BGE models need these prefixes for best results

  6. MATRYOSHKA EMBEDDINGS
     # Some models allow dimension truncation with minimal quality loss
     embeddings_256 = embeddings[:, :256]  # Truncate from 768 to 256
     # Saves 66% storage with small quality drop

  7. CHOOSING A MODEL
     Prototype:    all-MiniLM-L6-v2     (fast, 384D)
     Production:   bge-large-en-v1.5    (better quality, 1024D)
     Multilingual: paraphrase-multilingual-MiniLM-L12-v2
     Always check: https://huggingface.co/spaces/mteb/leaderboard
""")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("SENTENCE EMBEDDINGS")
    print("=" * 70)
    print("From word vectors to sentence-level semantic representations.\n")

    # Part 1: Show BOW limitations
    demo_bow_limitations()

    # Part 2: Sentence-transformer embeddings
    doc_embeddings, model = demo_sentence_embeddings()

    # Part 3: Semantic similarity
    demo_semantic_similarity(model)

    # Part 4: Semantic search
    demo_semantic_search(doc_embeddings, model)

    # Part 5: Model comparison
    demo_model_comparison()

    # Part 6: Embedding analysis
    demo_embedding_analysis(doc_embeddings, model)

    # Part 7: Tips
    show_practical_tips()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. Sentence embeddings map variable-length text to fixed-size vectors.
2. SBERT uses contrastive learning on Siamese transformers.
3. Mean pooling over transformer outputs is the standard approach.
4. Multiple Negatives Ranking loss is the most efficient training objective.
5. Normalize embeddings so dot product = cosine similarity.
6. Start with all-MiniLM-L6-v2, upgrade to larger models if needed.
7. Always batch-embed and cache for production systems.
""")
