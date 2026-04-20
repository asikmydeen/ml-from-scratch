"""
Advanced RAG Techniques
========================
Implements query expansion, HyDE, and cross-encoder reranking.
Compares retrieval quality against naive RAG.
"""

import numpy as np
import time
from typing import List, Dict, Tuple

# ============================================================================
# Document Collection
# ============================================================================

DOCUMENTS = [
    "Python is a high-level programming language created by Guido van Rossum in 1991. It emphasizes code readability and supports multiple paradigms.",
    "Machine learning algorithms learn patterns from data. Common types include supervised learning, unsupervised learning, and reinforcement learning.",
    "Neural networks are computing systems inspired by biological neural networks. They consist of layers of interconnected nodes or neurons.",
    "The transformer architecture uses self-attention mechanisms to process sequences in parallel. It was introduced in the 2017 paper Attention Is All You Need.",
    "Transfer learning allows reusing a model trained on one task for a different but related task. This saves training time and requires less data.",
    "Natural language processing enables computers to understand and generate human language. Applications include translation, sentiment analysis, and chatbots.",
    "Convolutional neural networks use filters to detect patterns in images. They are the foundation of modern computer vision systems.",
    "Gradient descent is an optimization algorithm that iteratively adjusts parameters to minimize a loss function. Variants include SGD, Adam, and AdaGrad.",
    "Overfitting occurs when a model memorizes training data instead of learning general patterns. Regularization techniques like dropout help prevent it.",
    "BERT is a transformer-based model that learns bidirectional representations of text. It was pre-trained on masked language modeling and next sentence prediction.",
    "Random forests combine multiple decision trees to create robust predictions. Each tree is trained on a random subset of data and features.",
    "Reinforcement learning agents learn by interacting with an environment and receiving rewards or penalties for their actions.",
    "Data preprocessing includes cleaning, normalization, feature scaling, and handling missing values. Good preprocessing significantly improves model performance.",
    "Cross-validation splits data into multiple folds for training and testing. K-fold cross-validation trains K models, each using a different fold as the test set.",
    "GPT models are autoregressive transformers trained to predict the next token. They demonstrate strong few-shot learning capabilities.",
    "Support vector machines find the optimal hyperplane to separate classes in feature space. They work well with high-dimensional data.",
    "Batch normalization normalizes layer inputs during training, which stabilizes and accelerates the training process.",
    "Attention mechanisms allow models to focus on relevant parts of the input when producing output. Self-attention attends to different positions within the same sequence.",
    "Word embeddings like Word2Vec and GloVe represent words as dense vectors where similar words are close in vector space.",
    "The vanishing gradient problem occurs in deep networks when gradients become very small during backpropagation, slowing learning in early layers.",
]

# ============================================================================
# Embedding Utilities
# ============================================================================

def get_embeddings(texts: List[str], model=None) -> np.ndarray:
    """Embed texts using sentence-transformer or fallback."""
    if model is not None:
        return model.encode(texts, show_progress_bar=False).astype(np.float32)

    # Fallback: bag-of-words pseudo-embeddings
    dim = 384
    embeddings = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in text.lower().split():
            idx = hash(word) % dim
            embeddings[i, idx] += 1.0
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return embeddings / norms


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between query and documents."""
    return np.dot(b, a.T).squeeze()


def retrieve_naive(query: str, doc_embeddings: np.ndarray, model=None,
                   top_k: int = 5) -> List[Tuple[int, float]]:
    """Naive RAG: embed query, find nearest neighbors."""
    query_emb = get_embeddings([query], model)
    scores = cosine_similarity(query_emb, doc_embeddings)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(int(idx), float(scores[idx])) for idx in top_indices]


# ============================================================================
# Technique 1: Query Expansion
# ============================================================================

def expand_query(query: str) -> List[str]:
    """
    Expand a query into multiple variations.

    In production, you'd use an LLM to generate expansions.
    Here we use template-based expansion for demonstration.
    """
    expansions = [query]  # Always include original

    # Simple expansion strategies
    # Strategy 1: Add context words
    if "what is" in query.lower():
        topic = query.lower().replace("what is", "").replace("?", "").strip()
        expansions.append(f"definition of {topic}")
        expansions.append(f"{topic} explained simply")
        expansions.append(f"how does {topic} work")

    elif "how" in query.lower():
        expansions.append(query.replace("How", "What is the process for").rstrip("?"))
        expansions.append(query.replace("How", "Steps to").rstrip("?"))

    else:
        # Generic expansions
        expansions.append(f"{query} explanation")
        expansions.append(f"{query} overview")

    return expansions


def retrieve_with_expansion(query: str, doc_embeddings: np.ndarray,
                            model=None, top_k: int = 5) -> List[Tuple[int, float]]:
    """
    Query expansion: retrieve for multiple query variations, merge results.
    """
    expansions = expand_query(query)
    all_scores = np.zeros(doc_embeddings.shape[0])

    for expanded_query in expansions:
        query_emb = get_embeddings([expanded_query], model)
        scores = cosine_similarity(query_emb, doc_embeddings)
        all_scores = np.maximum(all_scores, scores)  # Take max score

    top_indices = np.argsort(all_scores)[::-1][:top_k]
    return [(int(idx), float(all_scores[idx])) for idx in top_indices]


def demo_query_expansion(doc_embeddings, model):
    """Demonstrate query expansion."""
    print("=" * 70)
    print("TECHNIQUE 1: QUERY EXPANSION")
    print("=" * 70)

    query = "What is attention in neural networks?"

    print(f"\nOriginal query: '{query}'")
    expansions = expand_query(query)
    print(f"Expanded to {len(expansions)} queries:")
    for i, exp in enumerate(expansions):
        print(f"  {i+1}. {exp}")

    # Compare results
    print("\n--- Naive retrieval ---")
    naive_results = retrieve_naive(query, doc_embeddings, model, top_k=3)
    for rank, (idx, score) in enumerate(naive_results, 1):
        print(f"  {rank}. (score: {score:.4f}) {DOCUMENTS[idx][:70]}...")

    print("\n--- With query expansion ---")
    expanded_results = retrieve_with_expansion(query, doc_embeddings, model, top_k=3)
    for rank, (idx, score) in enumerate(expanded_results, 1):
        print(f"  {rank}. (score: {score:.4f}) {DOCUMENTS[idx][:70]}...")

    print("\nQuery expansion increases coverage by searching for paraphrases.")


# ============================================================================
# Technique 2: HyDE (Hypothetical Document Embedding)
# ============================================================================

def generate_hypothetical_document(query: str) -> str:
    """
    Generate a hypothetical document that answers the query.

    In production, you'd use an LLM. Here we use templates.
    """
    hypothetical_answers = {
        "attention": (
            "Attention mechanisms in neural networks allow models to focus on "
            "the most relevant parts of the input when producing output. "
            "Self-attention computes relationships between all positions in a "
            "sequence. Multi-head attention runs multiple attention operations "
            "in parallel. The transformer architecture is built entirely on "
            "attention mechanisms."
        ),
        "overfit": (
            "Overfitting is a common problem in machine learning where the "
            "model learns the training data too well, including noise and "
            "outliers, rather than learning general patterns. This results "
            "in poor performance on new, unseen data. Techniques to prevent "
            "overfitting include regularization, dropout, early stopping, "
            "and cross-validation."
        ),
        "gradient": (
            "Gradient descent is the fundamental optimization algorithm used "
            "to train neural networks. It computes the gradient of the loss "
            "function with respect to model parameters and updates them in "
            "the direction that reduces loss. Variants like Adam and SGD "
            "with momentum improve convergence speed and stability."
        ),
    }

    # Match query to a template
    query_lower = query.lower()
    for key, answer in hypothetical_answers.items():
        if key in query_lower:
            return answer

    # Generic fallback
    return f"The answer to '{query}' involves key concepts in machine learning and artificial intelligence. It relates to how algorithms process and learn from data."


def retrieve_with_hyde(query: str, doc_embeddings: np.ndarray,
                       model=None, top_k: int = 5) -> List[Tuple[int, float]]:
    """
    HyDE: generate hypothetical answer, embed that for retrieval.
    """
    hypothetical = generate_hypothetical_document(query)
    hyde_emb = get_embeddings([hypothetical], model)
    scores = cosine_similarity(hyde_emb, doc_embeddings)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(int(idx), float(scores[idx])) for idx in top_indices]


def demo_hyde(doc_embeddings, model):
    """Demonstrate HyDE."""
    print("\n" + "=" * 70)
    print("TECHNIQUE 2: HyDE (Hypothetical Document Embedding)")
    print("=" * 70)

    query = "How do you prevent overfitting?"

    print(f"\nQuery: '{query}'")
    hypothetical = generate_hypothetical_document(query)
    print(f"\nHypothetical document:\n  {hypothetical[:150]}...")

    print("\n--- Naive retrieval ---")
    naive_results = retrieve_naive(query, doc_embeddings, model, top_k=3)
    for rank, (idx, score) in enumerate(naive_results, 1):
        print(f"  {rank}. (score: {score:.4f}) {DOCUMENTS[idx][:70]}...")

    print("\n--- With HyDE ---")
    hyde_results = retrieve_with_hyde(query, doc_embeddings, model, top_k=3)
    for rank, (idx, score) in enumerate(hyde_results, 1):
        print(f"  {rank}. (score: {score:.4f}) {DOCUMENTS[idx][:70]}...")

    print("\nHyDE works because the hypothetical answer is closer in embedding")
    print("space to the actual documents than the short question is.")


# ============================================================================
# Technique 3: Cross-Encoder Reranking
# ============================================================================

def simple_rerank(query: str, candidates: List[Tuple[int, float]],
                  documents: List[str]) -> List[Tuple[int, float]]:
    """
    Simple reranking based on keyword overlap (simulates cross-encoder).

    A real cross-encoder would jointly encode (query, document) pairs
    and produce a relevance score.
    """
    query_words = set(query.lower().split())
    reranked = []

    for idx, original_score in candidates:
        doc = documents[idx]
        doc_words = set(doc.lower().split())

        # Score: combination of original score and keyword overlap
        overlap = len(query_words & doc_words)
        rerank_score = 0.5 * original_score + 0.5 * (overlap / max(len(query_words), 1))
        reranked.append((idx, rerank_score))

    reranked.sort(key=lambda x: x[1], reverse=True)
    return reranked


def demo_reranking(doc_embeddings, model):
    """Demonstrate cross-encoder reranking."""
    print("\n" + "=" * 70)
    print("TECHNIQUE 3: CROSS-ENCODER RERANKING")
    print("=" * 70)

    query = "What optimization algorithms are used in deep learning?"

    print(f"\nQuery: '{query}'")

    # Step 1: Initial retrieval (top-10)
    print("\n--- Step 1: Initial retrieval (top-10) ---")
    initial = retrieve_naive(query, doc_embeddings, model, top_k=10)
    for rank, (idx, score) in enumerate(initial, 1):
        print(f"  {rank:2d}. (score: {score:.4f}) {DOCUMENTS[idx][:65]}...")

    # Step 2: Rerank to top-5
    print("\n--- Step 2: Reranked (top-5) ---")
    reranked = simple_rerank(query, initial, DOCUMENTS)[:5]
    for rank, (idx, score) in enumerate(reranked, 1):
        print(f"  {rank}. (score: {score:.4f}) {DOCUMENTS[idx][:65]}...")

    # Show rank changes
    print("\n--- Rank Changes ---")
    initial_order = [idx for idx, _ in initial[:5]]
    reranked_order = [idx for idx, _ in reranked]
    for idx, score in reranked:
        old_rank = initial_order.index(idx) + 1 if idx in initial_order else ">5"
        new_rank = reranked_order.index(idx) + 1
        change = ""
        if isinstance(old_rank, int):
            diff = old_rank - new_rank
            if diff > 0:
                change = f"(moved up {diff})"
            elif diff < 0:
                change = f"(moved down {abs(diff)})"
            else:
                change = "(unchanged)"
        print(f"  Doc {idx}: rank {old_rank} -> {new_rank} {change}")

    # Real cross-encoder example
    print("\n--- Real Cross-Encoder (if available) ---")
    try:
        from sentence_transformers import CrossEncoder

        reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        pairs = [(query, DOCUMENTS[idx]) for idx, _ in initial]
        scores = reranker.predict(pairs)

        scored = list(zip([idx for idx, _ in initial], scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        print("  Cross-encoder reranked results:")
        for rank, (idx, score) in enumerate(scored[:5], 1):
            print(f"  {rank}. (score: {score:.4f}) {DOCUMENTS[idx][:65]}...")
    except ImportError:
        print("  sentence-transformers not available for real cross-encoder.")
        print("  Install: pip install sentence-transformers")
    except Exception as e:
        print(f"  Could not load cross-encoder: {e}")


# ============================================================================
# Comparison
# ============================================================================

def compare_all_techniques(doc_embeddings, model):
    """Compare all techniques side by side."""
    print("\n" + "=" * 70)
    print("COMPARISON: ALL TECHNIQUES")
    print("=" * 70)

    queries = [
        "What is attention in neural networks?",
        "How to prevent model from memorizing training data?",
        "What algorithm adjusts weights to minimize error?",
    ]

    for query in queries:
        print(f"\nQuery: '{query}'")

        # Naive
        naive = retrieve_naive(query, doc_embeddings, model, top_k=3)
        # Expanded
        expanded = retrieve_with_expansion(query, doc_embeddings, model, top_k=3)
        # HyDE
        hyde = retrieve_with_hyde(query, doc_embeddings, model, top_k=3)

        print(f"  {'Method':<20} {'Top-1 Doc Index':<18} {'Top-1 Score':<15} {'Top-1 Preview'}")
        print(f"  {'-'*80}")

        for name, results in [("Naive", naive), ("Expanded", expanded), ("HyDE", hyde)]:
            idx, score = results[0]
            preview = DOCUMENTS[idx][:40]
            print(f"  {name:<20} {idx:<18} {score:<15.4f} {preview}...")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("ADVANCED RAG TECHNIQUES")
    print("=" * 70)
    print("Query expansion, HyDE, and cross-encoder reranking.\n")

    # Try loading embedding model
    model = None
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        print("Using sentence-transformer: all-MiniLM-L6-v2")
    except ImportError:
        print("Using pseudo-embeddings (install sentence-transformers for real results)")

    # Pre-compute document embeddings
    print(f"Embedding {len(DOCUMENTS)} documents...")
    doc_embeddings = get_embeddings(DOCUMENTS, model)
    print(f"Done. Shape: {doc_embeddings.shape}\n")

    demo_query_expansion(doc_embeddings, model)
    demo_hyde(doc_embeddings, model)
    demo_reranking(doc_embeddings, model)
    compare_all_techniques(doc_embeddings, model)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. Query expansion: rephrase for better coverage (improves recall).
2. HyDE: embed a hypothetical answer instead of the question.
3. Cross-encoder reranking: jointly score (query, doc) pairs (improves precision).
4. These techniques are complementary -- combine for best results.
5. Most production RAG systems use at least reranking.
""")
