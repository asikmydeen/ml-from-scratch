"""
Semantic Search Application
============================
Complete CLI semantic search app: index documents, search interface,
ranked results with relevance scores and text snippets.
"""

import numpy as np
import re
import time
import hashlib
from typing import List, Dict, Optional, Tuple

# ============================================================================
# Part 1: Document Collection
# ============================================================================

BUILT_IN_DOCUMENTS = [
    {
        "source": "ml_fundamentals.txt",
        "title": "Machine Learning Fundamentals",
        "content": """Machine learning is a branch of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing algorithms that can access data and use it to learn for themselves.

Supervised learning is the most common type of machine learning. The algorithm learns from labeled training data, where each example consists of an input and the desired output. Common supervised learning algorithms include linear regression for predicting continuous values, logistic regression for binary classification, decision trees that make sequential decisions based on feature values, and neural networks that can model complex nonlinear relationships.

Unsupervised learning works with unlabeled data to discover hidden patterns and structures. Clustering algorithms like K-means group similar data points together. Dimensionality reduction techniques like PCA reduce the number of features while preserving the most important information. Anomaly detection identifies unusual data points that differ significantly from the majority.

The machine learning workflow typically involves data collection, data preprocessing and cleaning, feature engineering, model selection, training, evaluation, and deployment. Each step is critical and affects the final model performance. Cross-validation helps assess how well the model generalizes to unseen data by training and testing on different subsets of the data.""",
    },
    {
        "source": "deep_learning.txt",
        "title": "Deep Learning Guide",
        "content": """Deep learning is a subset of machine learning that uses neural networks with many layers to model complex patterns in large amounts of data. The term deep refers to the number of layers in the network, with modern architectures having dozens or even hundreds of layers.

The fundamental building block is the artificial neuron, which takes weighted inputs, applies a nonlinear activation function, and produces an output. Common activation functions include ReLU (Rectified Linear Unit) which outputs max(0, x), sigmoid which maps values to the range (0, 1), and tanh which maps values to (-1, 1). ReLU is the most widely used because it avoids the vanishing gradient problem.

Convolutional neural networks (CNNs) are specialized architectures for processing grid-like data such as images. They use learned filters that slide across the input to detect patterns like edges, textures, and shapes. Popular CNN architectures include ResNet, VGG, and EfficientNet. CNNs have enabled breakthroughs in image classification, object detection, and image segmentation.

Recurrent neural networks (RNNs) are designed for sequential data like text and time series. Long Short-Term Memory (LSTM) networks and Gated Recurrent Units (GRUs) address the vanishing gradient problem in standard RNNs by using gating mechanisms to control information flow. However, transformers have largely replaced RNNs for most sequence tasks.

Training deep networks requires large datasets, significant computational resources (GPUs or TPUs), and careful hyperparameter tuning. Techniques like batch normalization, dropout, learning rate scheduling, and data augmentation help improve training stability and generalization.""",
    },
    {
        "source": "transformers.txt",
        "title": "Transformer Architecture",
        "content": """The transformer architecture was introduced in the 2017 paper Attention Is All You Need by Vaswani et al. It revolutionized natural language processing by replacing recurrence with self-attention, enabling parallel processing of sequences.

Self-attention is the core mechanism of transformers. For each position in a sequence, it computes attention weights over all other positions, determining which parts of the input are most relevant. The computation involves three learned projections: queries (Q), keys (K), and values (V). The attention output is computed as softmax(QK^T / sqrt(d_k)) * V, where d_k is the key dimension.

Multi-head attention runs multiple attention operations in parallel, each with different learned projections. This allows the model to attend to different aspects of the input simultaneously. The outputs are concatenated and projected to produce the final result.

The transformer encoder processes input bidirectionally, with each position attending to all positions. BERT (Bidirectional Encoder Representations from Transformers) uses only the encoder and is trained with masked language modeling. The transformer decoder generates output autoregressively, attending to previous positions and the encoder output. GPT (Generative Pre-trained Transformer) uses only the decoder.

Modern large language models like GPT-4, Claude, and Llama are scaled-up transformers with billions of parameters, trained on massive text corpora. They demonstrate remarkable capabilities in text generation, reasoning, and few-shot learning.""",
    },
    {
        "source": "nlp_overview.txt",
        "title": "Natural Language Processing",
        "content": """Natural language processing (NLP) enables computers to understand, interpret, and generate human language. It combines linguistics, computer science, and machine learning to bridge the gap between human communication and computer understanding.

Text preprocessing is the first step in most NLP pipelines. It includes tokenization (splitting text into words or subwords), lowercasing, removing stop words, stemming or lemmatization, and handling special characters. Modern models like BERT use subword tokenization methods like WordPiece or Byte-Pair Encoding (BPE) that can handle out-of-vocabulary words.

Word embeddings represent words as dense vectors where semantically similar words are close in vector space. Word2Vec and GloVe are classic approaches that learn static embeddings from co-occurrence statistics. Contextual embeddings from models like BERT and ELMo produce different representations for the same word depending on its context.

Key NLP tasks include sentiment analysis (determining if text is positive or negative), named entity recognition (identifying people, places, organizations in text), machine translation (converting between languages), text summarization (producing shorter versions of documents), and question answering (extracting answers from context).

The field has been transformed by large language models that achieve strong performance across many tasks with minimal task-specific training. Few-shot and zero-shot learning allow these models to perform tasks they were not explicitly trained for.""",
    },
    {
        "source": "computer_vision.txt",
        "title": "Computer Vision",
        "content": """Computer vision enables machines to interpret and understand visual information from the world, including images, videos, and 3D data. It is one of the most active areas of artificial intelligence research with widespread practical applications.

Image classification assigns a label to an entire image from a set of predefined categories. Modern approaches use deep convolutional neural networks trained on large datasets like ImageNet. Transfer learning from pre-trained models like ResNet or EfficientNet has made it possible to achieve high accuracy even with limited training data.

Object detection goes beyond classification to identify and locate multiple objects within an image. Two-stage detectors like Faster R-CNN first propose regions of interest, then classify them. Single-stage detectors like YOLO and SSD are faster because they predict bounding boxes and classes in a single pass. YOLO (You Only Look Once) is particularly popular for real-time applications.

Image segmentation assigns a class label to every pixel in an image. Semantic segmentation labels all pixels of a class the same way, while instance segmentation distinguishes between different objects of the same class. U-Net, DeepLab, and Mask R-CNN are popular architectures for segmentation tasks.

Recent advances include vision transformers (ViT) that apply the transformer architecture to images by treating image patches as tokens. Multi-modal models like CLIP learn joint representations of images and text, enabling zero-shot image classification and text-to-image search.""",
    },
    {
        "source": "reinforcement_learning.txt",
        "title": "Reinforcement Learning",
        "content": """Reinforcement learning (RL) is a type of machine learning where an agent learns to make decisions by interacting with an environment. The agent receives rewards or penalties for its actions and learns a policy that maximizes cumulative reward over time.

The key components of an RL system are the agent (the learner and decision maker), the environment (what the agent interacts with), states (representations of the current situation), actions (choices the agent can make), and rewards (feedback signals). The goal is to learn a policy that maps states to actions to maximize the expected total reward.

Value-based methods like Q-learning learn the expected return for each state-action pair. The Q-function Q(s, a) estimates how good it is to take action a in state s. Deep Q-Networks (DQN) use neural networks to approximate the Q-function for environments with large state spaces, like Atari games.

Policy gradient methods directly optimize the policy without learning a value function. REINFORCE computes gradients of the expected reward with respect to policy parameters. Actor-critic methods combine both approaches, using a value function (critic) to reduce variance in policy gradient estimates. PPO (Proximal Policy Optimization) is the most popular actor-critic algorithm.

RL has achieved remarkable results in game playing (AlphaGo, OpenAI Five), robotics (manipulation, locomotion), recommendation systems, and more recently in training large language models through RLHF (Reinforcement Learning from Human Feedback).""",
    },
]


# ============================================================================
# Part 2: Document Store (Indexing Pipeline)
# ============================================================================

class DocumentStore:
    """Manages document ingestion, chunking, embedding, and indexing."""

    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks = []
        self.embeddings = None
        self.model = None
        self.doc_hashes = set()  # Track indexed documents

        # Try loading embedding model
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            self.model_name = "all-MiniLM-L6-v2"
        except ImportError:
            self.embedding_dim = 384
            self.model_name = "hash-based (install sentence-transformers for real search)"

    def ingest(self, documents: List[Dict], verbose: bool = True):
        """Full indexing pipeline: load -> chunk -> embed -> index."""
        start = time.time()

        if verbose:
            print(f"  Embedding model: {self.model_name}")
            print(f"  Chunk size: {self.chunk_size}, Overlap: {self.chunk_overlap}")

        # Step 1: Chunk documents
        if verbose:
            print(f"\n  Step 1: Chunking {len(documents)} documents...")

        for doc in documents:
            doc_hash = hashlib.md5(doc["content"].encode()).hexdigest()
            if doc_hash in self.doc_hashes:
                continue
            self.doc_hashes.add(doc_hash)

            chunks = self._chunk_text(doc["content"], doc["source"], doc["title"])
            self.chunks.extend(chunks)

        if verbose:
            print(f"    Created {len(self.chunks)} chunks")

        # Step 2: Embed all chunks
        if verbose:
            print(f"  Step 2: Embedding {len(self.chunks)} chunks...")

        texts = [c["text"] for c in self.chunks]
        self.embeddings = self._embed(texts)

        if verbose:
            print(f"    Embedding shape: {self.embeddings.shape}")

        elapsed = time.time() - start
        if verbose:
            print(f"\n  Indexing complete in {elapsed:.2f}s")
            self._print_stats()

    def _chunk_text(self, text: str, source: str, title: str) -> List[Dict]:
        """Split text into overlapping chunks, respecting paragraph boundaries."""
        paragraphs = re.split(r'\n\s*\n', text.strip())
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        chunks = []
        current_text = ""
        chunk_idx = 0

        for para in paragraphs:
            if len(current_text) + len(para) > self.chunk_size and current_text:
                chunks.append({
                    "text": current_text.strip(),
                    "metadata": {
                        "source": source,
                        "title": title,
                        "chunk_index": chunk_idx,
                        "char_count": len(current_text.strip()),
                    }
                })
                chunk_idx += 1

                # Overlap: keep tail of current chunk
                if self.chunk_overlap > 0 and len(current_text) > self.chunk_overlap:
                    current_text = current_text[-self.chunk_overlap:]
                else:
                    current_text = ""

            current_text = current_text + "\n\n" + para if current_text else para

        # Last chunk
        if current_text.strip():
            chunks.append({
                "text": current_text.strip(),
                "metadata": {
                    "source": source,
                    "title": title,
                    "chunk_index": chunk_idx,
                    "char_count": len(current_text.strip()),
                }
            })

        return chunks

    def _embed(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts."""
        if self.model is not None:
            return self.model.encode(
                texts, show_progress_bar=False,
                normalize_embeddings=True, batch_size=32,
            ).astype(np.float32)

        # Hash-based fallback
        dim = self.embedding_dim
        embeddings = np.zeros((len(texts), dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                idx = hash(word) % dim
                embeddings[i, idx] += 1.0
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return embeddings / norms

    def _print_stats(self):
        """Print index statistics."""
        print(f"\n  Index Statistics:")
        print(f"    Total chunks: {len(self.chunks)}")
        print(f"    Embedding dimension: {self.embedding_dim}")

        sizes = [c["metadata"]["char_count"] for c in self.chunks]
        print(f"    Chunk sizes: min={min(sizes)}, max={max(sizes)}, avg={sum(sizes)/len(sizes):.0f}")

        sources = {}
        for c in self.chunks:
            src = c["metadata"]["source"]
            sources[src] = sources.get(src, 0) + 1
        print(f"    Chunks per document:")
        for src, count in sorted(sources.items()):
            print(f"      {src}: {count} chunks")


# ============================================================================
# Part 3: Search Engine (Query Pipeline)
# ============================================================================

class SearchEngine:
    """Handles queries, ranking, deduplication, and result formatting."""

    def __init__(self, doc_store: DocumentStore):
        self.store = doc_store
        self.query_cache = {}

    def search(self, query: str, top_k: int = 5,
               source_filter: Optional[str] = None) -> List[Dict]:
        """
        Full search pipeline:
          1. Embed query
          2. Vector similarity search
          3. Optional metadata filtering
          4. Deduplication
          5. Snippet extraction
          6. Result formatting
        """
        start = time.time()

        # Check cache
        cache_key = f"{query}|{top_k}|{source_filter}"
        if cache_key in self.query_cache:
            cached = self.query_cache[cache_key]
            cached["from_cache"] = True
            return cached

        # Step 1: Embed query
        query_emb = self.store._embed([query])[0]

        # Step 2: Compute similarities
        similarities = np.dot(self.store.embeddings, query_emb)

        # Step 3: Rank all results
        ranked_indices = np.argsort(similarities)[::-1]

        # Step 4: Filter, deduplicate, format
        results = []
        seen_texts = set()

        for idx in ranked_indices:
            if len(results) >= top_k:
                break

            chunk = self.store.chunks[idx]
            score = float(similarities[idx])

            # Source filter
            if source_filter and chunk["metadata"]["source"] != source_filter:
                continue

            # Deduplication (skip near-duplicate chunks)
            text_key = chunk["text"][:100]
            if text_key in seen_texts:
                continue
            seen_texts.add(text_key)

            # Extract snippet
            snippet = self._extract_snippet(chunk["text"], query, max_length=200)

            results.append({
                "rank": len(results) + 1,
                "score": score,
                "text": chunk["text"],
                "snippet": snippet,
                "source": chunk["metadata"]["source"],
                "title": chunk["metadata"]["title"],
                "chunk_index": chunk["metadata"]["chunk_index"],
            })

        elapsed = (time.time() - start) * 1000

        result = {
            "query": query,
            "results": results,
            "total_chunks_searched": len(self.store.chunks),
            "elapsed_ms": elapsed,
            "from_cache": False,
        }

        # Cache result
        self.query_cache[cache_key] = result
        return result

    def _extract_snippet(self, text: str, query: str, max_length: int = 200) -> str:
        """Extract the most relevant snippet from a chunk."""
        # Find sentences that contain query keywords
        query_words = set(query.lower().split()) - {"what", "how", "why", "when", "where", "is", "the", "a", "an", "do", "does"}
        sentences = re.split(r'(?<=[.!?])\s+', text)

        # Score each sentence by keyword overlap
        scored = []
        for sent in sentences:
            sent_words = set(sent.lower().split())
            overlap = len(query_words & sent_words)
            scored.append((overlap, sent))

        scored.sort(key=lambda x: x[0], reverse=True)

        # Take top sentence(s) up to max_length
        snippet = ""
        for _, sent in scored:
            if len(snippet) + len(sent) > max_length:
                if not snippet:
                    snippet = sent[:max_length] + "..."
                break
            snippet = snippet + " " + sent if snippet else sent

        return snippet.strip() if snippet else text[:max_length] + "..."


# ============================================================================
# Part 4: Result Formatter
# ============================================================================

def format_results(search_result: Dict, show_full_text: bool = False):
    """Pretty-print search results."""
    query = search_result["query"]
    results = search_result["results"]
    elapsed = search_result["elapsed_ms"]
    total = search_result["total_chunks_searched"]
    cached = search_result.get("from_cache", False)

    cache_label = " (cached)" if cached else ""
    print(f"\n  Query: \"{query}\"")
    print(f"  {len(results)} results from {total} chunks in {elapsed:.1f}ms{cache_label}")
    print(f"  {'-'*65}")

    if not results:
        print(f"  No results found.")
        return

    for r in results:
        # Score bar
        bar_len = int(r["score"] * 20)
        bar = "#" * bar_len + "." * (20 - bar_len)

        print(f"\n  [{r['rank']}] Score: {r['score']:.4f} [{bar}]")
        print(f"      Source: {r['title']} ({r['source']}, chunk {r['chunk_index']})")
        print(f"      Snippet: {r['snippet'][:150]}...")

        if show_full_text:
            print(f"      Full text: {r['text'][:300]}...")


# ============================================================================
# Part 5: Interactive CLI
# ============================================================================

def run_interactive_search(engine: SearchEngine):
    """Run interactive search CLI."""
    print("\n" + "=" * 70)
    print("INTERACTIVE SEMANTIC SEARCH")
    print("=" * 70)
    print("""
  Commands:
    <query>              Search for something
    /sources             List available document sources
    /stats               Show index statistics
    /cache               Show cache statistics
    /help                Show this help message
    /quit                Exit the search

  Examples:
    How do transformers work?
    What is reinforcement learning?
    image classification techniques
    gradient descent optimization
""")

    while True:
        try:
            query = input("  Search> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            break

        if not query:
            continue

        if query.lower() in ["/quit", "/exit", "/q"]:
            print("  Goodbye!")
            break

        if query.lower() == "/help":
            print("  Commands: /sources, /stats, /cache, /help, /quit")
            continue

        if query.lower() == "/sources":
            sources = set(c["metadata"]["source"] for c in engine.store.chunks)
            print(f"  Available sources:")
            for src in sorted(sources):
                count = sum(1 for c in engine.store.chunks if c["metadata"]["source"] == src)
                print(f"    {src} ({count} chunks)")
            continue

        if query.lower() == "/stats":
            engine.store._print_stats()
            continue

        if query.lower() == "/cache":
            print(f"  Cached queries: {len(engine.query_cache)}")
            for key in list(engine.query_cache.keys())[:5]:
                q = key.split("|")[0]
                print(f"    \"{q[:40]}...\"")
            continue

        # Source filter
        source_filter = None
        if " from:" in query:
            parts = query.split(" from:")
            query = parts[0].strip()
            source_filter = parts[1].strip()

        # Run search
        result = engine.search(query, top_k=5, source_filter=source_filter)
        format_results(result)


# ============================================================================
# Part 6: Demo Queries (Non-Interactive)
# ============================================================================

def run_demo_queries(engine: SearchEngine):
    """Run preset demo queries to show the system working."""
    print("\n" + "=" * 70)
    print("DEMO QUERIES")
    print("=" * 70)

    demo_queries = [
        "How do transformers process sequences?",
        "What is the difference between supervised and unsupervised learning?",
        "How does YOLO work for object detection?",
        "What is reinforcement learning from human feedback?",
        "What activation functions are used in neural networks?",
        "How are word embeddings learned?",
    ]

    for query in demo_queries:
        result = engine.search(query, top_k=3)
        format_results(result)

    # Demonstrate source filtering
    print("\n" + "=" * 70)
    print("FILTERED SEARCH (source filter)")
    print("=" * 70)

    result = engine.search("neural networks", top_k=3, source_filter="deep_learning.txt")
    format_results(result)

    # Demonstrate caching
    print("\n" + "=" * 70)
    print("CACHED SEARCH (second query is instant)")
    print("=" * 70)

    result1 = engine.search("How do transformers work?", top_k=3)
    format_results(result1)

    result2 = engine.search("How do transformers work?", top_k=3)
    format_results(result2)


# ============================================================================
# Part 7: Search Quality Report
# ============================================================================

def run_quality_report(engine: SearchEngine):
    """Evaluate search quality with known-answer queries."""
    print("\n" + "=" * 70)
    print("SEARCH QUALITY REPORT")
    print("=" * 70)

    # Test queries with expected top sources
    test_cases = [
        {
            "query": "What is self-attention in transformers?",
            "expected_source": "transformers.txt",
        },
        {
            "query": "How does YOLO detect objects in images?",
            "expected_source": "computer_vision.txt",
        },
        {
            "query": "What is Q-learning?",
            "expected_source": "reinforcement_learning.txt",
        },
        {
            "query": "What are word embeddings?",
            "expected_source": "nlp_overview.txt",
        },
        {
            "query": "What is supervised learning?",
            "expected_source": "ml_fundamentals.txt",
        },
        {
            "query": "What is batch normalization?",
            "expected_source": "deep_learning.txt",
        },
    ]

    correct = 0
    total = len(test_cases)

    print(f"\n  {'Query':<45} {'Expected':<25} {'Got':<25} {'Status'}")
    print(f"  {'-'*100}")

    for tc in test_cases:
        result = engine.search(tc["query"], top_k=1)
        if result["results"]:
            got_source = result["results"][0]["source"]
            score = result["results"][0]["score"]
        else:
            got_source = "NO RESULTS"
            score = 0.0

        is_correct = got_source == tc["expected_source"]
        correct += int(is_correct)
        status = "PASS" if is_correct else "FAIL"

        print(f"  {tc['query'][:43]:<45} {tc['expected_source']:<25} {got_source:<25} [{status}] ({score:.3f})")

    accuracy = correct / total * 100
    print(f"\n  Accuracy: {correct}/{total} ({accuracy:.0f}%)")

    if accuracy >= 80:
        print(f"  Assessment: GOOD -- search quality is working well")
    elif accuracy >= 50:
        print(f"  Assessment: FAIR -- some queries return wrong sources")
    else:
        print(f"  Assessment: POOR -- likely using pseudo-embeddings, install sentence-transformers")

    # Latency report
    print(f"\n  Latency Report:")
    times = []
    for tc in test_cases:
        # Clear cache for fair measurement
        engine.query_cache.clear()
        start = time.time()
        engine.search(tc["query"], top_k=5)
        times.append((time.time() - start) * 1000)

    print(f"    Mean: {np.mean(times):.1f} ms")
    print(f"    P50:  {np.percentile(times, 50):.1f} ms")
    print(f"    P95:  {np.percentile(times, 95):.1f} ms")
    print(f"    P99:  {np.percentile(times, 99):.1f} ms")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("SEMANTIC SEARCH APPLICATION")
    print("=" * 70)
    print("Complete search system: index, search, rank, display.\n")

    # Build index
    print("=" * 70)
    print("BUILDING INDEX")
    print("=" * 70)

    store = DocumentStore(chunk_size=400, chunk_overlap=50)
    store.ingest(BUILT_IN_DOCUMENTS)

    # Create search engine
    engine = SearchEngine(store)

    # Run demo queries
    run_demo_queries(engine)

    # Quality report
    run_quality_report(engine)

    # Interactive mode (only if running in a terminal)
    import sys
    if sys.stdin.isatty():
        print("\n" + "=" * 70)
        print("Entering interactive mode. Type /quit to exit.")
        run_interactive_search(engine)
    else:
        print("\n  (Non-interactive mode -- skipping interactive search)")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. A semantic search app combines: chunking, embedding, indexing, querying.
2. Document processing: split at paragraph boundaries with overlap.
3. Query pipeline: embed -> search -> filter -> deduplicate -> format.
4. Snippet extraction highlights the most relevant text in each result.
5. Caching avoids redundant embedding and search computation.
6. Quality testing with known-answer queries reveals search weaknesses.
7. Start simple, measure quality, improve the weakest component.
""")
