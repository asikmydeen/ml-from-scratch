"""
Full RAG Pipeline
==================
Complete RAG pipeline from scratch: load documents, chunk, embed,
store in FAISS, retrieve on query, format prompt, generate answer.
"""

import numpy as np
import re
import time
import json
from typing import List, Dict, Optional, Tuple

# ============================================================================
# Part 1: Document Loading
# ============================================================================

# Sample documents (in production, you'd load from files)
SAMPLE_DOCUMENTS = [
    {
        "source": "python_guide.txt",
        "title": "Python Programming Guide",
        "content": """Python is a high-level, interpreted programming language known for its simplicity and readability. Created by Guido van Rossum and first released in 1991, Python has become one of the most popular programming languages in the world.

Python supports multiple programming paradigms, including procedural, object-oriented, and functional programming. Its design philosophy emphasizes code readability, using significant indentation to define code blocks rather than curly braces.

Key features of Python include dynamic typing, automatic memory management through garbage collection, and a comprehensive standard library. The standard library includes modules for file I/O, regular expressions, threading, networking, and web services.

Python's package ecosystem is vast, managed through pip (Python Package Installer) and PyPI (Python Package Index). Popular libraries include NumPy for numerical computing, pandas for data analysis, Django and Flask for web development, and PyTorch and TensorFlow for machine learning.

Python 3 is the current major version. Python 2 reached end-of-life in January 2020. The latest Python 3 release includes features like pattern matching (match/case), improved error messages, and performance optimizations through the faster CPython interpreter.""",
    },
    {
        "source": "ml_overview.txt",
        "title": "Machine Learning Overview",
        "content": """Machine learning is a branch of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing algorithms that can access data and use it to learn for themselves.

Supervised learning is the most common type, where the algorithm learns from labeled training data. Each example consists of an input and the desired output. Common algorithms include linear regression, decision trees, random forests, and neural networks.

Unsupervised learning works with unlabeled data, discovering hidden patterns and structures. Clustering algorithms like K-means group similar data points. Dimensionality reduction techniques like PCA reduce feature space while preserving information.

Deep learning, a subset of machine learning, uses neural networks with many layers to model complex patterns. Convolutional neural networks (CNNs) excel at image tasks, while transformers have revolutionized natural language processing since their introduction in 2017.

The transformer architecture uses self-attention mechanisms to process sequences in parallel, unlike recurrent neural networks which process sequentially. Models like BERT, GPT, and T5 are all based on the transformer architecture and have achieved state-of-the-art results across NLP tasks.

Model evaluation uses metrics appropriate to the task: accuracy, precision, recall, and F1 for classification; MSE and MAE for regression; BLEU and ROUGE for text generation. Cross-validation helps assess generalization performance.""",
    },
    {
        "source": "climate_science.txt",
        "title": "Climate Science Basics",
        "content": """Climate change refers to long-term shifts in global temperatures and weather patterns. While climate has changed naturally throughout Earth's history, current changes are primarily driven by human activities, especially the burning of fossil fuels since the Industrial Revolution.

The greenhouse effect is a natural process where certain gases in Earth's atmosphere trap heat from the sun. The main greenhouse gases are carbon dioxide (CO2), methane (CH4), nitrous oxide (N2O), and fluorinated gases. Human activities have increased atmospheric CO2 from about 280 parts per million (ppm) before the Industrial Revolution to over 420 ppm today.

Global average temperatures have risen approximately 1.1 degrees Celsius since the pre-industrial era. The Paris Agreement, adopted in 2015, aims to limit warming to 1.5 degrees above pre-industrial levels. Achieving this requires reducing global greenhouse gas emissions by approximately 45 percent by 2030 and reaching net zero by 2050.

The effects of climate change include rising sea levels due to melting ice caps, more frequent extreme weather events, ocean acidification, biodiversity loss, and disruptions to agriculture and food systems. Arctic sea ice has declined by about 13 percent per decade since satellite measurements began in 1979.

Renewable energy sources including solar, wind, hydroelectric, and geothermal power are key to reducing emissions. Solar energy costs have dropped by approximately 90 percent since 2010. Electric vehicles, improved energy efficiency, and carbon capture technologies also play important roles in mitigation strategies.""",
    },
]


def load_documents(documents: List[Dict]) -> List[Dict]:
    """Load and prepare documents with metadata."""
    loaded = []
    for doc in documents:
        loaded.append({
            "content": doc["content"].strip(),
            "metadata": {
                "source": doc["source"],
                "title": doc["title"],
                "char_count": len(doc["content"]),
            }
        })
    return loaded


# ============================================================================
# Part 2: Chunking
# ============================================================================

def chunk_documents(documents: List[Dict], chunk_size: int = 500,
                    overlap: int = 50) -> List[Dict]:
    """Chunk documents with recursive splitting, preserving metadata."""
    all_chunks = []

    for doc in documents:
        text = doc["content"]
        metadata = doc["metadata"]

        # Split on paragraphs first, then sentences if needed
        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        current_chunk = ""
        chunk_index = 0

        for para in paragraphs:
            if len(current_chunk) + len(para) > chunk_size and current_chunk:
                # Save current chunk
                all_chunks.append({
                    "text": current_chunk.strip(),
                    "metadata": {
                        **metadata,
                        "chunk_index": chunk_index,
                    }
                })
                chunk_index += 1

                # Overlap: keep last part of current chunk
                if overlap > 0 and len(current_chunk) > overlap:
                    current_chunk = current_chunk[-overlap:]
                else:
                    current_chunk = ""

            if current_chunk:
                current_chunk += "\n\n" + para
            else:
                current_chunk = para

        # Don't forget last chunk
        if current_chunk.strip():
            all_chunks.append({
                "text": current_chunk.strip(),
                "metadata": {
                    **metadata,
                    "chunk_index": chunk_index,
                }
            })

    return all_chunks


# ============================================================================
# Part 3: Embedding
# ============================================================================

def embed_chunks(chunks: List[Dict], model=None) -> np.ndarray:
    """Embed all chunks using sentence-transformers or fallback to random."""
    texts = [c["text"] for c in chunks]

    if model is not None:
        print(f"  Embedding {len(texts)} chunks with sentence-transformer...")
        embeddings = model.encode(texts, show_progress_bar=False, batch_size=32)
        return np.array(embeddings).astype(np.float32)

    # Fallback: hash-based pseudo-embeddings (deterministic, for demo)
    print(f"  Creating pseudo-embeddings for {len(texts)} chunks (no model loaded)...")
    dim = 384
    embeddings = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        # Use hash of words to create deterministic pseudo-embedding
        words = text.lower().split()
        for j, word in enumerate(words):
            idx = hash(word) % dim
            embeddings[i, idx] += 1.0
    # Normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    embeddings = embeddings / norms
    return embeddings


def embed_query(query: str, model=None) -> np.ndarray:
    """Embed a single query."""
    if model is not None:
        return model.encode([query], show_progress_bar=False).astype(np.float32)

    # Fallback
    dim = 384
    embedding = np.zeros((1, dim), dtype=np.float32)
    for word in query.lower().split():
        idx = hash(word) % dim
        embedding[0, idx] += 1.0
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding


# ============================================================================
# Part 4: Vector Store
# ============================================================================

class SimpleVectorStore:
    """Simple vector store using numpy (FAISS-free fallback)."""

    def __init__(self, embeddings: np.ndarray, chunks: List[Dict]):
        self.embeddings = embeddings
        self.chunks = chunks

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> List[Dict]:
        """Search for most similar chunks."""
        # Cosine similarity via dot product (assumes normalized)
        similarities = np.dot(self.embeddings, query_embedding.T).squeeze()
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "text": self.chunks[idx]["text"],
                "metadata": self.chunks[idx]["metadata"],
                "score": float(similarities[idx]),
            })
        return results


class FAISSVectorStore:
    """Vector store using FAISS for efficient search."""

    def __init__(self, embeddings: np.ndarray, chunks: List[Dict]):
        import faiss
        self.chunks = chunks
        dim = embeddings.shape[1]

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> List[Dict]:
        import faiss
        faiss.normalize_L2(query_embedding)
        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0:
                results.append({
                    "text": self.chunks[idx]["text"],
                    "metadata": self.chunks[idx]["metadata"],
                    "score": float(score),
                })
        return results


def create_vector_store(embeddings, chunks):
    """Create vector store, preferring FAISS if available."""
    try:
        import faiss
        print("  Using FAISS vector store")
        return FAISSVectorStore(embeddings.copy(), chunks)
    except ImportError:
        print("  Using numpy vector store (FAISS not installed)")
        return SimpleVectorStore(embeddings, chunks)


# ============================================================================
# Part 5: RAG Prompt and Generation
# ============================================================================

def build_rag_prompt(query: str, context_chunks: List[Dict]) -> str:
    """Build the augmented prompt with retrieved context."""
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        source = chunk["metadata"].get("title", "Unknown")
        context_parts.append(f"[Source {i}: {source}]\n{chunk['text']}")

    context = "\n\n".join(context_parts)

    prompt = f"""Answer the question based ONLY on the following context. If the answer is not in the context, say "I don't have enough information to answer this question."

Context:
{context}

Question: {query}

Answer:"""

    return prompt


def generate_answer(prompt: str, model=None, tokenizer=None) -> str:
    """Generate an answer using an LLM, or simulate for demo."""
    if model is not None and tokenizer is not None:
        import torch
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=200, temperature=0.7,
                                     do_sample=True)
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:],
                                    skip_special_tokens=True)
        return response.strip()

    # Simulate: extract answer from context (simple keyword matching)
    # In production, this would be an LLM call
    return "[Simulated answer based on retrieved context]"


# ============================================================================
# Part 6: Complete Pipeline
# ============================================================================

class RAGPipeline:
    """Complete RAG pipeline: ingest, embed, store, query."""

    def __init__(self, chunk_size=500, chunk_overlap=50, top_k=3):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.vector_store = None
        self.chunks = None
        self.embed_model = None

        # Try loading sentence-transformer
        try:
            from sentence_transformers import SentenceTransformer
            self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")
            print("Loaded sentence-transformer: all-MiniLM-L6-v2")
        except ImportError:
            print("sentence-transformers not available, using pseudo-embeddings")

    def ingest(self, documents: List[Dict]):
        """Ingest documents: load, chunk, embed, store."""
        print("\n--- INGESTION PIPELINE ---")

        # Step 1: Load
        print("Step 1: Loading documents...")
        loaded = load_documents(documents)
        print(f"  Loaded {len(loaded)} documents")

        # Step 2: Chunk
        print("Step 2: Chunking...")
        self.chunks = chunk_documents(loaded, self.chunk_size, self.chunk_overlap)
        print(f"  Created {len(self.chunks)} chunks")

        # Step 3: Embed
        print("Step 3: Embedding...")
        embeddings = embed_chunks(self.chunks, self.embed_model)
        print(f"  Embedding shape: {embeddings.shape}")

        # Step 4: Store
        print("Step 4: Storing in vector database...")
        self.vector_store = create_vector_store(embeddings, self.chunks)
        print("  Done!")

    def query(self, question: str, verbose: bool = True) -> Dict:
        """Query the RAG pipeline."""
        if self.vector_store is None:
            return {"answer": "Pipeline not initialized. Call ingest() first."}

        start_time = time.time()

        # Step 1: Embed query
        query_embedding = embed_query(question, self.embed_model)

        # Step 2: Retrieve
        results = self.vector_store.search(query_embedding, self.top_k)

        # Step 3: Build prompt
        prompt = build_rag_prompt(question, results)

        # Step 4: Generate (simulated)
        answer = generate_answer(prompt)

        elapsed = (time.time() - start_time) * 1000

        if verbose:
            print(f"\nQuestion: {question}")
            print(f"Retrieved {len(results)} chunks in {elapsed:.1f}ms:")
            for i, r in enumerate(results, 1):
                source = r["metadata"].get("title", "Unknown")
                print(f"  {i}. [{source}] (score: {r['score']:.4f})")
                print(f"     {r['text'][:100]}...")
            print(f"\nGenerated prompt length: {len(prompt)} chars")

        return {
            "question": question,
            "answer": answer,
            "sources": results,
            "prompt": prompt,
            "elapsed_ms": elapsed,
        }


# ============================================================================
# Part 7: Run the Pipeline
# ============================================================================

def main():
    print("FULL RAG PIPELINE")
    print("=" * 70)
    print("Building a complete RAG system from scratch.\n")

    # Create pipeline
    pipeline = RAGPipeline(chunk_size=400, chunk_overlap=50, top_k=3)

    # Ingest documents
    pipeline.ingest(SAMPLE_DOCUMENTS)

    # Query
    print("\n" + "=" * 70)
    print("QUERYING THE PIPELINE")
    print("=" * 70)

    questions = [
        "What programming paradigms does Python support?",
        "What is the transformer architecture?",
        "How much has global temperature risen?",
        "What are the main greenhouse gases?",
        "Who created Python?",
        "What is quantum computing?",  # Not in our documents
    ]

    for question in questions:
        result = pipeline.query(question)
        print()

    # Show pipeline statistics
    print("=" * 70)
    print("PIPELINE STATISTICS")
    print("=" * 70)
    print(f"  Documents ingested: {len(SAMPLE_DOCUMENTS)}")
    print(f"  Total chunks: {len(pipeline.chunks)}")
    print(f"  Chunk size target: {pipeline.chunk_size} chars")
    print(f"  Top-k retrieval: {pipeline.top_k}")

    chunk_sizes = [len(c["text"]) for c in pipeline.chunks]
    print(f"  Actual chunk sizes: min={min(chunk_sizes)}, max={max(chunk_sizes)}, avg={sum(chunk_sizes)/len(chunk_sizes):.0f}")

    # Show chunk distribution by source
    print("\n  Chunks per document:")
    sources = {}
    for c in pipeline.chunks:
        src = c["metadata"]["source"]
        sources[src] = sources.get(src, 0) + 1
    for src, count in sources.items():
        print(f"    {src}: {count} chunks")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. The ingestion pipeline: load -> chunk -> embed -> store
2. The query pipeline: embed query -> retrieve -> format prompt -> generate
3. Each step affects final answer quality
4. Most RAG failures are retrieval failures (wrong chunks retrieved)
5. Monitor: retrieval scores, prompt length, answer faithfulness
6. Next: advanced techniques (reranking, HyDE, query expansion)
""")


if __name__ == "__main__":
    main()
