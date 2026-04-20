"""
Text Chunking Strategies
=========================
Implement 4 chunking strategies from scratch and compare them on a sample document.
"""

import re
from typing import List, Dict, Optional

# ============================================================================
# Sample Document
# ============================================================================

SAMPLE_DOCUMENT = """
# Introduction to Machine Learning

Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing computer programs that can access data and use it to learn for themselves.

## Supervised Learning

Supervised learning is the most common type of machine learning. In supervised learning, the algorithm learns from labeled training data. Each training example consists of an input (features) and the desired output (label).

Common supervised learning algorithms include linear regression for continuous outputs, logistic regression for classification, decision trees that split data based on feature values, random forests that combine multiple decision trees, and support vector machines that find optimal decision boundaries.

The key challenge in supervised learning is avoiding overfitting, where the model memorizes training data instead of learning general patterns. Techniques like cross-validation, regularization, and early stopping help prevent this.

## Unsupervised Learning

Unlike supervised learning, unsupervised learning works with unlabeled data. The algorithm must find patterns and structure on its own. This is useful when you don't have labeled data or when you want to discover hidden patterns.

Clustering algorithms like K-means and DBSCAN group similar data points together. Dimensionality reduction techniques like PCA and t-SNE reduce the number of features while preserving important information. Anomaly detection identifies unusual data points that don't fit normal patterns.

## Reinforcement Learning

Reinforcement learning is a type of machine learning where an agent learns to make decisions by interacting with an environment. The agent receives rewards or penalties for its actions and learns to maximize cumulative reward over time.

Key concepts in reinforcement learning include the policy (the agent's strategy), the value function (expected future reward), and the reward signal (immediate feedback). Famous applications include game playing (AlphaGo, Atari), robotics, and recommendation systems.

## Deep Learning

Deep learning is a subset of machine learning that uses neural networks with many layers. These deep neural networks can learn complex patterns in data that simpler models cannot capture.

Convolutional neural networks (CNNs) are designed for image processing and computer vision tasks. Recurrent neural networks (RNNs) and their variants (LSTM, GRU) are designed for sequential data like text and time series. Transformers, introduced in the "Attention is All You Need" paper, have revolutionized natural language processing.

The success of deep learning is driven by three factors: large amounts of training data, powerful GPU hardware for computation, and algorithmic innovations like batch normalization, dropout, and residual connections.

## Practical Considerations

When building machine learning systems, several practical considerations matter. Data quality is often more important than model complexity. Feature engineering can dramatically improve model performance. Proper evaluation metrics should align with business objectives.

Model deployment requires careful consideration of latency, throughput, and resource requirements. Monitoring deployed models for data drift and performance degradation is essential for maintaining accuracy over time.
"""

# ============================================================================
# Strategy 1: Fixed-Size Chunking
# ============================================================================

def chunk_fixed_size(text: str, chunk_size: int = 500,
                     overlap: int = 50) -> List[Dict]:
    """
    Split text into fixed-size chunks by character count.

    Pros: Simple, predictable chunk sizes
    Cons: May split mid-sentence or mid-word
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        # Don't go past the end
        if end >= len(text):
            end = len(text)

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "strategy": "fixed_size",
                "start_char": start,
                "end_char": end,
                "char_count": len(chunk_text),
            })

        # Move forward by (chunk_size - overlap)
        start += chunk_size - overlap

    return chunks


# ============================================================================
# Strategy 2: Sentence-Based Chunking
# ============================================================================

def split_sentences(text: str) -> List[str]:
    """Split text into sentences using regex."""
    # Split on period, exclamation, or question mark followed by space or newline
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_by_sentences(text: str, max_chunk_size: int = 500,
                       overlap_sentences: int = 1) -> List[Dict]:
    """
    Split text into chunks at sentence boundaries.

    Pros: Never splits mid-sentence
    Cons: Chunk sizes may vary significantly
    """
    sentences = split_sentences(text)
    chunks = []
    current_chunk = []
    current_size = 0

    for i, sentence in enumerate(sentences):
        sentence_size = len(sentence)

        # If adding this sentence exceeds the limit, save current chunk
        if current_size + sentence_size > max_chunk_size and current_chunk:
            chunk_text = ' '.join(current_chunk).strip()
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "strategy": "sentence",
                    "sentence_count": len(current_chunk),
                    "char_count": len(chunk_text),
                })

            # Overlap: keep last N sentences
            if overlap_sentences > 0 and len(current_chunk) > overlap_sentences:
                current_chunk = current_chunk[-overlap_sentences:]
                current_size = sum(len(s) for s in current_chunk)
            else:
                current_chunk = []
                current_size = 0

        current_chunk.append(sentence)
        current_size += sentence_size

    # Don't forget the last chunk
    if current_chunk:
        chunk_text = ' '.join(current_chunk).strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "strategy": "sentence",
                "sentence_count": len(current_chunk),
                "char_count": len(chunk_text),
            })

    return chunks


# ============================================================================
# Strategy 3: Paragraph-Based Chunking
# ============================================================================

def chunk_by_paragraphs(text: str, max_chunk_size: int = 800,
                        overlap_paragraphs: int = 0) -> List[Dict]:
    """
    Split text at paragraph boundaries (double newlines).

    Pros: Preserves paragraph structure, natural topic boundaries
    Cons: Paragraphs vary wildly in size
    """
    # Split on double newlines (paragraph boundaries)
    paragraphs = re.split(r'\n\s*\n', text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    chunks = []
    current_chunk = []
    current_size = 0

    for para in paragraphs:
        para_size = len(para)

        if current_size + para_size > max_chunk_size and current_chunk:
            chunk_text = '\n\n'.join(current_chunk).strip()
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "strategy": "paragraph",
                    "paragraph_count": len(current_chunk),
                    "char_count": len(chunk_text),
                })

            # Overlap
            if overlap_paragraphs > 0 and len(current_chunk) > overlap_paragraphs:
                current_chunk = current_chunk[-overlap_paragraphs:]
                current_size = sum(len(p) for p in current_chunk)
            else:
                current_chunk = []
                current_size = 0

        current_chunk.append(para)
        current_size += para_size

    if current_chunk:
        chunk_text = '\n\n'.join(current_chunk).strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "strategy": "paragraph",
                "paragraph_count": len(current_chunk),
                "char_count": len(chunk_text),
            })

    return chunks


# ============================================================================
# Strategy 4: Recursive Character Text Splitter
# ============================================================================

def chunk_recursive(text: str, chunk_size: int = 500, overlap: int = 50,
                    separators: Optional[List[str]] = None) -> List[Dict]:
    """
    Recursive character text splitter (similar to LangChain's default).

    Try the largest separator first. If chunks are still too big,
    recursively split with smaller separators.

    Separators (tried in order):
      1. "\\n\\n" (paragraphs)
      2. "\\n" (lines)
      3. ". " (sentences)
      4. " " (words)
      5. "" (characters)
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(text, sep_idx=0):
        if len(text) <= chunk_size:
            return [text]

        if sep_idx >= len(separators):
            # Last resort: hard split
            return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size - overlap)]

        sep = separators[sep_idx]
        if sep:
            parts = text.split(sep)
        else:
            # Character-level split
            parts = list(text)

        result_chunks = []
        current = ""

        for part in parts:
            piece = part if not sep else (part + sep if part != parts[-1] else part)

            if len(current) + len(piece) > chunk_size:
                if current:
                    # If current chunk is still too big, recurse with next separator
                    if len(current) > chunk_size:
                        result_chunks.extend(_split(current, sep_idx + 1))
                    else:
                        result_chunks.append(current)
                    current = ""

                # If single piece is too big, recurse
                if len(piece) > chunk_size:
                    result_chunks.extend(_split(piece, sep_idx + 1))
                else:
                    current = piece
            else:
                current += piece

        if current:
            if len(current) > chunk_size:
                result_chunks.extend(_split(current, sep_idx + 1))
            else:
                result_chunks.append(current)

        return result_chunks

    raw_chunks = _split(text)

    chunks = []
    for i, chunk_text in enumerate(raw_chunks):
        chunk_text = chunk_text.strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "strategy": "recursive",
                "chunk_index": i,
                "char_count": len(chunk_text),
            })

    return chunks


# ============================================================================
# Comparison
# ============================================================================

def compare_strategies():
    """Compare all chunking strategies on the sample document."""
    print("=" * 70)
    print("COMPARING CHUNKING STRATEGIES")
    print("=" * 70)

    print(f"\nDocument length: {len(SAMPLE_DOCUMENT)} characters")
    print(f"Target chunk size: ~500 characters\n")

    strategies = [
        ("Fixed-Size (500 chars, 50 overlap)", chunk_fixed_size(SAMPLE_DOCUMENT, 500, 50)),
        ("Sentence-Based (500 chars max)", chunk_by_sentences(SAMPLE_DOCUMENT, 500, 1)),
        ("Paragraph-Based (800 chars max)", chunk_by_paragraphs(SAMPLE_DOCUMENT, 800)),
        ("Recursive (500 chars)", chunk_recursive(SAMPLE_DOCUMENT, 500, 50)),
    ]

    for name, chunks in strategies:
        print(f"\n--- {name} ---")
        print(f"  Number of chunks: {len(chunks)}")

        sizes = [c["char_count"] for c in chunks]
        print(f"  Chunk sizes: min={min(sizes)}, max={max(sizes)}, avg={sum(sizes)/len(sizes):.0f}")

        # Show first chunk preview
        print(f"  First chunk preview: {chunks[0]['text'][:100]}...")

        # Check for mid-sentence splits (a rough proxy for quality)
        mid_sentence_splits = 0
        for c in chunks:
            text = c["text"]
            if text and text[0].islower() and not text.startswith("and "):
                mid_sentence_splits += 1

        print(f"  Chunks starting mid-sentence: {mid_sentence_splits}")

    # Detailed view
    print("\n" + "=" * 70)
    print("DETAILED CHUNK COMPARISON (first 3 chunks each)")
    print("=" * 70)

    for name, chunks in strategies:
        print(f"\n=== {name} ===")
        for i, chunk in enumerate(chunks[:3]):
            text_preview = chunk["text"][:150].replace('\n', ' ')
            print(f"  Chunk {i+1} ({chunk['char_count']} chars): {text_preview}...")
            print()


# ============================================================================
# Chunk Size Impact
# ============================================================================

def show_chunk_size_impact():
    """Show how chunk size affects the number and quality of chunks."""
    print("\n" + "=" * 70)
    print("CHUNK SIZE IMPACT")
    print("=" * 70)

    print(f"\n{'Chunk Size':<15} {'Num Chunks':<15} {'Avg Size':<15} {'Min Size':<15} {'Max Size'}")
    print("-" * 70)

    for size in [100, 200, 500, 1000, 2000]:
        chunks = chunk_recursive(SAMPLE_DOCUMENT, chunk_size=size, overlap=int(size * 0.1))
        sizes = [c["char_count"] for c in chunks]
        print(f"{size:<15} {len(chunks):<15} {sum(sizes)/len(sizes):<15.0f} {min(sizes):<15} {max(sizes)}")

    print("""
Observations:
  - Smaller chunks = more chunks, more precise retrieval, less context
  - Larger chunks = fewer chunks, more context, less precise retrieval
  - Sweet spot for most use cases: 256-512 tokens (roughly 500-1500 chars)
""")


# ============================================================================
# Overlap Demonstration
# ============================================================================

def show_overlap_effect():
    """Demonstrate the effect of overlap between chunks."""
    print("=" * 70)
    print("OVERLAP EFFECT")
    print("=" * 70)

    short_text = (
        "The quick brown fox jumps over the lazy dog. "
        "Pack my box with five dozen liquor jugs. "
        "How vexingly quick daft zebras jump. "
        "The five boxing wizards jump quickly."
    )

    print(f"\nText: {short_text}\n")

    for overlap in [0, 20, 50]:
        chunks = chunk_fixed_size(short_text, chunk_size=80, overlap=overlap)
        print(f"--- Overlap: {overlap} chars ---")
        for i, c in enumerate(chunks):
            print(f"  Chunk {i+1}: '{c['text']}'")
        print()

    print("With overlap, adjacent chunks share boundary text.")
    print("This ensures no information is lost at chunk boundaries.")


# ============================================================================
# Metadata Preservation
# ============================================================================

def show_metadata():
    """Show how to preserve metadata during chunking."""
    print("\n" + "=" * 70)
    print("METADATA PRESERVATION")
    print("=" * 70)

    # Simulate chunking a document with metadata
    document = {
        "source": "ml_textbook.pdf",
        "title": "Introduction to Machine Learning",
        "author": "Jane Smith",
        "date": "2024-01-15",
    }

    chunks = chunk_by_paragraphs(SAMPLE_DOCUMENT, max_chunk_size=600)

    print(f"\nDocument: {document['title']}")
    print(f"Source: {document['source']}")
    print(f"\nChunks with metadata:\n")

    for i, chunk in enumerate(chunks[:4]):
        enriched = {
            "text": chunk["text"][:80] + "...",
            "metadata": {
                **document,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "char_count": chunk["char_count"],
            }
        }
        print(f"  Chunk {i+1}:")
        print(f"    Text: {enriched['text']}")
        print(f"    Metadata: {enriched['metadata']}")
        print()

    print("Metadata enables source attribution in RAG answers:")
    print('  "According to page 42 of ml_textbook.pdf (chunk 7/24)..."')


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("TEXT CHUNKING STRATEGIES")
    print("=" * 70)
    print("Breaking documents into retrievable pieces.\n")

    compare_strategies()
    show_chunk_size_impact()
    show_overlap_effect()
    show_metadata()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. Chunking breaks documents into pieces for embedding and retrieval.
2. Fixed-size is simple but may split sentences.
3. Sentence/paragraph-based respects natural boundaries.
4. Recursive splitting adapts to document structure (best general choice).
5. Overlap prevents information loss at chunk boundaries.
6. Chunk size: 256-512 tokens is a good starting point.
7. Always preserve metadata for source attribution.
""")
