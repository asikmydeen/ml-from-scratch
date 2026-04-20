# Step 02: Text Chunking

## Prerequisites
- Understanding of RAG pipeline (Step 01)
- Basic understanding of text embeddings (conceptual)
- Familiarity with string operations in Python

## The Big Idea

Documents are often too long to embed as a single unit or to fit in a model's context window. A 50-page PDF might contain thousands of sentences, but only 2-3 are relevant to a given question. Chunking is the process of breaking documents into smaller, meaningful pieces that can be individually embedded and retrieved.

The choice of chunking strategy dramatically affects RAG quality. Chunks that are too small lose context ("Paris" without "capital of France"). Chunks that are too large dilute relevance (a whole chapter when you need one paragraph). The art of chunking is finding the right balance -- each chunk should be self-contained enough to be useful on its own, but small enough to be precisely relevant.

There are several chunking strategies, each with tradeoffs. Fixed-size chunking is simple but may split sentences. Sentence-based chunking respects sentence boundaries but may produce very uneven chunks. Semantic chunking uses embedding similarity to find natural break points. The best choice depends on your document type, embedding model, and use case.

## Key Concepts

### 1. Why Chunking Matters

```
Document (5000 words)
     │
     │  TOO BIG to embed as one unit
     │  TOO BIG for context window
     │  TOO VAGUE for precise retrieval
     │
     ▼
┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐
│Chunk1│ │Chunk2│ │Chunk3│ │Chunk4│ │Chunk5│
│200w  │ │200w  │ │200w  │ │200w  │ │200w  │
└──────┘ └──────┘ └──────┘ └──────┘ └──────┘
  ↓         ↓         ↓         ↓         ↓
[embed]  [embed]  [embed]  [embed]  [embed]
                     ↑
                     │
              This chunk is most
              relevant to query
```

### 2. Chunk Size Tradeoffs

| Chunk Size | Pros | Cons |
|------------|------|------|
| Small (100-200 tokens) | Precise retrieval, specific answers | Loses context, may split concepts |
| Medium (256-512 tokens) | Good balance of precision and context | Standard choice for most use cases |
| Large (512-1024 tokens) | Full context preserved | Diluted relevance, fewer chunks fit in context |

### 3. Chunking Strategies

| Strategy | How It Works | Best For |
|----------|-------------|----------|
| **Fixed-size** | Split every N characters/tokens | Simple, predictable chunk sizes |
| **Sentence-based** | Split on sentence boundaries | Natural language documents |
| **Paragraph-based** | Split on paragraph boundaries | Well-structured documents |
| **Recursive** | Try large separators first, then smaller | General purpose (LangChain default) |
| **Semantic** | Split where embedding similarity drops | Finding natural topic boundaries |

### 4. Overlap

Overlap means adjacent chunks share some text at their boundaries:

```
Without overlap:
  [Chunk 1: "The cat sat on"]  [Chunk 2: "the mat. It was"]
  Information about "the mat" is split between chunks.

With overlap (50 chars):
  [Chunk 1: "The cat sat on the mat."]
  [Chunk 2: "on the mat. It was happy."]
  Both chunks contain "the mat" -- retrieval for either works.
```

Typical overlap: 10-20% of chunk size. Too much overlap wastes storage and can confuse embeddings. Too little overlap risks losing context at boundaries.

### 5. Recursive Character Text Splitter

The most popular chunking strategy (LangChain's default):

```
Try splitting by:  \n\n  (paragraphs)
  Still too big? →  \n   (lines)
  Still too big? →  .    (sentences)
  Still too big? →  " "  (words)
  Still too big? →  ""   (characters)
```

This preserves the most meaningful boundaries possible while ensuring chunks stay under the size limit.

### 6. Metadata Preservation

Each chunk should retain metadata about its source:

```json
{
    "text": "The capital of France is Paris...",
    "metadata": {
        "source": "geography_textbook.pdf",
        "page": 42,
        "chapter": "European Capitals",
        "chunk_index": 7,
        "total_chunks": 24
    }
}
```

This enables source attribution in RAG answers: "According to page 42 of the geography textbook..."

### 7. Document Loaders

Before chunking, documents must be loaded and parsed:

| Format | Loader | Notes |
|--------|--------|-------|
| PDF | PyPDF2, pdfplumber | May lose formatting |
| HTML | BeautifulSoup | Strip tags, keep structure |
| Markdown | Custom parser | Preserve headers as metadata |
| Word (.docx) | python-docx | Tables may need special handling |
| CSV/JSON | pandas, json | Structured data, different chunking strategy |

## Code Walkthrough

**Files:** `chunking_strategies.py`

This script implements 4 chunking strategies from scratch:
1. Fixed-size chunking (by character count)
2. Sentence-based chunking
3. Paragraph-based chunking
4. Recursive character text splitting
5. Compares chunk quality on a sample document

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module08_rag/step02_text_chunking
python chunking_strategies.py
```

## Exercises

1. **Chunk size experiment**: Take a long Wikipedia article and chunk it at sizes 100, 256, 512, and 1024 characters. For 5 questions about the article, which size retrieves the most relevant chunks?

2. **Overlap tuning**: Try overlap values of 0%, 10%, 20%, and 50%. How does overlap affect the number of chunks and retrieval quality?

3. **Custom splitter**: Implement a Markdown-aware chunker that splits on headers (# ## ###) and preserves header hierarchy as metadata.

4. **Semantic chunking**: Using sentence-transformers (Module 09), embed each sentence in a document and split where cosine similarity between adjacent sentences drops below a threshold.

## Key Takeaway

Chunking is the foundation of RAG quality. The right chunking strategy ensures that each chunk is self-contained, appropriately sized, and retains its context. Fixed-size chunking is simple but can split concepts; sentence and paragraph-based chunking respects natural boundaries; recursive splitting adapts to document structure. Always include overlap to prevent information loss at chunk boundaries, and preserve metadata for source attribution.
