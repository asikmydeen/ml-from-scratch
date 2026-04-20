# Step 05: Semantic Search Application

## Prerequisites
- Completed Steps 01-04 (Word2Vec, Sentence Embeddings, Similarity Search, Vector Databases)
- Understanding of embedding-based retrieval and ANN search
- Basic Python CLI programming

## Big Idea

This step brings everything together into a **complete, working semantic search application**. We build a CLI tool that indexes a collection of documents, lets users search with natural language queries, and returns ranked results with relevance scores and text snippets. This is the same core technology behind search features in ChatGPT, Notion AI, GitHub Copilot, and every RAG system.

Building an end-to-end application reveals practical challenges that individual components hide: document processing pipelines, query understanding, result presentation, caching, and performance optimization.

## Key Concepts

### 1. Application Architecture

```
                SEMANTIC SEARCH APPLICATION
    +------------------------------------------------+
    |                                                  |
    |  INDEXING PIPELINE          QUERY PIPELINE       |
    |                                                  |
    |  Documents                  User Query           |
    |      |                          |                |
    |      v                          v                |
    |  Preprocessing              Query Processing     |
    |      |                          |                |
    |      v                          v                |
    |  Chunking                   Embed Query          |
    |      |                          |                |
    |      v                          v                |
    |  Embedding                  Vector Search        |
    |      |                          |                |
    |      v                          v                |
    |  Vector Store  <--------->  Rank Results         |
    |                                 |                |
    |                                 v                |
    |                           Format Output          |
    |                                 |                |
    |                                 v                |
    |                           Display Results        |
    +------------------------------------------------+
```

### 2. Document Processing Pipeline

Real documents need cleaning and preparation:

```
Raw Document
    |
    v
Extract Text (PDF, HTML, Markdown -> plain text)
    |
    v
Clean (remove headers, footers, special chars)
    |
    v
Chunk (split into retrievable segments)
    |
    v
Enrich Metadata (source, title, section, page)
    |
    v
Embed (text -> vector)
    |
    v
Index (store in vector database)
```

Chunk quality directly affects search quality. Key decisions:
- Chunk size: 200-500 tokens (smaller = more precise, larger = more context)
- Overlap: 10-20% (prevents information loss at chunk boundaries)
- Boundary respect: split at paragraphs/sentences, not mid-word

### 3. Query Understanding

Transform user queries for better retrieval:

```
Raw query: "how do transformers work"
                |
  +-------------+-------------+
  |             |             |
  v             v             v
Original    Expanded       Corrected
"how do     "transformer   "how do
transformers architecture   transformers
work"       self-attention  work"
            mechanism"
            |             |
            +------+------+
                   |
                   v
            Multiple embeddings
                   |
                   v
            Max-score fusion
```

Simple but effective query improvements:
- **Query expansion**: Add synonyms or related terms
- **Spell correction**: Fix typos before embedding
- **Query classification**: Route different query types to specialized handlers

### 4. Result Ranking and Presentation

Raw similarity scores need post-processing:

```
Raw results:
  1. (0.87) "The transformer architecture uses self-attention..."
  2. (0.85) "Attention mechanisms allow models to focus..."
  3. (0.84) "The transformer architecture uses self-attention..."  <- DUPLICATE!

After deduplication and snippet extraction:
  1. [0.87] transformer_guide.txt, Section 3
     "The transformer architecture uses self-attention mechanisms
      to process input sequences in parallel, unlike RNNs which
      process tokens sequentially..."

  2. [0.85] attention_overview.txt, Section 1
     "Attention mechanisms allow models to focus on the most
      relevant parts of the input when producing each output
      token..."
```

Post-processing steps:
- **Deduplication**: Remove near-duplicate chunks
- **Snippet extraction**: Highlight the most relevant passage within each chunk
- **Source attribution**: Show where each result came from
- **Score normalization**: Convert raw scores to interpretable confidence

### 5. Caching for Performance

Cache embeddings and results to avoid redundant computation:

```
Document Cache:
  document_hash -> embedding (avoid re-embedding unchanged docs)

Query Cache:
  query_text -> (results, timestamp)  (cache recent queries)

Embedding Cache:
  text_chunk -> vector  (avoid re-computing embeddings)

Cache invalidation:
  - Document changes -> re-embed affected chunks
  - TTL expiry -> re-run queries older than N minutes
  - Manual flush -> clear all caches
```

### 6. Evaluation Metrics

Measure search quality:

```
Precision@k: What fraction of top-k results are relevant?
  Example: 3 relevant out of 5 returned -> P@5 = 0.6

Recall@k: What fraction of all relevant docs are in top-k?
  Example: 3 found out of 4 total relevant -> R@4 = 0.75

MRR (Mean Reciprocal Rank): Average of 1/rank of first relevant result
  Example: First relevant at rank 2 -> RR = 0.5

User satisfaction: Click-through rate, dwell time, query reformulation rate
```

### 7. Production Considerations

Moving from prototype to production:

```
Prototype:                    Production:
- In-memory index             - Persistent vector DB
- Single process              - API server with load balancing
- No auth                     - Authentication + authorization
- No monitoring               - Metrics, logging, alerting
- Manual reindex              - Incremental index updates
- No caching                  - Multi-layer caching
- Single model                - A/B testing model versions
```

## Code Walkthrough

The script `semantic_search_app.py` builds a complete semantic search application:

1. **DocumentStore class**: Manages document ingestion, chunking, and embedding
2. **SearchEngine class**: Handles queries, ranking, and result formatting
3. **CLI interface**: Interactive search with formatted results
4. **Built-in document collection**: ML/AI documents for immediate testing
5. **Statistics and diagnostics**: Index stats, search timing, relevance scores

The application works with `sentence-transformers` for real embeddings or falls back to hash-based pseudo-embeddings.

## How to Run

```bash
cd module09_embeddings_and_search/step05_semantic_search_app/
python semantic_search_app.py

# For real semantic search:
pip install sentence-transformers
python semantic_search_app.py
```

## Exercises

1. **Add your own documents**: Modify the document collection to include text from a domain you care about (code documentation, research papers, news articles). How does search quality change?

2. **Query expansion**: Implement automatic query expansion that generates 2-3 paraphrases of each query. Measure if recall improves.

3. **Relevance feedback**: After showing results, let the user mark results as relevant/irrelevant. Use this feedback to re-rank (pseudo-relevance feedback).

4. **Web interface**: Replace the CLI with a simple Flask or Streamlit web interface. Add result highlighting and source links.

5. **Incremental indexing**: Implement add/remove document operations without rebuilding the entire index. Measure the performance difference.

## Key Takeaway

A semantic search application combines document processing, embedding, vector search, and result presentation into a complete system. The quality depends on every stage: chunking strategy, embedding model quality, index configuration, and result post-processing. Start with the simplest version that works (this script), measure quality with real queries, then improve the weakest component.
