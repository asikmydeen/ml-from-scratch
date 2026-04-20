# Step 06: Advanced RAG Techniques

## Prerequisites
- Complete understanding of the basic RAG pipeline (Steps 01-05)
- Familiarity with embeddings and vector search
- Understanding of how LLMs process context

## The Big Idea

Naive RAG (embed query, retrieve top-k, generate) works well for simple cases but fails on complex queries. The query might be vague, the most relevant documents might not match the query's vocabulary, or the top-k chunks might all say the same thing. Advanced RAG techniques address these failures at different stages of the pipeline.

Query expansion rephrases the question to improve retrieval coverage. HyDE (Hypothetical Document Embedding) generates a hypothetical answer first and uses that for retrieval. Cross-encoder reranking uses a more powerful model to re-score the initial retrieval results. Together, these techniques can dramatically improve RAG quality with relatively simple implementations.

These aren't exotic research techniques -- they're standard tools in production RAG systems. Most enterprise RAG deployments use at least reranking, and many use query expansion. Understanding these techniques lets you build RAG systems that handle the hard cases where naive RAG falls short.

## Key Concepts

### 1. Query Expansion

Rewrite the original query into multiple variations to improve retrieval coverage:

```
Original: "How to fix a flat tire?"
Expanded: [
  "How to fix a flat tire?",
  "Steps to change a punctured tire",
  "Tire repair process",
  "Flat tire replacement procedure"
]
```

Retrieve results for all variations, merge and deduplicate.

### 2. HyDE (Hypothetical Document Embedding)

Instead of embedding the question, generate a hypothetical answer and embed that:

```
Query: "What causes rain?"
HyDE: "Rain is caused by the water cycle. Water evaporates from
       oceans and lakes, rises into the atmosphere, condenses
       into clouds, and falls as precipitation..."
```

The hypothetical answer is closer in embedding space to the actual documents than the short question is.

### 3. Cross-Encoder Reranking

Initial retrieval (bi-encoder) is fast but approximate. Reranking with a cross-encoder is slower but more accurate:

```
Step 1: Retrieve top-20 with bi-encoder (fast, O(1) per doc)
Step 2: Rerank top-20 with cross-encoder (slower, but pairwise)
Step 3: Return top-5 after reranking

Bi-encoder:    query -> [emb]  doc -> [emb]  similarity(emb_q, emb_d)
Cross-encoder: [query + doc] -> relevance_score  (jointly processed)
```

### 4. Multi-Step Retrieval

Break complex queries into sub-queries:

```
"Compare Python and Rust for web development"
  -> Sub-query 1: "Python web development frameworks advantages"
  -> Sub-query 2: "Rust web development frameworks advantages"
  -> Combine results
```

### 5. Parent-Child Chunking

Small chunks for precise retrieval, but return the larger parent chunk for context:

```
Parent chunk (1000 tokens): Full section
  ├── Child chunk 1 (200 tokens): Paragraph 1
  ├── Child chunk 2 (200 tokens): Paragraph 2  <-- matched
  └── Child chunk 3 (200 tokens): Paragraph 3

Retrieved: child chunk 2
Returned to LLM: parent chunk (full section for context)
```

### 6. Self-RAG

The model decides when to retrieve and when it already knows the answer:

```
Query: "What is 2+2?"      -> No retrieval needed (common knowledge)
Query: "Our Q3 revenue?"   -> Retrieval needed (specific fact)
```

### 7. Graph RAG

Combine vector search with knowledge graph traversal:

```
Query: "Who founded the company that made PyTorch?"
  1. Vector search finds: "PyTorch was created by Meta AI"
  2. Graph traversal: Meta AI -> founded by -> Mark Zuckerberg
  3. Answer: Mark Zuckerberg (through Facebook/Meta)
```

## Code Walkthrough

**Files:** `advanced_rag_techniques.py`

Implements 3 advanced techniques: (1) query expansion, (2) HyDE, (3) cross-encoder reranking. Compares retrieval quality against naive RAG.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module08_rag/step06_advanced_rag
python advanced_rag_techniques.py
```

## Exercises

1. **Query expansion quality**: For 5 queries, write 3 expansions each. Compare retrieval results with and without expansion.
2. **HyDE vs direct**: Compare retrieval scores for HyDE vs direct query embedding on 10 questions.
3. **Reranking impact**: Retrieve top-20, rerank to top-5. How often does reranking change the #1 result?

## Key Takeaway

Advanced RAG techniques address the failure modes of naive RAG. Query expansion improves recall by diversifying the search. HyDE bridges the vocabulary gap between questions and documents. Cross-encoder reranking improves precision by jointly scoring query-document pairs. These techniques are complementary -- production systems often combine all three for best results.
