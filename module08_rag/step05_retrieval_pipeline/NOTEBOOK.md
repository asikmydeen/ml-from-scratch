# Step 05: Full Retrieval Pipeline

## Prerequisites
- Understanding of chunking (Step 02), embeddings (Step 03), vector databases (Step 04)
- Familiarity with the RAG concept (Step 01)
- Python experience with numpy and transformers

## The Big Idea

Now we put it all together. A complete RAG pipeline has two phases: the ingestion phase (load documents, chunk them, embed chunks, store in a vector database) and the query phase (embed the query, retrieve relevant chunks, format them into a prompt, generate an answer with an LLM). Each phase has multiple steps, and the quality of the final answer depends on every step working well.

Building this pipeline from scratch (rather than using LangChain or LlamaIndex) teaches you what's actually happening. When things go wrong -- bad retrieval, hallucinated answers, slow response times -- you need to understand each component to debug effectively. Most production RAG issues come from chunking (wrong size), embeddings (wrong model), or prompt templates (not constraining the LLM enough).

The pipeline we build here is a complete, working RAG system that you can adapt for your own documents. It handles PDF/text loading, recursive chunking with metadata, embedding with sentence-transformers, FAISS storage, and prompt-based generation. Understanding this pipeline is the foundation for all the advanced techniques in the next step.

## Key Concepts

### 1. Ingestion Pipeline

```
Documents  ->  Load  ->  Chunk  ->  Embed  ->  Store
 (PDF, txt,    (parse     (split    (vector    (FAISS,
  md, html)    text)      pieces)   per chunk)  ChromaDB)
```

### 2. Query Pipeline

```
Query -> Embed -> Retrieve -> Rerank -> Format -> Generate
         query    top-k      (opt.)    prompt    answer
                  chunks               + context  with LLM
```

### 3. Context Window Management

With limited context (4K-128K tokens), you must fit retrieved chunks efficiently. Strategies: top-k retrieval (take k most relevant), maximum marginal relevance (diverse results), and context compression (summarize before insertion).

### 4. Source Citations

Every RAG answer should cite its sources: which document, which page/section, with what relevance score. This enables users to verify the answer and builds trust.

### 5. LangChain vs LlamaIndex vs Manual

| Framework | Pros | Cons |
|-----------|------|------|
| LangChain | Large ecosystem, many integrations | Complex abstractions, hard to debug |
| LlamaIndex | Data-focused, great for indexing | Opinionated, less flexible |
| Manual | Full control, easy to debug | More code to write |

For learning, manual is best. For production, frameworks save time.

## Code Walkthrough

**Files:** `full_rag_pipeline.py`

Builds a complete RAG pipeline from scratch: load documents, chunk, embed, store in FAISS, retrieve on query, format prompt with context, and generate an answer.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module08_rag/step05_retrieval_pipeline
python full_rag_pipeline.py
```

## Exercises

1. **End-to-end test**: Load a 5-page document, build the full pipeline, and test with 10 questions. Measure answer quality.
2. **Parameter tuning**: Vary chunk_size (200, 500, 1000) and top_k (1, 3, 5, 10). Which combination gives the best answers?
3. **Error analysis**: Find 3 questions where the pipeline gives wrong answers. Diagnose: is it a retrieval problem or a generation problem?

## Key Takeaway

A complete RAG pipeline chains together document loading, chunking, embedding, vector storage, retrieval, and generation. Each component affects the final answer quality. Building it from scratch gives you the understanding needed to debug production issues and optimize performance. The key insight: most RAG failures are retrieval failures, not generation failures.
