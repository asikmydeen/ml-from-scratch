# Step 07: RAG Evaluation (RAGAS)

## Prerequisites
- Complete understanding of the RAG pipeline (Steps 01-06)
- Familiarity with classification metrics (precision, recall)
- Understanding of how LLMs generate responses from context

## The Big Idea

Building a RAG system is only half the battle -- you need to measure whether it actually works. RAG evaluation is uniquely challenging because there are two potential failure points: the retrieval might return wrong documents, OR the generation might hallucinate despite having good context. You need metrics that evaluate both independently.

The RAGAS framework (Retrieval Augmented Generation Assessment) provides a systematic approach. It measures four key dimensions: faithfulness (is the answer grounded in the context?), answer relevance (does the answer address the question?), context precision (are the retrieved documents relevant?), and context recall (did we retrieve all the relevant information?). Together, these metrics tell you exactly where your RAG pipeline is failing.

Building an evaluation dataset is essential. You need questions with known correct answers and the specific documents that contain those answers. This lets you measure retrieval quality (did we find the right documents?) and generation quality (did we produce the right answer from those documents?) independently. Without evaluation, you're flying blind.

## Key Concepts

### 1. RAG Failure Modes

| Failure Mode | Symptom | Root Cause |
|-------------|---------|------------|
| Wrong retrieval | Answer is about wrong topic | Bad embeddings or chunking |
| Incomplete retrieval | Answer misses key details | Chunk too large, top-k too small |
| Hallucination | Answer contradicts context | Weak LLM or bad prompt template |
| Irrelevant answer | Answer ignores the question | Poor prompt engineering |
| Stale information | Answer is outdated | Documents not updated |

### 2. Retrieval Metrics

| Metric | What It Measures | Formula |
|--------|-----------------|---------|
| **Precision@k** | Fraction of top-k that are relevant | relevant_in_top_k / k |
| **Recall@k** | Fraction of all relevant docs in top-k | relevant_in_top_k / total_relevant |
| **MRR** | Rank of first relevant result | 1 / rank_of_first_relevant |
| **NDCG** | Quality of ranking order | Considers position-weighted relevance |

### 3. Generation Metrics

| Metric | What It Measures |
|--------|-----------------|
| **Faithfulness** | Is every claim in the answer supported by the context? |
| **Answer Relevance** | Does the answer address the question asked? |
| **Correctness** | Does the answer match the ground truth? |

### 4. RAGAS Framework

RAGAS evaluates four dimensions:

```
                    Retrieval Quality          Generation Quality
                    ┌─────────────────┐       ┌─────────────────┐
                    │ Context          │       │ Faithfulness     │
                    │ Precision        │       │ (grounded in     │
                    │ (relevant docs?) │       │  context?)       │
                    ├─────────────────┤       ├─────────────────┤
                    │ Context          │       │ Answer           │
                    │ Recall           │       │ Relevance        │
                    │ (all docs found?)│       │ (answers the Q?) │
                    └─────────────────┘       └─────────────────┘
```

### 5. Building Evaluation Datasets

```json
{
  "question": "What is the boiling point of water?",
  "ground_truth_answer": "100 degrees Celsius at standard pressure",
  "ground_truth_contexts": ["doc_id_42"],
  "retrieved_contexts": ["doc_id_42", "doc_id_17", "doc_id_3"],
  "generated_answer": "Water boils at 100C at standard atmospheric pressure."
}
```

### 6. LLM-as-Judge

For metrics like faithfulness, use an LLM to evaluate:

```
Given the context: [retrieved text]
And the answer: [generated answer]
Are all claims in the answer supported by the context?
Rate faithfulness from 0 to 1.
```

### 7. Common Failure Patterns

| Pattern | Diagnosis | Fix |
|---------|-----------|-----|
| High context precision, low faithfulness | LLM ignoring context | Better prompt template |
| Low context precision, high faithfulness | Wrong docs but honest about it | Better embeddings/chunking |
| Low everything | Fundamental pipeline issue | Check each component separately |

## Code Walkthrough

**Files:** `rag_evaluation.py`

Builds an evaluation pipeline: creates test questions with ground truth, runs RAG, measures faithfulness and relevance scores, identifies failure cases.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module08_rag/step07_evaluation_ragas
python rag_evaluation.py
```

## Exercises

1. **Build an eval set**: Create 10 question-answer pairs with ground truth documents. Run your RAG pipeline and compute precision@3 and recall@3.
2. **Faithfulness audit**: For 5 RAG answers, manually check each claim against the retrieved context. Score faithfulness 0-1.
3. **Error analysis**: Find the 3 worst-performing questions in your eval set. Diagnose whether the problem is retrieval or generation.
4. **A/B test**: Compare two RAG configurations (different chunk sizes, different models) on the same eval set. Which performs better?

## Key Takeaway

RAG evaluation requires measuring both retrieval quality (are we finding the right documents?) and generation quality (are we producing faithful answers?). The RAGAS framework provides systematic metrics for both dimensions. Building evaluation datasets and running regular evaluations is essential for maintaining RAG quality. Most failures come from retrieval, so diagnose retrieval metrics first before tuning generation.
