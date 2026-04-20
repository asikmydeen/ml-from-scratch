"""
RAG Evaluation Pipeline
========================
Build an evaluation pipeline: create test questions with ground truth,
run RAG, measure faithfulness and relevance scores, identify failures.
"""

import numpy as np
from typing import List, Dict, Tuple, Set
import re

# ============================================================================
# Part 1: Evaluation Dataset
# ============================================================================

# Ground truth evaluation dataset
EVAL_DATASET = [
    {
        "question": "Who created the Python programming language?",
        "ground_truth_answer": "Guido van Rossum",
        "relevant_doc_ids": [0],
    },
    {
        "question": "What year was the transformer architecture introduced?",
        "ground_truth_answer": "2017",
        "relevant_doc_ids": [3],
    },
    {
        "question": "What is transfer learning?",
        "ground_truth_answer": "Reusing a model trained on one task for a different but related task",
        "relevant_doc_ids": [4],
    },
    {
        "question": "What are CNNs used for?",
        "ground_truth_answer": "Image processing and computer vision",
        "relevant_doc_ids": [6],
    },
    {
        "question": "What is the vanishing gradient problem?",
        "ground_truth_answer": "When gradients become very small in deep networks during backpropagation, slowing learning in early layers",
        "relevant_doc_ids": [9],
    },
    {
        "question": "What does BERT stand for and how is it trained?",
        "ground_truth_answer": "Bidirectional Encoder Representations from Transformers, trained on masked language modeling and next sentence prediction",
        "relevant_doc_ids": [5],
    },
    {
        "question": "What is the capital of Mars?",
        "ground_truth_answer": "NOT_ANSWERABLE",
        "relevant_doc_ids": [],
    },
]

DOCUMENTS = [
    "Python was created by Guido van Rossum and first released in 1991. It is a high-level interpreted language known for readability.",
    "Machine learning enables systems to learn from data without explicit programming. Types include supervised, unsupervised, and reinforcement learning.",
    "Neural networks consist of interconnected layers of artificial neurons. Deep learning uses networks with many layers.",
    "The transformer architecture was introduced in the 2017 paper 'Attention Is All You Need'. It uses self-attention to process sequences in parallel.",
    "Transfer learning reuses a pre-trained model for new tasks. This saves computation and requires less labeled data for the target task.",
    "BERT (Bidirectional Encoder Representations from Transformers) learns text representations using masked language modeling and next sentence prediction tasks.",
    "Convolutional neural networks (CNNs) use learned filters to detect spatial patterns. They are the foundation of modern computer vision systems.",
    "Gradient descent optimizes model parameters by computing gradients of the loss function. Popular variants include Adam, SGD, and AdaGrad.",
    "Overfitting happens when a model memorizes training data instead of learning patterns. Regularization and cross-validation help prevent it.",
    "The vanishing gradient problem occurs when gradients shrink exponentially in deep networks, making early layers learn very slowly.",
]


def show_eval_dataset():
    """Display the evaluation dataset."""
    print("=" * 70)
    print("PART 1: EVALUATION DATASET")
    print("=" * 70)

    print(f"\n{len(EVAL_DATASET)} evaluation questions, {len(DOCUMENTS)} documents\n")

    for i, item in enumerate(EVAL_DATASET):
        print(f"  Q{i+1}: {item['question']}")
        print(f"  Expected: {item['ground_truth_answer'][:60]}...")
        print(f"  Relevant docs: {item['relevant_doc_ids']}")
        print()


# ============================================================================
# Part 2: Simulated RAG Pipeline
# ============================================================================

def simple_retrieve(query: str, documents: List[str], top_k: int = 3) -> List[int]:
    """Simple keyword-based retrieval (simulates vector search)."""
    query_words = set(query.lower().split())
    scores = []

    for i, doc in enumerate(documents):
        doc_words = set(doc.lower().split())
        overlap = len(query_words & doc_words)
        scores.append((i, overlap))

    scores.sort(key=lambda x: x[1], reverse=True)
    return [idx for idx, _ in scores[:top_k]]


def simple_generate(question: str, contexts: List[str]) -> str:
    """
    Simulated answer generation from context.
    In production, this would be an LLM call.
    """
    combined_context = " ".join(contexts).lower()
    question_lower = question.lower()

    # Simple extraction-based "generation"
    if "who created" in question_lower or "who" in question_lower:
        for context in contexts:
            if "created by" in context.lower():
                match = re.search(r'created by\s+([\w\s]+?)(?:\s+and|\s+in|\.|,)', context, re.I)
                if match:
                    return match.group(1).strip()

    if "what year" in question_lower or "when" in question_lower:
        for context in contexts:
            years = re.findall(r'\b(19|20)\d{2}\b', context)
            if years:
                return years[0]

    if "what is" in question_lower:
        # Return first sentence of most relevant context
        if contexts:
            first_sentence = contexts[0].split('.')[0]
            return first_sentence

    if "not_answerable" in combined_context or not contexts:
        return "I don't have enough information to answer this question."

    return contexts[0].split('.')[0] if contexts else "I don't know."


def run_rag_pipeline(eval_dataset: List[Dict], documents: List[str]) -> List[Dict]:
    """Run the RAG pipeline on all evaluation questions."""
    results = []

    for item in eval_dataset:
        # Retrieve
        retrieved_ids = simple_retrieve(item["question"], documents, top_k=3)
        retrieved_contexts = [documents[i] for i in retrieved_ids]

        # Generate
        answer = simple_generate(item["question"], retrieved_contexts)

        results.append({
            "question": item["question"],
            "ground_truth": item["ground_truth_answer"],
            "relevant_doc_ids": set(item["relevant_doc_ids"]),
            "retrieved_doc_ids": set(retrieved_ids),
            "retrieved_contexts": retrieved_contexts,
            "generated_answer": answer,
        })

    return results


# ============================================================================
# Part 3: Retrieval Metrics
# ============================================================================

def precision_at_k(retrieved: Set[int], relevant: Set[int], k: int) -> float:
    """Fraction of top-k results that are relevant."""
    if k == 0 or not retrieved:
        return 0.0
    retrieved_list = list(retrieved)[:k]
    relevant_retrieved = len(set(retrieved_list) & relevant)
    return relevant_retrieved / k


def recall_at_k(retrieved: Set[int], relevant: Set[int], k: int) -> float:
    """Fraction of relevant documents found in top-k."""
    if not relevant:
        return 1.0  # No relevant docs = perfect recall (vacuously true)
    retrieved_list = list(retrieved)[:k]
    relevant_retrieved = len(set(retrieved_list) & relevant)
    return relevant_retrieved / len(relevant)


def mrr(retrieved: List[int], relevant: Set[int]) -> float:
    """Mean Reciprocal Rank: 1/rank of first relevant result."""
    for rank, doc_id in enumerate(retrieved, 1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def compute_retrieval_metrics(results: List[Dict]) -> Dict:
    """Compute retrieval metrics across all questions."""
    precisions = []
    recalls = []
    mrrs = []

    for r in results:
        retrieved = r["retrieved_doc_ids"]
        relevant = r["relevant_doc_ids"]
        k = 3

        precisions.append(precision_at_k(retrieved, relevant, k))
        recalls.append(recall_at_k(retrieved, relevant, k))
        mrrs.append(mrr(list(retrieved), relevant))

    return {
        "precision@3": np.mean(precisions),
        "recall@3": np.mean(recalls),
        "mrr": np.mean(mrrs),
        "per_question_precision": precisions,
        "per_question_recall": recalls,
    }


# ============================================================================
# Part 4: Generation Metrics
# ============================================================================

def faithfulness_score(answer: str, contexts: List[str]) -> float:
    """
    Measure if the answer is grounded in the context.
    Simple version: check word overlap between answer and contexts.
    Real version: use LLM to check each claim.
    """
    if not answer or not contexts:
        return 0.0

    answer_words = set(answer.lower().split()) - {"the", "a", "is", "was", "are", "in", "of", "to", "and", "for", "it", "on"}
    context_text = " ".join(contexts).lower()
    context_words = set(context_text.split())

    if not answer_words:
        return 1.0

    grounded_words = answer_words & context_words
    return len(grounded_words) / len(answer_words)


def answer_relevance_score(answer: str, question: str) -> float:
    """
    Measure if the answer addresses the question.
    Simple version: check if answer contains question keywords.
    Real version: use LLM to assess relevance.
    """
    question_words = set(question.lower().split()) - {"what", "who", "how", "when", "where", "why", "is", "the", "a", "does"}
    answer_words = set(answer.lower().split())

    if not question_words:
        return 1.0

    overlap = question_words & answer_words
    return len(overlap) / len(question_words)


def correctness_score(generated: str, ground_truth: str) -> float:
    """
    Check if generated answer matches ground truth.
    Simple: keyword overlap. Real: semantic similarity or LLM judge.
    """
    if ground_truth == "NOT_ANSWERABLE":
        # Check if the model correctly refused to answer
        refusal_phrases = ["don't know", "don't have", "cannot", "no information"]
        for phrase in refusal_phrases:
            if phrase in generated.lower():
                return 1.0
        return 0.0

    gt_words = set(ground_truth.lower().split())
    gen_words = set(generated.lower().split())

    if not gt_words:
        return 1.0

    overlap = gt_words & gen_words
    return len(overlap) / len(gt_words)


def compute_generation_metrics(results: List[Dict]) -> Dict:
    """Compute generation metrics across all questions."""
    faithfulness_scores = []
    relevance_scores = []
    correctness_scores = []

    for r in results:
        faithfulness_scores.append(
            faithfulness_score(r["generated_answer"], r["retrieved_contexts"])
        )
        relevance_scores.append(
            answer_relevance_score(r["generated_answer"], r["question"])
        )
        correctness_scores.append(
            correctness_score(r["generated_answer"], r["ground_truth"])
        )

    return {
        "faithfulness": np.mean(faithfulness_scores),
        "answer_relevance": np.mean(relevance_scores),
        "correctness": np.mean(correctness_scores),
        "per_question_faithfulness": faithfulness_scores,
        "per_question_correctness": correctness_scores,
    }


# ============================================================================
# Part 5: Full Evaluation Report
# ============================================================================

def run_evaluation():
    """Run the full evaluation pipeline."""
    print("\n" + "=" * 70)
    print("PART 2: RUNNING RAG PIPELINE")
    print("=" * 70)

    results = run_rag_pipeline(EVAL_DATASET, DOCUMENTS)

    for i, r in enumerate(results):
        print(f"\n  Q{i+1}: {r['question']}")
        print(f"  Retrieved docs: {r['retrieved_doc_ids']}")
        print(f"  Expected docs:  {r['relevant_doc_ids']}")
        print(f"  Generated: {r['generated_answer'][:60]}...")
        print(f"  Expected:  {r['ground_truth'][:60]}...")

    # Compute metrics
    print("\n" + "=" * 70)
    print("PART 3: RETRIEVAL METRICS")
    print("=" * 70)

    ret_metrics = compute_retrieval_metrics(results)
    print(f"\n  Precision@3:  {ret_metrics['precision@3']:.3f}")
    print(f"  Recall@3:     {ret_metrics['recall@3']:.3f}")
    print(f"  MRR:          {ret_metrics['mrr']:.3f}")

    print("\n  Per-question Precision@3:")
    for i, p in enumerate(ret_metrics['per_question_precision']):
        status = "PASS" if p > 0 else "FAIL"
        print(f"    Q{i+1}: {p:.2f}  [{status}]")

    print("\n" + "=" * 70)
    print("PART 4: GENERATION METRICS")
    print("=" * 70)

    gen_metrics = compute_generation_metrics(results)
    print(f"\n  Faithfulness:      {gen_metrics['faithfulness']:.3f}")
    print(f"  Answer Relevance:  {gen_metrics['answer_relevance']:.3f}")
    print(f"  Correctness:       {gen_metrics['correctness']:.3f}")

    print("\n  Per-question Correctness:")
    for i, c in enumerate(gen_metrics['per_question_correctness']):
        status = "PASS" if c > 0.3 else "FAIL"
        print(f"    Q{i+1}: {c:.2f}  [{status}]  {results[i]['generated_answer'][:40]}...")

    # Error analysis
    print("\n" + "=" * 70)
    print("PART 5: ERROR ANALYSIS")
    print("=" * 70)

    print("\n  Failure cases (correctness < 0.3):")
    failures = []
    for i, c in enumerate(gen_metrics['per_question_correctness']):
        if c < 0.3:
            failures.append(i)
            p = ret_metrics['per_question_precision'][i]
            print(f"\n    Q{i+1}: {results[i]['question']}")
            print(f"    Precision@3: {p:.2f}")
            print(f"    Correctness: {c:.2f}")
            if p < 0.3:
                print(f"    Diagnosis: RETRIEVAL FAILURE (wrong documents)")
            else:
                print(f"    Diagnosis: GENERATION FAILURE (right docs, wrong answer)")

    if not failures:
        print("    No failures detected.")

    # Overall score
    print("\n" + "=" * 70)
    print("PART 6: OVERALL RAG SCORE")
    print("=" * 70)

    overall = (ret_metrics['precision@3'] + ret_metrics['recall@3'] +
               gen_metrics['faithfulness'] + gen_metrics['correctness']) / 4
    print(f"\n  Overall RAG Quality Score: {overall:.3f}")
    print(f"  (Average of precision, recall, faithfulness, correctness)")

    if overall > 0.7:
        print("  Assessment: GOOD -- pipeline is working well")
    elif overall > 0.4:
        print("  Assessment: FAIR -- needs improvement")
    else:
        print("  Assessment: POOR -- significant issues to address")

    return results, ret_metrics, gen_metrics


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("RAG EVALUATION PIPELINE")
    print("=" * 70)
    print("Measuring retrieval and generation quality.\n")

    show_eval_dataset()
    results, ret_metrics, gen_metrics = run_evaluation()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. RAG evaluation measures BOTH retrieval and generation quality.
2. Retrieval metrics: precision@k, recall@k, MRR.
3. Generation metrics: faithfulness, answer relevance, correctness.
4. Error analysis reveals WHERE failures happen (retrieval vs generation).
5. Build evaluation datasets with ground truth for systematic testing.
6. Use LLM-as-judge for complex metrics like faithfulness.
""")
