# Step 01: What Is RAG?

## Prerequisites
- Understanding of language models and text generation (Modules 01-02)
- Basic knowledge of how LLMs process prompts
- Familiarity with the concept of context windows

## The Big Idea

Language models have a fundamental problem: they make things up. Ask a model about recent events, niche topics, or your private documents, and it will confidently generate plausible-sounding but incorrect information. This is called "hallucination," and it's one of the biggest barriers to deploying LLMs in production.

RAG (Retrieval Augmented Generation) solves this by giving the model relevant documents alongside the question. Instead of relying on memorized knowledge, the model reads the retrieved context and generates an answer based on what it finds. Think of it as giving someone an open-book exam instead of a closed-book exam -- the answers are grounded in actual sources.

The RAG pipeline has three steps: (1) Retrieve relevant documents from a knowledge base, (2) Augment the prompt with the retrieved context, (3) Generate an answer using the augmented prompt. This simple pattern is behind most production LLM applications -- from customer support chatbots to enterprise search to coding assistants.

## Key Concepts

### 1. The Hallucination Problem

```
WITHOUT RAG (closed-book):
  User: "What was our Q3 revenue?"
  LLM:  "Your Q3 revenue was $4.2M" (made up!)

WITH RAG (open-book):
  User: "What was our Q3 revenue?"
  Retrieved: [Q3 report: "Revenue: $3.7M, up 12% YoY"]
  LLM:  "According to the Q3 report, revenue was $3.7M,
         representing a 12% year-over-year increase."
```

Hallucination happens because LLMs are trained to generate plausible text, not truthful text. They have no mechanism to say "I don't know" -- they just produce the most likely continuation.

### 2. The RAG Pipeline

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Query     │ ──> │  Retrieve   │ ──> │  Augment    │
│  "What is   │     │  relevant   │     │  prompt with│
│   X?"       │     │  documents  │     │  context    │
└─────────────┘     └──────┬──────┘     └──────┬──────┘
                           │                    │
                    ┌──────┴──────┐     ┌──────┴──────┐
                    │  Knowledge  │     │  Generate   │
                    │    Base     │     │  answer     │
                    │ (documents, │     │  with LLM   │
                    │  vectors)   │     │             │
                    └─────────────┘     └─────────────┘
```

### 3. RAG vs Fine-Tuning

| Aspect | RAG | Fine-Tuning |
|--------|-----|-------------|
| Knowledge update | Change documents (minutes) | Retrain model (hours/days) |
| Cost | Retrieval infrastructure | GPU compute for training |
| Source attribution | Easy (know which docs were used) | Impossible (baked into weights) |
| Factual accuracy | High (grounded in sources) | Moderate (can still hallucinate) |
| Domain adaptation | Add domain documents | Train on domain data |
| Private data | Documents stay in your infra | Data goes through training |
| When to use | Factual QA, search, docs | Style, format, behavior changes |

### 4. RAG Benefits

1. **Up-to-date knowledge**: Add new documents anytime, no retraining
2. **Source attribution**: Every answer can cite its sources
3. **Cost effective**: Cheaper than fine-tuning for factual knowledge
4. **Data privacy**: Documents stay in your infrastructure
5. **Reduced hallucination**: Answers grounded in real documents
6. **Domain expertise**: Works with any domain's documents

### 5. RAG Limitations

| Limitation | Description |
|------------|-------------|
| Retrieval quality | If wrong documents are retrieved, the answer will be wrong |
| Context window | Can only fit limited context (4K-128K tokens) |
| Latency | Retrieval adds latency to each request |
| Complexity | More components to build and maintain |
| Not reasoning | RAG helps with facts, not with reasoning ability |

### 6. The RAG Prompt Template

```
Use the following context to answer the question.
If the answer is not in the context, say "I don't know."

Context:
{retrieved_document_1}
{retrieved_document_2}
{retrieved_document_3}

Question: {user_question}

Answer:
```

The key instruction: "If the answer is not in the context, say I don't know." This reduces hallucination by giving the model explicit permission to decline.

### 7. Where RAG Is Used

- **Customer support**: Answer questions from support documentation
- **Enterprise search**: Find information across company documents
- **Legal research**: Search case law and regulations
- **Medical QA**: Answer questions from medical literature
- **Code assistants**: Search documentation and code examples
- **Personal assistants**: Query your own notes, emails, documents

## Code Walkthrough

**Files:** `rag_concept.py`

This script demonstrates the core RAG concept:
1. Shows what happens when you ask a question WITHOUT context (hallucination)
2. Shows what happens WITH relevant context (accurate answer)
3. Implements a manual "RAG" with hardcoded documents
4. Demonstrates the prompt template pattern
5. Shows how context quality affects answer quality

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module08_rag/step01_what_is_rag
python rag_concept.py
```

## Exercises

1. **Manual RAG**: Take 3 paragraphs from a Wikipedia article. Ask 5 questions about it. For each, compare answers with and without the paragraphs as context.

2. **Context selection**: Given 10 paragraphs and a question, manually select the 3 most relevant. How does your selection affect answer quality?

3. **Prompt engineering**: Try 3 different RAG prompt templates. Which produces the most faithful answers? Which reduces hallucination best?

4. **RAG vs fine-tuning analysis**: List 5 real-world use cases. For each, decide whether RAG or fine-tuning is more appropriate and why.

## Key Takeaway

RAG solves the hallucination problem by providing relevant documents as context when generating answers. The pipeline is simple -- retrieve documents, augment the prompt, generate -- but the impact is transformative. RAG enables LLMs to work with up-to-date, private, and domain-specific information without retraining. Most production LLM applications use some form of RAG, making it the single most important pattern for deploying language models in the real world.
