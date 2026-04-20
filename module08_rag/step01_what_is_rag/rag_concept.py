"""
RAG Concept Demo
=================
Simple demonstration of the RAG idea: ask questions with and without context.
Shows how adding retrieved text to the prompt dramatically improves accuracy.
"""

# ============================================================================
# Part 1: The Hallucination Problem
# ============================================================================

def show_hallucination_problem():
    """Show what happens when an LLM answers without context."""
    print("=" * 70)
    print("PART 1: THE HALLUCINATION PROBLEM")
    print("=" * 70)

    print("""
Language models generate plausible text, not necessarily truthful text.
Without grounding in actual documents, they "hallucinate" -- make things up.

Example questions where a base LLM would likely hallucinate:
""")

    examples = [
        {
            "question": "What was Acme Corp's Q3 2024 revenue?",
            "without_context": "Acme Corp's Q3 2024 revenue was approximately $4.2 billion, representing a 15% increase year-over-year.",
            "problem": "Completely fabricated numbers. The LLM has never seen Acme Corp's financials.",
        },
        {
            "question": "What is the latest version of the FooBar library?",
            "without_context": "The latest version of FooBar is 3.2.1, released in March 2024.",
            "problem": "Made-up version number. The LLM's training data has a cutoff date.",
        },
        {
            "question": "What did the team decide in yesterday's meeting?",
            "without_context": "In yesterday's meeting, the team decided to prioritize the Q4 roadmap and defer the database migration.",
            "problem": "The LLM has no access to your meeting notes. This is pure fabrication.",
        },
    ]

    for i, ex in enumerate(examples, 1):
        print(f"  Example {i}: {ex['question']}")
        print(f"  LLM says: {ex['without_context']}")
        print(f"  Problem:  {ex['problem']}")
        print()

    print("The LLM sounds confident and coherent, but the content is WRONG.")
    print("This is why RAG is essential for factual applications.\n")


# ============================================================================
# Part 2: A Knowledge Base (Documents)
# ============================================================================

# Simulated knowledge base -- in real RAG, these come from your document store
KNOWLEDGE_BASE = {
    "doc_001": {
        "title": "Photosynthesis Overview",
        "content": (
            "Photosynthesis is the process by which green plants, algae, and "
            "some bacteria convert light energy, usually from the sun, into "
            "chemical energy stored in glucose. The process occurs primarily "
            "in the chloroplasts of plant cells, using chlorophyll pigments. "
            "The basic equation is: 6CO2 + 6H2O + light energy -> C6H12O6 + 6O2. "
            "Photosynthesis has two main stages: the light-dependent reactions "
            "(which occur in the thylakoid membranes) and the Calvin cycle "
            "(which occurs in the stroma). Plants absorb red and blue light "
            "most effectively, which is why they appear green."
        ),
    },
    "doc_002": {
        "title": "The Water Cycle",
        "content": (
            "The water cycle, also known as the hydrological cycle, describes "
            "the continuous movement of water on, above, and below the surface "
            "of the Earth. The main processes are: evaporation (water from "
            "oceans and lakes turns into vapor), condensation (water vapor "
            "forms clouds), precipitation (rain, snow, sleet), and collection "
            "(water flows into rivers, lakes, and oceans). Approximately 97% "
            "of Earth's water is in the oceans. Only about 3% is freshwater, "
            "and of that, about 69% is locked in glaciers and ice caps."
        ),
    },
    "doc_003": {
        "title": "Python Programming Basics",
        "content": (
            "Python is a high-level, interpreted programming language created "
            "by Guido van Rossum and first released in 1991. Python emphasizes "
            "code readability with its use of significant whitespace. It "
            "supports multiple programming paradigms including procedural, "
            "object-oriented, and functional programming. Python's standard "
            "library is extensive, often described as 'batteries included.' "
            "Popular uses include web development (Django, Flask), data science "
            "(pandas, NumPy), machine learning (PyTorch, TensorFlow), and "
            "automation scripting."
        ),
    },
    "doc_004": {
        "title": "Mars Exploration",
        "content": (
            "Mars is the fourth planet from the Sun and the second-smallest "
            "planet in the Solar System. NASA's Perseverance rover landed on "
            "Mars on February 18, 2021, in Jezero Crater. Its primary mission "
            "is to search for signs of ancient microbial life and collect rock "
            "samples for future return to Earth. The rover carries the Ingenuity "
            "helicopter, which became the first powered aircraft to fly on "
            "another planet on April 19, 2021. Mars has a thin atmosphere "
            "composed mostly of carbon dioxide (95.3%)."
        ),
    },
    "doc_005": {
        "title": "Company Meeting Notes - Q3 Planning",
        "content": (
            "Meeting Date: October 15, 2024. Attendees: Sarah (PM), John (Eng), "
            "Lisa (Design). Key decisions: 1) Launch the new dashboard feature "
            "by November 30. 2) Hire two additional backend engineers. "
            "3) Migrate the database from PostgreSQL to CockroachDB by Q1 2025. "
            "4) Q3 revenue was $3.7M, up 12% year-over-year. Budget for Q4: "
            "$1.2M for engineering, $400K for marketing. Action items: John to "
            "create technical spec by Oct 22, Lisa to deliver mockups by Oct 25."
        ),
    },
}


def show_knowledge_base():
    """Display the knowledge base."""
    print("=" * 70)
    print("PART 2: THE KNOWLEDGE BASE")
    print("=" * 70)

    print(f"\nOur knowledge base has {len(KNOWLEDGE_BASE)} documents:\n")
    for doc_id, doc in KNOWLEDGE_BASE.items():
        print(f"  [{doc_id}] {doc['title']}")
        print(f"    Preview: {doc['content'][:80]}...")
        print()


# ============================================================================
# Part 3: Manual RAG -- Retrieval + Augmentation
# ============================================================================

def simple_keyword_search(query, knowledge_base, top_k=2):
    """
    Very simple keyword-based retrieval.
    In real RAG, you'd use vector similarity search (covered in later steps).
    """
    query_words = set(query.lower().split())
    scores = []

    for doc_id, doc in knowledge_base.items():
        doc_words = set(doc["content"].lower().split())
        # Simple overlap score
        overlap = len(query_words & doc_words)
        scores.append((doc_id, overlap, doc))

    scores.sort(key=lambda x: x[1], reverse=True)
    return [(doc_id, doc) for doc_id, _, doc in scores[:top_k]]


def build_rag_prompt(question, retrieved_docs, instruction=None):
    """
    Build the augmented prompt with retrieved context.

    This is the core of RAG: combining the question with relevant context.
    """
    if instruction is None:
        instruction = (
            "Use the following context to answer the question. "
            "Base your answer ONLY on the provided context. "
            "If the answer is not in the context, say 'I don't have "
            "information about that in my available documents.'"
        )

    context_text = ""
    for i, (doc_id, doc) in enumerate(retrieved_docs, 1):
        context_text += f"\n[Source {i}: {doc['title']}]\n{doc['content']}\n"

    prompt = f"""{instruction}

Context:
{context_text}

Question: {question}

Answer:"""

    return prompt


def demonstrate_rag():
    """Show RAG in action with different questions."""
    print("\n" + "=" * 70)
    print("PART 3: RAG IN ACTION")
    print("=" * 70)

    questions = [
        {
            "question": "What was Q3 revenue?",
            "expected_doc": "doc_005",
            "without_rag": "Q3 revenue was approximately $4.2 billion. [HALLUCINATED]",
            "with_rag_answer": (
                "According to the Q3 Planning meeting notes, Q3 revenue was "
                "$3.7M, up 12% year-over-year."
            ),
        },
        {
            "question": "How does photosynthesis work?",
            "expected_doc": "doc_001",
            "without_rag": "Photosynthesis converts sunlight to energy. [VAGUE, INCOMPLETE]",
            "with_rag_answer": (
                "Photosynthesis is the process where green plants convert light "
                "energy into chemical energy (glucose) using chlorophyll in "
                "chloroplasts. The equation is 6CO2 + 6H2O + light -> C6H12O6 + 6O2. "
                "It has two stages: light-dependent reactions in thylakoid membranes "
                "and the Calvin cycle in the stroma."
            ),
        },
        {
            "question": "When did Perseverance land on Mars?",
            "expected_doc": "doc_004",
            "without_rag": "Perseverance landed on Mars in early 2021. [VAGUE]",
            "with_rag_answer": (
                "NASA's Perseverance rover landed on Mars on February 18, 2021, "
                "in Jezero Crater. Its mission is to search for signs of ancient "
                "microbial life."
            ),
        },
        {
            "question": "What is the meaning of life?",
            "expected_doc": None,
            "without_rag": "The meaning of life is 42, according to... [HALLUCINATED]",
            "with_rag_answer": (
                "I don't have information about that in my available documents. "
                "The knowledge base covers photosynthesis, the water cycle, "
                "Python programming, Mars exploration, and company meeting notes."
            ),
        },
    ]

    for i, q in enumerate(questions, 1):
        print(f"\n--- Question {i}: {q['question']} ---")

        # Retrieve
        retrieved = simple_keyword_search(q["question"], KNOWLEDGE_BASE, top_k=2)

        print(f"\n  Retrieved documents:")
        for doc_id, doc in retrieved:
            print(f"    [{doc_id}] {doc['title']}")

        # Build RAG prompt
        rag_prompt = build_rag_prompt(q["question"], retrieved)

        print(f"\n  WITHOUT RAG (hallucination risk):")
        print(f"    {q['without_rag']}")

        print(f"\n  WITH RAG (grounded in context):")
        print(f"    {q['with_rag_answer']}")

        # Show prompt structure
        if i == 1:  # Show full prompt for first example
            print(f"\n  [Full RAG prompt for this question:]")
            for line in rag_prompt.split('\n'):
                print(f"    {line}")


# ============================================================================
# Part 4: Prompt Template Variations
# ============================================================================

def show_prompt_templates():
    """Show different RAG prompt templates."""
    print("\n" + "=" * 70)
    print("PART 4: RAG PROMPT TEMPLATES")
    print("=" * 70)

    question = "What is the Q4 budget?"
    doc = KNOWLEDGE_BASE["doc_005"]
    context = doc["content"]

    templates = [
        {
            "name": "Simple",
            "template": f"Context: {context}\n\nQuestion: {question}\nAnswer:",
        },
        {
            "name": "With instructions",
            "template": (
                f"Answer the question based ONLY on the following context. "
                f"If unsure, say 'I don't know.'\n\n"
                f"Context: {context}\n\n"
                f"Question: {question}\nAnswer:"
            ),
        },
        {
            "name": "With citation requirement",
            "template": (
                f"Using the context below, answer the question. "
                f"Include the source reference in your answer.\n\n"
                f"[Source: {doc['title']}]\n{context}\n\n"
                f"Question: {question}\n"
                f"Answer (cite your source):"
            ),
        },
        {
            "name": "Chain-of-thought RAG",
            "template": (
                f"Context: {context}\n\n"
                f"Question: {question}\n\n"
                f"Think step by step:\n"
                f"1. What relevant information is in the context?\n"
                f"2. Does it answer the question?\n"
                f"3. What is the answer?\n\n"
                f"Answer:"
            ),
        },
    ]

    for t in templates:
        print(f"\n--- {t['name']} Template ---")
        # Show first 200 chars
        display = t["template"][:200]
        if len(t["template"]) > 200:
            display += "..."
        print(f"  {display}")

    print("\nThe template affects how faithfully the model uses the context.")
    print("Templates with explicit instructions ('ONLY', 'cite source')")
    print("tend to reduce hallucination and improve traceability.")


# ============================================================================
# Part 5: Context Quality Matters
# ============================================================================

def show_context_quality():
    """Demonstrate how context quality affects answer quality."""
    print("\n" + "=" * 70)
    print("PART 5: CONTEXT QUALITY AFFECTS ANSWER QUALITY")
    print("=" * 70)

    question = "When did Perseverance land on Mars?"

    scenarios = [
        {
            "name": "Perfect context (relevant document)",
            "context": KNOWLEDGE_BASE["doc_004"]["content"],
            "answer_quality": "EXCELLENT: Feb 18, 2021 in Jezero Crater (precise, correct)",
        },
        {
            "name": "Partially relevant context",
            "context": (
                "Mars is a rocky planet with a thin atmosphere. Several missions "
                "have explored Mars over the decades."
            ),
            "answer_quality": "POOR: Model might guess or hallucinate a date",
        },
        {
            "name": "Irrelevant context",
            "context": KNOWLEDGE_BASE["doc_002"]["content"],  # Water cycle
            "answer_quality": "BAD: Model should say 'not in context' but might hallucinate",
        },
        {
            "name": "No context (no RAG)",
            "context": None,
            "answer_quality": "RISKY: Model relies on training data, may be wrong/vague",
        },
    ]

    for scenario in scenarios:
        print(f"\n  Scenario: {scenario['name']}")
        if scenario["context"]:
            print(f"  Context preview: {scenario['context'][:80]}...")
        else:
            print(f"  Context: [none provided]")
        print(f"  Expected answer quality: {scenario['answer_quality']}")

    print("\nTakeaway: RAG is only as good as the retrieval step.")
    print("Bad retrieval -> bad context -> bad answers (garbage in, garbage out).")


# ============================================================================
# Part 6: RAG with a Real Model (Optional)
# ============================================================================

def try_real_rag():
    """Attempt RAG with a real language model."""
    print("\n" + "=" * 70)
    print("PART 6: RAG WITH A REAL MODEL")
    print("=" * 70)

    try:
        from transformers import pipeline
        import torch

        print("\nLoading a small model for RAG demonstration...")
        print("(This uses the model's context understanding, not internet access)\n")

        # Try a small model for QA
        qa_pipeline = pipeline(
            "question-answering",
            model="distilbert-base-cased-distilled-squad",
            device=0 if torch.cuda.is_available() else -1,
        )

        # Test with our knowledge base
        test_cases = [
            {
                "question": "What is Q3 revenue?",
                "context": KNOWLEDGE_BASE["doc_005"]["content"],
            },
            {
                "question": "When did Perseverance land?",
                "context": KNOWLEDGE_BASE["doc_004"]["content"],
            },
            {
                "question": "Who created Python?",
                "context": KNOWLEDGE_BASE["doc_003"]["content"],
            },
        ]

        for tc in test_cases:
            result = qa_pipeline(question=tc["question"], context=tc["context"])
            print(f"  Q: {tc['question']}")
            print(f"  A: {result['answer']} (confidence: {result['score']:.3f})")
            print()

        print("The model extracts answers directly from the provided context.")
        print("This is RAG in action -- the model never hallucinates because")
        print("it can only extract from what it's given.")

    except ImportError:
        print("\nTransformers not installed. Install with: pip install transformers")
        print("The conceptual demo above covers the same ideas.")
    except Exception as e:
        print(f"\nCould not load model: {e}")
        print("The conceptual demo above covers the same ideas.")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("RAG (RETRIEVAL AUGMENTED GENERATION) CONCEPT DEMO")
    print("=" * 70)
    print("How adding retrieved context eliminates hallucination.\n")

    show_hallucination_problem()
    show_knowledge_base()
    demonstrate_rag()
    show_prompt_templates()
    show_context_quality()
    try_real_rag()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
1. LLMs hallucinate when they lack factual context.
2. RAG = Retrieve relevant docs + Augment prompt + Generate answer.
3. The prompt template instructs the model to use ONLY the provided context.
4. Context quality is critical: bad retrieval = bad answers.
5. RAG is cheaper and more maintainable than fine-tuning for factual QA.
6. Next steps: better chunking, embeddings, and vector search for retrieval.
""")
