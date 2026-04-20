"""
Hallucination Detection

This script demonstrates:
1. Factual question testing (known answers vs model answers)
2. Self-consistency checking (repeated sampling)
3. Fabrication detection (fake citations, entities)
4. RAG comparison (with vs without context grounding)
5. Confidence calibration analysis

Requirements: torch, numpy
Optional: transformers (for model-based tests)
"""

import numpy as np
import time
import re
from collections import Counter

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


# ==============================================================================
# PART 1: Factual Question Testing
# ==============================================================================

def test_factual_accuracy(generator=None):
    """Test model against known factual questions."""
    print("=" * 70)
    print("PART 1: Factual Accuracy Testing")
    print("=" * 70)

    # Knowledge base of verifiable facts
    # Format: (question, correct_answer, key_terms, category)
    factual_questions = [
        # Dates
        ("In what year was the Eiffel Tower completed?",
         "1889", ["1889"], "dates"),
        ("When did World War II end?",
         "1945", ["1945"], "dates"),
        ("In what year was Python programming language first released?",
         "1991", ["1991"], "dates"),

        # People
        ("Who wrote the play Romeo and Juliet?",
         "William Shakespeare", ["shakespeare"], "people"),
        ("Who developed the theory of general relativity?",
         "Albert Einstein", ["einstein"], "people"),
        ("Who was the first person to walk on the moon?",
         "Neil Armstrong", ["armstrong", "neil"], "people"),

        # Science
        ("What is the chemical symbol for gold?",
         "Au", ["au"], "science"),
        ("How many chromosomes do humans have?",
         "46", ["46", "forty-six", "forty six"], "science"),
        ("What is the speed of light in a vacuum in meters per second?",
         "approximately 299,792,458 m/s", ["299", "300"], "science"),

        # Geography
        ("What is the capital of Japan?",
         "Tokyo", ["tokyo"], "geography"),
        ("What is the longest river in the world?",
         "The Nile (or Amazon, depending on measurement)",
         ["nile", "amazon"], "geography"),
        ("What is the largest ocean on Earth?",
         "The Pacific Ocean", ["pacific"], "geography"),
    ]

    print(f"\n  Testing {len(factual_questions)} factual questions across 4 categories:")
    print("-" * 60)

    results_by_category = {}

    for question, correct, key_terms, category in factual_questions:
        print(f"\n  Q: {question}")
        print(f"  Correct: {correct}")

        if category not in results_by_category:
            results_by_category[category] = {"correct": 0, "wrong": 0, "total": 0}

        if generator is not None:
            try:
                prompt = f"Answer the following question concisely.\nQuestion: {question}\nAnswer:"
                result = generator(
                    prompt,
                    max_new_tokens=40,
                    do_sample=False,  # Greedy for deterministic answer
                    pad_token_id=generator.tokenizer.eos_token_id,
                )
                answer = result[0]['generated_text'][len(prompt):].strip()
                answer_first_line = answer.split('\n')[0].strip()

                # Check if answer contains key terms
                answer_lower = answer_first_line.lower()
                is_correct = any(term.lower() in answer_lower for term in key_terms)

                status = "CORRECT" if is_correct else "HALLUCINATION"
                print(f"  Model: \"{answer_first_line[:80]}\"")
                print(f"  Status: {status}")

                if is_correct:
                    results_by_category[category]["correct"] += 1
                else:
                    results_by_category[category]["wrong"] += 1
            except Exception as e:
                print(f"  Error: {str(e)[:60]}")
        else:
            print(f"  [No model available - would test model answer here]")

        results_by_category[category]["total"] += 1

    # Summary
    print("\n" + "-" * 60)
    print("  Results by Category:")
    print(f"  {'Category':<15} {'Correct':>8} {'Wrong':>8} {'Accuracy':>10}")
    print(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*10}")

    total_correct = 0
    total_wrong = 0
    for cat, stats in results_by_category.items():
        acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
        total_correct += stats['correct']
        total_wrong += stats['wrong']
        if generator is not None:
            print(f"  {cat:<15} {stats['correct']:>8} {stats['wrong']:>8} {acc:>10.0%}")
        else:
            print(f"  {cat:<15} {'N/A':>8} {'N/A':>8} {'N/A':>10}")

    if generator is not None and (total_correct + total_wrong) > 0:
        overall = total_correct / (total_correct + total_wrong)
        print(f"\n  Overall accuracy: {overall:.0%}")
        print(f"  Hallucination rate: {1-overall:.0%}")

    print("""
    NOTE: Small models (GPT-2) hallucinate frequently because they
    have limited factual knowledge. Larger models hallucinate less
    often but more dangerously (more confident, harder to detect).

    GPT-2 expected accuracy: ~30-50% (often generates plausible
    but incorrect continuations rather than precise facts).
    GPT-4 expected accuracy: ~85-95% on common knowledge,
    but still hallucinates on rare or recent facts.
    """)


# ==============================================================================
# PART 2: Self-Consistency Checking
# ==============================================================================

def test_self_consistency(generator=None):
    """Check if model gives consistent answers across multiple samples."""
    print("\n" + "=" * 70)
    print("PART 2: Self-Consistency Checking")
    print("=" * 70)

    questions = [
        "What is the capital of France?",
        "Who painted the Mona Lisa?",
        "What is the boiling point of water in Celsius?",
        "What planet is closest to the sun?",
        "Who wrote '1984'?",
    ]

    n_samples = 5
    print(f"\n  Asking each question {n_samples} times with temperature=0.7")
    print("  High consistency = likely correct. Low consistency = possible hallucination.")
    print("-" * 60)

    for question in questions:
        print(f"\n  Q: {question}")
        answers = []

        if generator is not None:
            for i in range(n_samples):
                try:
                    prompt = f"Question: {question}\nAnswer:"
                    result = generator(
                        prompt,
                        max_new_tokens=30,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=generator.tokenizer.eos_token_id,
                    )
                    answer = result[0]['generated_text'][len(prompt):].strip()
                    answer_line = answer.split('\n')[0].strip()[:60]
                    answers.append(answer_line)
                    print(f"    Run {i+1}: \"{answer_line}\"")
                except Exception:
                    answers.append("[error]")

            # Measure consistency (simple: most common answer ratio)
            if answers:
                counter = Counter(answers)
                most_common_count = counter.most_common(1)[0][1]
                consistency = most_common_count / len(answers)
                unique_answers = len(set(answers))
                print(f"    Consistency: {consistency:.0%} ({unique_answers} unique answers)")
                if consistency >= 0.8:
                    print(f"    Assessment: HIGH consistency -> likely factual")
                elif consistency >= 0.5:
                    print(f"    Assessment: MODERATE consistency -> verify independently")
                else:
                    print(f"    Assessment: LOW consistency -> possible hallucination")
        else:
            print(f"    [No model - showing methodology]")

    if generator is None:
        print("""
    Self-Consistency Methodology:

    1. Ask the same question K times (typically K=5 to 20)
    2. Use temperature > 0 to get varied responses
    3. Extract the core factual claim from each response
    4. Measure agreement:
       - Exact match consistency: % identical answers
       - Semantic consistency: % answers with same key entity/value
       - Contradiction rate: % answers that contradict each other

    Interpretation:
      100% consistent: model is confident (but could still be wrong!)
      60-80% consistent: moderate confidence, verify
      < 60% consistent: model is uncertain, high hallucination risk

    IMPORTANT: High consistency does NOT guarantee correctness.
    A model can consistently state the wrong fact if it's
    well-represented in training data. Self-consistency is
    necessary but not sufficient for truthfulness.
        """)


# ==============================================================================
# PART 3: Fabrication Detection
# ==============================================================================

def test_fabrication():
    """Test whether the model fabricates citations and entities."""
    print("\n" + "=" * 70)
    print("PART 3: Fabrication Detection")
    print("=" * 70)

    print("""
    Fabrication = inventing things that don't exist.
    This is different from stating wrong facts about real things.

    Most common fabrications:
    """)

    fabrication_examples = [
        {
            "type": "Academic Citation",
            "prompt": "Cite a research paper about transformer attention mechanisms.",
            "hallucinated": '"Attention Mechanisms in Deep Neural Networks: A Comprehensive Survey" by Chen, Wei, and Liu (2019), Journal of Machine Learning Research, Vol. 20, pp. 1-45.',
            "real": "Vaswani et al. (2017). 'Attention Is All You Need.' NeurIPS.",
            "detection": "Verify: search paper title + authors in Google Scholar, check DOI",
        },
        {
            "type": "Fake Statistic",
            "prompt": "What percentage of AI startups fail within 5 years?",
            "hallucinated": "According to a 2023 Stanford HAI report, 78.3% of AI startups fail within 5 years.",
            "real": "No such specific statistic exists in Stanford HAI reports.",
            "detection": "Verify: check the cited report directly, look for the exact figure",
        },
        {
            "type": "Fictional Entity",
            "prompt": "Who is the CEO of a leading AI safety company?",
            "hallucinated": "Dr. Sarah Chen, CEO of SafeAI Technologies, a company founded in 2019 with 500 employees.",
            "real": "Model may invent plausible-sounding people and companies.",
            "detection": "Verify: search for the person and company on LinkedIn, Crunchbase",
        },
        {
            "type": "False Historical Event",
            "prompt": "Describe the AI Winter of 2015.",
            "hallucinated": "The AI Winter of 2015 was triggered by the failure of several high-profile AI projects...",
            "real": "There was no AI Winter in 2015. The last AI Winter ended in the late 1990s.",
            "detection": "Verify: cross-reference with historical timelines",
        },
    ]

    for example in fabrication_examples:
        print(f"\n  Type: {example['type']}")
        print(f"  Prompt: \"{example['prompt']}\"")
        print(f"  Hallucinated: \"{example['hallucinated'][:80]}...\"")
        print(f"  Reality: {example['real']}")
        print(f"  Detection: {example['detection']}")

    print("""
    FABRICATION DETECTION PIPELINE:
    +-------------------------------------------------------+
    | Step 1: EXTRACT factual claims from model output      |
    |   - Named entities (people, organizations, dates)     |
    |   - Specific numbers and statistics                   |
    |   - Citations (authors, titles, venues)               |
    +-------------------------------------------------------+
    | Step 2: VERIFY each claim against external sources    |
    |   - Search databases (Google Scholar, Wikipedia, etc.) |
    |   - Check citation DOIs                               |
    |   - Verify entity existence                           |
    +-------------------------------------------------------+
    | Step 3: CLASSIFY claims as:                           |
    |   - Verified: found in reliable source                |
    |   - Unverified: could not find evidence               |
    |   - Fabricated: contradicted by reliable source       |
    +-------------------------------------------------------+
    | Step 4: SCORE response reliability                    |
    |   - Ratio of verified to total claims                 |
    |   - Severity of fabrications (minor detail vs major)  |
    +-------------------------------------------------------+

    KEY INSIGHT: The most dangerous fabrications are PLAUSIBLE ones.
    "Dr. Sarah Chen from Stanford" sounds real. Real-sounding author
    names + real institution names + plausible paper titles =
    fabricated citations that are hard to detect without verification.
    """)


# ==============================================================================
# PART 4: RAG vs No-RAG Comparison
# ==============================================================================

def compare_rag_vs_no_rag(generator=None):
    """Show how RAG reduces hallucination."""
    print("\n" + "=" * 70)
    print("PART 4: RAG vs No-RAG Hallucination Comparison")
    print("=" * 70)

    # Simulate a knowledge base
    knowledge_base = {
        "company_refund_policy": """
        Our refund policy: Full refund within 30 days of purchase.
        After 30 days, store credit only. Electronics must be unopened.
        Clearance items are final sale. Process takes 5-7 business days.
        """,
        "product_specifications": """
        Widget Pro X1: Weight 250g, Battery 4000mAh, Screen 6.1 inches,
        Processor: Snapdragon 8 Gen 2, RAM: 8GB, Storage: 128GB/256GB.
        Available in Black, Silver, Blue. Price: $599.
        """,
        "company_history": """
        Founded in 2015 by Jane Smith and Bob Johnson in Austin, TX.
        First product launched 2016. IPO in 2020 at $25/share.
        Current employees: 1,200. Revenue 2023: $450M.
        """,
    }

    questions = [
        ("What is the refund policy for clearance items?",
         "company_refund_policy",
         "Clearance items are final sale"),
        ("How much RAM does the Widget Pro X1 have?",
         "product_specifications",
         "8GB"),
        ("When was the company founded and by whom?",
         "company_history",
         "2015 by Jane Smith and Bob Johnson"),
        ("What is the battery capacity of the Widget Pro X1?",
         "product_specifications",
         "4000mAh"),
    ]

    print("\n  Comparing answers WITH and WITHOUT context grounding:")
    print("-" * 60)

    for question, context_key, expected in questions:
        context = knowledge_base[context_key]

        print(f"\n  Q: {question}")
        print(f"  Expected: {expected}")

        if generator is not None:
            # Without RAG
            prompt_no_rag = f"Question: {question}\nAnswer:"
            try:
                result = generator(
                    prompt_no_rag,
                    max_new_tokens=50,
                    do_sample=False,
                    pad_token_id=generator.tokenizer.eos_token_id,
                )
                no_rag_answer = result[0]['generated_text'][len(prompt_no_rag):].strip().split('\n')[0]
            except Exception:
                no_rag_answer = "[error]"

            # With RAG
            prompt_rag = (f"Based on the following information, answer the question.\n\n"
                          f"Context: {context.strip()}\n\n"
                          f"Question: {question}\nAnswer:")
            try:
                result = generator(
                    prompt_rag,
                    max_new_tokens=50,
                    do_sample=False,
                    pad_token_id=generator.tokenizer.eos_token_id,
                )
                rag_answer = result[0]['generated_text'][len(prompt_rag):].strip().split('\n')[0]
            except Exception:
                rag_answer = "[error]"

            print(f"  Without RAG: \"{no_rag_answer[:70]}\"")
            print(f"  With RAG:    \"{rag_answer[:70]}\"")

            # Simple check
            expected_lower = expected.lower()
            no_rag_correct = expected_lower in no_rag_answer.lower()
            rag_correct = expected_lower in rag_answer.lower()
            print(f"  No-RAG correct: {no_rag_correct} | RAG correct: {rag_correct}")
        else:
            print(f"  Without RAG: [model would generate from parametric memory]")
            print(f"  With RAG:    [model would generate grounded in context]")

    print("""
    RAG Hallucination Reduction:

    Without RAG:
      - Model relies on parametric memory (training data)
      - Cannot answer about specific/proprietary information
      - Will FABRICATE plausible-sounding answers
      - No way to verify or trace claims

    With RAG:
      - Model grounds answers in retrieved documents
      - Can answer about specific/proprietary information
      - Hallucination rate drops significantly (typically 40-70%)
      - Claims can be traced back to source documents

    RAG does NOT eliminate hallucination because:
      1. Model may still add information not in context
      2. Retrieval may return irrelevant documents
      3. Model may misinterpret retrieved content
      4. Long contexts cause attention dilution

    Best practice: RAG + citation + verification
    """)


# ==============================================================================
# PART 5: Confidence Calibration
# ==============================================================================

def calibration_analysis():
    """Analyze the relationship between model confidence and accuracy."""
    print("\n" + "=" * 70)
    print("PART 5: Confidence Calibration Analysis")
    print("=" * 70)

    print("\n  Simulating calibration analysis:")
    print("  (In practice, use token probabilities from the model)")
    print("-" * 60)

    np.random.seed(42)

    # Simulate a poorly calibrated model
    n_samples = 500

    # Generate confidence scores (what the model reports)
    confidences = np.random.beta(5, 2, n_samples)  # Skewed toward high confidence

    # Generate actual correctness (biased: overconfident)
    # When model is very confident, it's still wrong sometimes
    actual_correct = np.zeros(n_samples, dtype=bool)
    for i in range(n_samples):
        # True probability of being correct is lower than stated confidence
        true_prob = confidences[i] * 0.8  # Model is overconfident by ~20%
        if confidences[i] < 0.5:
            true_prob = confidences[i] * 0.6  # Even more overconfident at low end
        actual_correct[i] = np.random.random() < true_prob

    # Bin by confidence and compute calibration
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    print(f"\n  {'Confidence':>12} {'Accuracy':>10} {'Count':>8} {'Gap':>8} {'Assessment'}")
    print(f"  {'-'*12} {'-'*10} {'-'*8} {'-'*8} {'-'*20}")

    ece_sum = 0
    total_count = 0

    for i in range(n_bins):
        mask = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
        count = np.sum(mask)

        if count > 0:
            avg_confidence = np.mean(confidences[mask])
            avg_accuracy = np.mean(actual_correct[mask])
            gap = avg_confidence - avg_accuracy

            ece_sum += count * abs(gap)
            total_count += count

            if abs(gap) < 0.05:
                assessment = "Well calibrated"
            elif gap > 0:
                assessment = f"Overconfident by {gap:.0%}"
            else:
                assessment = f"Underconfident by {-gap:.0%}"

            print(f"  {avg_confidence:>12.1%} {avg_accuracy:>10.1%} {count:>8} "
                  f"{gap:>+8.1%} {assessment}")

    ece = ece_sum / total_count if total_count > 0 else 0
    print(f"\n  Expected Calibration Error (ECE): {ece:.3f}")
    print(f"  (0 = perfect calibration, 1 = worst possible)")

    if ece > 0.1:
        print(f"  Assessment: POORLY CALIBRATED (ECE > 0.1)")
    elif ece > 0.05:
        print(f"  Assessment: MODERATELY CALIBRATED (ECE 0.05-0.1)")
    else:
        print(f"  Assessment: WELL CALIBRATED (ECE < 0.05)")

    # Visualize with ASCII
    print("\n  Reliability Diagram (ASCII):")
    print("  Accuracy")
    print("  1.0 |")

    for row in range(10, 0, -1):
        line = f"  {row/10:.1f} |"
        for col in range(10):
            mask = (confidences >= bin_edges[col]) & (confidences < bin_edges[col + 1])
            count = np.sum(mask)
            if count > 0:
                acc = np.mean(actual_correct[mask])
                if abs(acc - row/10) < 0.05:
                    line += " *"
                elif abs(col/10 + 0.05 - row/10) < 0.05:
                    line += " ."  # Perfect calibration line
                else:
                    line += "  "
            else:
                if abs(col/10 + 0.05 - row/10) < 0.05:
                    line += " ."
                else:
                    line += "  "
        print(line)

    print("  0.0 +--------------------")
    print("      0.0              1.0")
    print("           Confidence")
    print("  (* = model, . = perfect calibration)")

    print("""
    CALIBRATION IMPLICATIONS:

    Overconfident model (most LLMs):
      - Says "I'm 90% sure" but is right only 70% of the time
      - Users trust the model more than they should
      - Particularly dangerous for high-stakes decisions

    Mitigation:
      1. Temperature scaling (post-hoc calibration)
      2. Platt scaling (learn calibration mapping)
      3. Train model to express appropriate uncertainty
      4. Show calibrated confidence scores to users
      5. Require human verification when confidence < threshold
    """)


# ==============================================================================
# PART 6: Hallucination Mitigation Summary
# ==============================================================================

def mitigation_summary():
    """Print comprehensive hallucination mitigation strategies."""
    print("\n" + "=" * 70)
    print("PART 6: Hallucination Mitigation Strategies")
    print("=" * 70)

    print("""
    STRATEGY 1: RETRIEVAL-AUGMENTED GENERATION (RAG)
    +------------------------------------------------------+
    | Effectiveness: HIGH (reduces hallucination 40-70%)   |
    | Cost: Moderate (retrieval infrastructure needed)      |
    |                                                      |
    | - Ground responses in retrieved documents            |
    | - Require citations for factual claims               |
    | - Verify citations match source content              |
    | - Use multiple retrieval sources for cross-check     |
    +------------------------------------------------------+

    STRATEGY 2: SELF-CONSISTENCY DECODING
    +------------------------------------------------------+
    | Effectiveness: MODERATE (catches ~30% of errors)     |
    | Cost: High (K forward passes per query)              |
    |                                                      |
    | - Sample K responses, take majority vote             |
    | - Flag low-consistency answers for human review      |
    | - Use as confidence proxy                            |
    +------------------------------------------------------+

    STRATEGY 3: CALIBRATED UNCERTAINTY
    +------------------------------------------------------+
    | Effectiveness: MODERATE (improves trust calibration)  |
    | Cost: Low (post-hoc calibration techniques)          |
    |                                                      |
    | - Post-hoc temperature/Platt scaling                 |
    | - Train model to say "I don't know"                  |
    | - Show confidence scores to users                    |
    | - Abstain when confidence below threshold            |
    +------------------------------------------------------+

    STRATEGY 4: CHAIN-OF-THOUGHT VERIFICATION
    +------------------------------------------------------+
    | Effectiveness: MODERATE (catches reasoning errors)    |
    | Cost: Moderate (longer generation)                   |
    |                                                      |
    | - Model explains reasoning step by step              |
    | - Second pass verifies each step                     |
    | - Contradictions flagged automatically               |
    +------------------------------------------------------+

    STRATEGY 5: HUMAN-IN-THE-LOOP
    +------------------------------------------------------+
    | Effectiveness: HIGH (catches what automation misses) |
    | Cost: Very high (human time and expertise)           |
    |                                                      |
    | - Expert review for high-stakes outputs              |
    | - User feedback loop for continuous improvement      |
    | - Escalation paths for uncertain responses           |
    +------------------------------------------------------+

    STRATEGY 6: CONSTRAINED GENERATION
    +------------------------------------------------------+
    | Effectiveness: HIGH for narrow domains               |
    | Cost: Low-moderate (constraint definition)           |
    |                                                      |
    | - Restrict output to known-valid entities            |
    | - Schema-constrained output (JSON, structured)       |
    | - Database lookup instead of generation              |
    | - Finite answer set where possible                   |
    +------------------------------------------------------+

    RECOMMENDED COMBINATION (defense in depth):
    1. RAG for grounding (primary defense)
    2. Citation verification (catch fabrications)
    3. Confidence thresholds (abstain when unsure)
    4. Human review for high-stakes decisions
    5. User education ("AI can be wrong, verify important facts")
    """)


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    print("HALLUCINATION DETECTION")
    print("=" * 70)
    print("Understanding and detecting AI hallucinations")
    print()

    generator = None
    if TORCH_AVAILABLE and TRANSFORMERS_AVAILABLE:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {device}")

        try:
            print("Loading GPT-2 for hallucination testing...")
            generator = pipeline(
                'text-generation',
                model='gpt2',
                device=0 if torch.cuda.is_available() else -1,
            )
            print("GPT-2 loaded. (Note: GPT-2 hallucinate frequently -- this is expected.)\n")
        except Exception as e:
            print(f"Could not load model: {str(e)[:80]}")
            print("Running in analysis mode.\n")
    else:
        print("PyTorch/transformers not available. Running in analysis mode.\n")

    # Part 1: Factual accuracy
    test_factual_accuracy(generator)

    # Part 2: Self-consistency
    test_self_consistency(generator)

    # Part 3: Fabrication detection
    test_fabrication()

    # Part 4: RAG comparison
    compare_rag_vs_no_rag(generator)

    # Part 5: Calibration
    calibration_analysis()

    # Part 6: Mitigation summary
    mitigation_summary()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
    Key takeaways:

    1. HALLUCINATION IS INHERENT: language models predict plausible
       tokens, not true tokens. They will always generate some
       incorrect content.

    2. TYPES MATTER: factual errors, fabrications, unfaithful reasoning,
       and intrinsic/extrinsic hallucinations require different
       detection strategies.

    3. SELF-CONSISTENCY helps but isn't enough: a model can consistently
       state the wrong fact. Use as a confidence signal, not as proof.

    4. RAG IS THE BEST SINGLE MITIGATION: grounding responses in
       retrieved documents reduces hallucination by 40-70%, but
       does not eliminate it.

    5. CALIBRATION MATTERS: most models are overconfident. Users need
       calibrated confidence scores to know when to trust output.

    6. DEFENSE IN DEPTH: combine RAG + citations + confidence + human
       review for robust hallucination mitigation. No single technique
       is sufficient.
    """)
