"""
Module 10, Step 01: Prompt Engineering Basics and Patterns
==========================================================

This script demonstrates 8+ distinct prompt patterns using a local model.
For each pattern, we send the same underlying question framed differently
and observe how prompt structure dramatically changes output quality.

The core insight: the same model produces very different results depending
on how you ask. Prompt engineering is about making your intent explicit.

Requirements: transformers, torch, accelerate
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import time
import textwrap

# ─────────────────────────────────────────────────────────────────────
# Setup: Load a small local model
# We use a small model so this runs on any GPU. Larger models show
# even more dramatic differences between prompt patterns.
# ─────────────────────────────────────────────────────────────────────

MODEL_NAME = "microsoft/Phi-3.5-mini-instruct"
print(f"Loading model: {MODEL_NAME}")
print("(This may take a minute on first run as it downloads the model)")
start = time.time()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

# Create a text generation pipeline for convenience
generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=300,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    return_full_text=False,
)

print(f"Model loaded in {time.time() - start:.1f}s")
print("=" * 70)


def generate(messages, max_tokens=300):
    """Generate a response from a list of chat messages."""
    result = generator(messages, max_new_tokens=max_tokens)
    return result[0]["generated_text"].strip()


def print_section(title, prompt_desc, messages, response):
    """Pretty-print a prompt pattern demonstration."""
    print(f"\n{'=' * 70}")
    print(f"PATTERN: {title}")
    print(f"{'=' * 70}")
    print(f"\nPrompt approach: {prompt_desc}")
    print(f"\nMessages sent to model:")
    for msg in messages:
        role = msg["role"].upper()
        content = msg["content"]
        # Indent the content for readability
        wrapped = textwrap.fill(content, width=60, initial_indent="  ", subsequent_indent="  ")
        print(f"  [{role}]")
        print(wrapped)
    print(f"\n--- MODEL RESPONSE ---")
    print(textwrap.fill(response, width=70))
    print(f"--- END RESPONSE ---\n")


# ─────────────────────────────────────────────────────────────────────
# The base question we'll ask in different ways:
# "What causes a Python program to be slow?"
#
# Watch how each pattern changes the response quality and format.
# ─────────────────────────────────────────────────────────────────────

BASE_TOPIC = "What causes a Python program to be slow?"

# ─────────────────────────────────────────────────────────────────────
# Pattern 1: BARE / NAIVE PROMPT (the baseline)
# Just ask the question with no structure. This is how beginners prompt.
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("PATTERN 1: BARE / NAIVE PROMPT (baseline)")
print("=" * 70)
print("\nThe simplest possible prompt — just the raw question.")
print("This is our baseline to compare against structured patterns.")

messages_bare = [
    {"role": "user", "content": BASE_TOPIC}
]

response_bare = generate(messages_bare)
print_section(
    "1. BARE PROMPT",
    "Just the raw question, no structure at all",
    messages_bare,
    response_bare
)

# ─────────────────────────────────────────────────────────────────────
# Pattern 2: DIRECT INSTRUCTION
# Tell the model exactly what to do with imperative verbs.
# ─────────────────────────────────────────────────────────────────────

messages_direct = [
    {"role": "user", "content": (
        "List the top 5 causes of slow Python programs. "
        "For each cause, provide a one-sentence explanation and "
        "a one-line code example showing the problem."
    )}
]

response_direct = generate(messages_direct)
print_section(
    "2. DIRECT INSTRUCTION",
    "Imperative verbs + specific scope (top 5) + format (explanation + code)",
    messages_direct,
    response_direct
)

# ─────────────────────────────────────────────────────────────────────
# Pattern 3: ROLE ASSIGNMENT
# Assign a persona to shape expertise level and tone.
# ─────────────────────────────────────────────────────────────────────

messages_role = [
    {"role": "system", "content": (
        "You are a senior Python performance engineer with 15 years of "
        "experience optimizing production systems at scale. You speak "
        "precisely and always reference specific tools and techniques."
    )},
    {"role": "user", "content": (
        "What are the most common causes of slow Python programs, "
        "and how do you diagnose each one?"
    )}
]

response_role = generate(messages_role, max_tokens=400)
print_section(
    "3. ROLE ASSIGNMENT",
    "Persona = senior performance engineer. Expect technical depth.",
    messages_role,
    response_role
)

# ─────────────────────────────────────────────────────────────────────
# Pattern 4: STRUCTURED OUTPUT
# Specify the exact format you want the response in.
# ─────────────────────────────────────────────────────────────────────

messages_structured = [
    {"role": "user", "content": (
        "Analyze the common causes of slow Python programs.\n\n"
        "Return your response as a JSON array where each element has:\n"
        '- "cause": short name of the cause\n'
        '- "severity": "high", "medium", or "low"\n'
        '- "fix": one-sentence fix\n'
        '- "tool": the profiling tool to diagnose it\n\n'
        "Include exactly 5 causes. Return ONLY valid JSON, no other text."
    )}
]

response_structured = generate(messages_structured, max_tokens=400)
print_section(
    "4. STRUCTURED OUTPUT",
    "Exact JSON schema specified. Note: small models may not produce perfect JSON.",
    messages_structured,
    response_structured
)

# ─────────────────────────────────────────────────────────────────────
# Pattern 5: STEP-BY-STEP DECOMPOSITION
# Break the task into explicit numbered steps.
# ─────────────────────────────────────────────────────────────────────

messages_steps = [
    {"role": "user", "content": (
        "I have a Python program that takes 30 seconds to process 1000 records. "
        "Help me diagnose and fix the performance issue.\n\n"
        "Follow these steps:\n"
        "1. List the 3 most likely causes for this kind of slowness\n"
        "2. For each cause, show how to profile/measure it\n"
        "3. For each cause, show the fix with before/after code\n"
        "4. Explain how to verify the fix worked"
    )}
]

response_steps = generate(messages_steps, max_tokens=500)
print_section(
    "5. STEP-BY-STEP DECOMPOSITION",
    "Explicit numbered steps force a structured, thorough response.",
    messages_steps,
    response_steps
)

# ─────────────────────────────────────────────────────────────────────
# Pattern 6: CONSTRAINED GENERATION
# Tell the model what NOT to do and set boundaries.
# ─────────────────────────────────────────────────────────────────────

messages_constrained = [
    {"role": "user", "content": (
        "Explain why Python programs can be slow.\n\n"
        "Constraints:\n"
        "- Use exactly 3 bullet points\n"
        "- Each bullet must be under 20 words\n"
        "- Do NOT mention the GIL\n"
        "- Do NOT suggest switching to another language\n"
        "- Focus only on things a developer can fix in their code"
    )}
]

response_constrained = generate(messages_constrained)
print_section(
    "6. CONSTRAINED GENERATION",
    "Explicit constraints: length, count, exclusions, focus area.",
    messages_constrained,
    response_constrained
)

# ─────────────────────────────────────────────────────────────────────
# Pattern 7: EXAMPLE-BASED (Few-Shot Preview)
# Show the model what you want via examples.
# ─────────────────────────────────────────────────────────────────────

messages_examples = [
    {"role": "user", "content": (
        "I need performance analysis in a specific format. Here are examples:\n\n"
        "Issue: Using `+` for string concatenation in a loop\n"
        "Impact: O(n^2) memory allocation — each concatenation creates a new string\n"
        "Fix: Use `''.join(parts)` or `io.StringIO`\n"
        "Speedup: 10-100x for large strings\n\n"
        "Issue: Reading a file line-by-line with `.readlines()` into a list\n"
        "Impact: Loads entire file into memory at once\n"
        "Fix: Iterate directly with `for line in file:`\n"
        "Speedup: 2-5x, plus much lower memory usage\n\n"
        "Now analyze 3 more common Python performance issues in the same format."
    )}
]

response_examples = generate(messages_examples, max_tokens=400)
print_section(
    "7. EXAMPLE-BASED (Few-Shot)",
    "Two examples set the format, model continues the pattern.",
    messages_examples,
    response_examples
)

# ─────────────────────────────────────────────────────────────────────
# Pattern 8: COMPARATIVE ANALYSIS
# Ask the model to compare and contrast.
# ─────────────────────────────────────────────────────────────────────

messages_comparative = [
    {"role": "user", "content": (
        "Compare these three approaches to fixing slow Python code:\n\n"
        "A) Algorithmic optimization (better data structures/algorithms)\n"
        "B) Caching/memoization\n"
        "C) Parallelism (multiprocessing/threading)\n\n"
        "For each, give:\n"
        "- When to use it\n"
        "- When NOT to use it\n"
        "- Typical speedup range\n"
        "- One concrete example"
    )}
]

response_comparative = generate(messages_comparative, max_tokens=500)
print_section(
    "8. COMPARATIVE ANALYSIS",
    "Forces structured comparison rather than listing facts.",
    messages_comparative,
    response_comparative
)

# ─────────────────────────────────────────────────────────────────────
# Pattern 9: NEGATIVE PROMPTING (What NOT to do)
# Show bad examples and ask to avoid them.
# ─────────────────────────────────────────────────────────────────────

messages_negative = [
    {"role": "user", "content": (
        "Explain Python performance optimization.\n\n"
        "BAD response (do NOT do this):\n"
        "- Vague advice like 'optimize your code'\n"
        "- Suggesting rewriting in C without explanation\n"
        "- Generic platitudes about profiling\n\n"
        "GOOD response (do this instead):\n"
        "- Specific, actionable code changes\n"
        "- Before/after examples with measurable impact\n"
        "- Focus on the 3 highest-impact changes\n\n"
        "Give me a GOOD response."
    )}
]

response_negative = generate(messages_negative, max_tokens=400)
print_section(
    "9. NEGATIVE PROMPTING",
    "Show bad vs good examples — model avoids the bad patterns.",
    messages_negative,
    response_negative
)

# ─────────────────────────────────────────────────────────────────────
# Summary: Compare response lengths and structures
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("SUMMARY: How Different Patterns Changed the Response")
print("=" * 70)

results = [
    ("1. Bare/Naive", response_bare),
    ("2. Direct Instruction", response_direct),
    ("3. Role Assignment", response_role),
    ("4. Structured Output", response_structured),
    ("5. Step-by-Step", response_steps),
    ("6. Constrained", response_constrained),
    ("7. Example-Based", response_examples),
    ("8. Comparative", response_comparative),
    ("9. Negative Prompting", response_negative),
]

print(f"\n{'Pattern':<25} {'Words':>6} {'Lines':>6} {'Has Code':>10} {'Has JSON':>10}")
print("-" * 65)

for name, resp in results:
    words = len(resp.split())
    lines = len(resp.strip().split("\n"))
    has_code = "Yes" if "```" in resp or "def " in resp or "import " in resp else "No"
    has_json = "Yes" if "{" in resp and "}" in resp else "No"
    print(f"{name:<25} {words:>6} {lines:>6} {has_code:>10} {has_json:>10}")

print(f"""
KEY TAKEAWAYS:
==============
1. BARE prompts give unpredictable, often rambling responses
2. DIRECT INSTRUCTION focuses the response on exactly what you need
3. ROLE ASSIGNMENT changes expertise level and communication style
4. STRUCTURED OUTPUT gives you parseable, machine-readable responses
5. STEP-BY-STEP forces thorough, organized coverage
6. CONSTRAINTS prevent common failure modes (verbosity, off-topic)
7. EXAMPLES are the most reliable way to set format expectations
8. COMPARATIVE prompts force nuanced analysis rather than lists
9. NEGATIVE prompting helps avoid known failure patterns

The same model, the same topic — 9 very different responses.
This is the power of prompt engineering.

NEXT STEP: In step02, we'll dive deep into few-shot learning —
using examples to guide model behavior with precision.
""")
