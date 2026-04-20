"""
Module 11, Step 04: The ReAct Pattern
======================================

Implement ReAct (Reasoning + Acting) from scratch:
- Model alternates: Thought -> Action -> Observation -> Thought -> ...
- Tools: search, calculate, lookup
- Shows full reasoning traces
- Demonstrates how interleaving reasoning and action improves results

Requirements: transformers, torch
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import re
import time
import math
import ast
import operator

# ─────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────

MODEL_NAME = "microsoft/Phi-3.5-mini-instruct"
print(f"Loading model: {MODEL_NAME}")
start = time.time()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=250,
    do_sample=False,
    return_full_text=False,
)

print(f"Model loaded in {time.time() - start:.1f}s\n")


def generate(messages, max_tokens=250):
    result = generator(messages, max_new_tokens=max_tokens)
    return result[0]["generated_text"].strip()


# ─────────────────────────────────────────────────────────────────────
# Tools for the ReAct agent
# ─────────────────────────────────────────────────────────────────────

# Simulated knowledge base for search
KNOWLEDGE_BASE = {
    "eiffel tower": "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It was built in 1889 and is 330 meters tall.",
    "france population": "France has a population of approximately 68.2 million people as of 2024.",
    "paris": "Paris is the capital and largest city of France, with a population of about 2.1 million in the city proper.",
    "python programming": "Python is a high-level programming language created by Guido van Rossum in 1991. It emphasizes code readability.",
    "earth distance sun": "The average distance from Earth to the Sun is about 149.6 million kilometers (93 million miles), or 1 AU.",
    "speed of light": "The speed of light in vacuum is 299,792,458 meters per second (approximately 3 x 10^8 m/s).",
    "mount everest": "Mount Everest is the tallest mountain on Earth at 8,849 meters (29,032 feet) above sea level. It is in the Himalayas on the border of Nepal and Tibet.",
    "amazon river": "The Amazon River is the largest river by discharge volume. It is about 6,400 km long and flows through South America.",
    "world cup 2022": "The 2022 FIFA World Cup was held in Qatar. Argentina won the tournament, defeating France in the final.",
    "argentina": "Argentina is a country in South America with a population of about 46 million. Its capital is Buenos Aires. GDP: approximately $630 billion (2023).",
    "water boiling point": "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard atmospheric pressure.",
    "photosynthesis": "Photosynthesis is the process by which plants convert sunlight, water, and CO2 into glucose and oxygen. The chemical equation is 6CO2 + 6H2O -> C6H12O6 + 6O2.",
}


def tool_search(query: str) -> str:
    """Search the knowledge base for relevant information."""
    query_lower = query.lower()
    results = []

    for key, value in KNOWLEDGE_BASE.items():
        query_words = query_lower.split()
        if any(word in key for word in query_words) or any(word in query_lower for word in key.split()):
            results.append(value)

    if results:
        return " | ".join(results[:2])
    return f"No results found for: '{query}'. Try different search terms."


# Safe calculator using AST-based expression parsing
SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg,
}
SAFE_CONSTS = {"pi": math.pi, "e": math.e}
SAFE_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "log": math.log}


def _safe_compute(node):
    """Recursively compute value from AST node using only safe operations."""
    if isinstance(node, ast.Expression):
        return _safe_compute(node.body)
    elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    elif isinstance(node, ast.Name) and node.id in SAFE_CONSTS:
        return SAFE_CONSTS[node.id]
    elif isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPS:
        return SAFE_OPS[type(node.op)](_safe_compute(node.left), _safe_compute(node.right))
    elif isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPS:
        return SAFE_OPS[type(node.op)](_safe_compute(node.operand))
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SAFE_FUNCS:
        args = [_safe_compute(a) for a in node.args]
        return SAFE_FUNCS[node.func.id](*args)
    raise ValueError(f"Unsupported: {ast.dump(node)}")


def tool_calculate(expression: str) -> str:
    """Safely compute a mathematical expression using AST parsing."""
    try:
        tree = ast.parse(expression, mode='eval')
        result = _safe_compute(tree)
        return f"{expression} = {result}"
    except Exception as e:
        return f"Calculation error for '{expression}': {str(e)}"


def tool_lookup(term: str) -> str:
    """Look up a term or definition."""
    term_lower = term.lower()
    for key, value in KNOWLEDGE_BASE.items():
        if term_lower in key or key in term_lower:
            return value
    return f"Definition not found for: '{term}'"


# Tool registry
TOOLS = {
    "search": {"function": tool_search, "description": "Search for information on a topic"},
    "calculate": {"function": tool_calculate, "description": "Compute a math expression"},
    "lookup": {"function": tool_lookup, "description": "Look up a term or definition"},
}


# ─────────────────────────────────────────────────────────────────────
# ReAct Agent Implementation
# ─────────────────────────────────────────────────────────────────────

REACT_SYSTEM_PROMPT = """You are a ReAct agent. You solve questions by alternating between THINKING and ACTING.

Available tools:
- search(query): Search for factual information
- calculate(expression): Compute a math expression (e.g., "149.6 * 1000000", "68.2 / 2.1")
- lookup(term): Look up a definition or concept

You MUST use this EXACT format:

Thought: [Your reasoning about what you know and what you need to find out]
Action: [tool_name("argument")]

After each Action, you'll receive an Observation with the tool's result.
Then continue with another Thought.

When you have enough information, end with:
Thought: [Summary of what I found]
Final Answer: [Your complete answer]

RULES:
- Always think BEFORE acting
- Reference specific observations in your reasoning
- Don't guess -- use tools to verify
- Maximum 5 action steps"""


def parse_react_response(response):
    """Parse a ReAct-format response into thought, action, and final answer."""
    # Check for Final Answer
    final_match = re.search(r'Final\s*Answer:\s*(.+)', response, re.DOTALL | re.IGNORECASE)

    # Check for Action
    action_match = re.search(r'Action:\s*(\w+)\(["\']?([^"\')\]]*)["\']?\)', response, re.IGNORECASE)

    # Check for Thought
    thought_match = re.search(r'Thought:\s*(.+?)(?=Action:|Final|$)', response, re.DOTALL | re.IGNORECASE)

    thought = thought_match.group(1).strip() if thought_match else None
    action_name = action_match.group(1).strip() if action_match else None
    action_arg = action_match.group(2).strip() if action_match else None
    final_answer = final_match.group(1).strip() if final_match else None

    return thought, action_name, action_arg, final_answer


def run_react_agent(question: str, max_steps: int = 5):
    """
    Run the ReAct loop:
    1. Model generates Thought + Action
    2. We execute the Action
    3. We feed back the Observation
    4. Repeat until Final Answer or max_steps
    """
    print(f"\n{'=' * 70}")
    print(f"QUESTION: {question}")
    print(f"{'=' * 70}")

    messages = [
        {"role": "system", "content": REACT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}"},
    ]

    full_trace = []

    for step in range(max_steps):
        response = generate(messages, max_tokens=250)

        thought, action_name, action_arg, final_answer = parse_react_response(response)

        print(f"\n--- Step {step + 1} ---")
        if thought:
            print(f"  Thought: {thought[:200]}")
            full_trace.append(f"Thought {step+1}: {thought}")

        # Check for final answer
        if final_answer:
            print(f"  Final Answer: {final_answer[:300]}")
            full_trace.append(f"Final Answer: {final_answer}")

            print(f"\n{'~' * 50}")
            print("FULL REASONING TRACE:")
            for line in full_trace:
                print(f"  {line[:150]}")
            print(f"{'~' * 50}")

            return final_answer

        # Execute the action
        if action_name and action_name in TOOLS:
            print(f"  Action: {action_name}(\"{action_arg}\")")

            tool_fn = TOOLS[action_name]["function"]
            observation = tool_fn(action_arg)

            print(f"  Observation: {observation[:200]}")
            full_trace.append(f"Action {step+1}: {action_name}(\"{action_arg}\")")
            full_trace.append(f"Observation {step+1}: {observation[:100]}")

            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        elif action_name:
            print(f"  Action: {action_name}(\"{action_arg}\") -- UNKNOWN TOOL")
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": f"Observation: Error - unknown tool '{action_name}'. Available tools: search, calculate, lookup"})
        else:
            print(f"  (No action parsed, raw: {response[:100]})")
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": "Please continue with a Thought and Action, or provide a Final Answer."})

    print(f"\n  Agent hit max steps ({max_steps}) without final answer.")
    return None


# ─────────────────────────────────────────────────────────────────────
# Test Questions
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("REACT AGENT DEMO: Reasoning + Acting")
print("=" * 70)

QUESTIONS = [
    "What is the height of the Eiffel Tower in feet? (1 meter = 3.281 feet)",
    "How long does it take light from the Sun to reach Earth?",
    "Which country won the 2022 FIFA World Cup, and what is that country's approximate population?",
    "If the Amazon River is approximately 6,400 km long and you could walk at 5 km/h, how many days would it take to walk its length?",
]

results = []
for question in QUESTIONS:
    answer = run_react_agent(question, max_steps=5)
    results.append((question, answer))
    print()


# ─────────────────────────────────────────────────────────────────────
# Compare: Direct vs ReAct
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("COMPARISON: Direct Prompting vs ReAct")
print("=" * 70)

COMPARISON_Q = "How long would it take light to travel the length of the Amazon River?"

print(f"\nQuestion: {COMPARISON_Q}")
print("\n--- DIRECT (no tools, no reasoning) ---")
direct_messages = [
    {"role": "user", "content": f"{COMPARISON_Q}\nGive a brief answer."}
]
direct_response = generate(direct_messages)
print(f"  Response: {direct_response[:300]}")

print("\n--- ReAct (reasoning + tools) ---")
react_answer = run_react_agent(COMPARISON_Q, max_steps=5)


# ─────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────

print(f"""

{'=' * 70}
SUMMARY: The ReAct Pattern
{'=' * 70}

THE PATTERN:
  Thought -> Action -> Observation -> Thought -> ... -> Final Answer

  Thought:     Model reasons about what it knows and needs
  Action:      Model calls a tool to get information
  Observation: Real tool result injected into conversation
  Final Answer:Model synthesizes observations into answer

WHY IT WORKS:
  1. Thoughts PLAN actions (better tool selection)
  2. Observations GROUND reasoning (less hallucination)
  3. Reflective thoughts ADAPT to unexpected results
  4. Each step builds on previous observations

IMPLEMENTATION:
  1. System prompt defines the Thought/Action/Observation format
  2. Model generates until it outputs "Action:" (stop sequence)
  3. We parse and execute the action
  4. We inject "Observation: [result]" into the conversation
  5. Model continues generating next Thought
  6. Repeat until "Final Answer:"

WHEN TO USE ReAct:
  - Questions requiring factual lookup + reasoning
  - Multi-step problems with intermediate tool use
  - Tasks where you need an audit trail of reasoning
  - Situations where hallucination is unacceptable

NEXT STEP: In step05, we'll build multi-agent systems where
multiple agents collaborate to solve complex tasks.
""")
