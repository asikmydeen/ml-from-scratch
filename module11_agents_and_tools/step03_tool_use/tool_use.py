"""
Module 11, Step 03: Tool Use
==============================

Build a tool-using agent with 4 tools:
1. Calculator — safe math evaluation (AST-based)
2. File Reader — read file contents with truncation
3. Web Fetcher — simulated web content retrieval
4. Python Executor — sandboxed code execution via subprocess

Agent receives tasks and uses tools in sequence to solve them.

Requirements: transformers, torch
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import json
import re
import time
import os
import tempfile
import subprocess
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
    max_new_tokens=300,
    do_sample=False,
    return_full_text=False,
)

print(f"Model loaded in {time.time() - start:.1f}s\n")


def generate(messages, max_tokens=300):
    result = generator(messages, max_new_tokens=max_tokens)
    return result[0]["generated_text"].strip()


# ─────────────────────────────────────────────────────────────────────
# Tool 1: Safe Calculator (AST-based, no eval)
# ─────────────────────────────────────────────────────────────────────

SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}

SAFE_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "round": round,
    "sin": math.sin, "cos": math.cos, "log": math.log,
}

SAFE_CONSTS = {"pi": math.pi, "e": math.e}


def _safe_eval_node(node):
    """Recursively evaluate an AST node using only safe operations."""
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    elif isinstance(node, ast.Name) and node.id in SAFE_CONSTS:
        return SAFE_CONSTS[node.id]
    elif isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPS:
        return SAFE_OPS[type(node.op)](_safe_eval_node(node.left), _safe_eval_node(node.right))
    elif isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPS:
        return SAFE_OPS[type(node.op)](_safe_eval_node(node.operand))
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SAFE_FUNCS:
        args = [_safe_eval_node(a) for a in node.args]
        return SAFE_FUNCS[node.func.id](*args)
    else:
        raise ValueError(f"Unsupported expression: {ast.dump(node)}")


def tool_calculator(expression: str) -> dict:
    """
    TOOL: calculator
    Safely evaluates mathematical expressions.
    Safety level: 1 (read-only, no side effects)
    """
    try:
        tree = ast.parse(expression, mode='eval')
        result = _safe_eval_node(tree)
        return {"status": "success", "expression": expression, "result": result}
    except Exception as e:
        return {"status": "error", "expression": expression, "error": str(e)}


# ─────────────────────────────────────────────────────────────────────
# Tool 2: File Reader
# ─────────────────────────────────────────────────────────────────────

def tool_file_reader(filepath: str, max_chars: int = 3000) -> dict:
    """
    TOOL: file_reader
    Reads the content of a text file with truncation.
    Safety level: 1 (read-only)
    """
    try:
        if not os.path.exists(filepath):
            return {"status": "error", "error": f"File not found: {filepath}"}

        size = os.path.getsize(filepath)

        with open(filepath, 'r', errors='replace') as f:
            content = f.read(max_chars)

        truncated = size > max_chars
        line_count = content.count('\n') + 1

        return {
            "status": "success",
            "filepath": filepath,
            "size_bytes": size,
            "lines_shown": line_count,
            "truncated": truncated,
            "content": content,
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}


# ─────────────────────────────────────────────────────────────────────
# Tool 3: Web Fetcher (Simulated)
# ─────────────────────────────────────────────────────────────────────

def tool_web_fetcher(url: str) -> dict:
    """
    TOOL: web_fetcher
    Fetches content from a URL (simulated for educational purposes).
    In production, this would use requests or aiohttp.
    Safety level: 1 (read-only, network access)
    """
    # Simulated web content for educational demo
    simulated_content = {
        "https://example.com/ai-news": {
            "title": "Latest AI Developments 2025",
            "content": (
                "Researchers announce breakthrough in efficient language model training. "
                "New techniques reduce training costs by 60% while maintaining quality. "
                "Open-source models continue to close the gap with proprietary systems. "
                "The Mixture-of-Experts architecture is becoming the standard for large models. "
                "Small language models under 3B parameters now rival GPT-3.5 on many tasks."
            ),
        },
        "https://example.com/python-tips": {
            "title": "Top Python Performance Tips",
            "content": (
                "1. Use list comprehensions instead of loops for simple transformations. "
                "2. Profile before optimizing — use cProfile or py-spy. "
                "3. Use generators for large datasets to save memory. "
                "4. Consider numpy for numerical operations — 10-100x faster than pure Python. "
                "5. Use functools.lru_cache for expensive function calls with repeated inputs."
            ),
        },
        "https://example.com/weather-data": {
            "title": "Global Weather Summary",
            "content": (
                "Current conditions worldwide: London 15C cloudy, Tokyo 22C sunny, "
                "New York 8C windy, Sydney 28C clear, Paris 18C partly cloudy. "
                "Tropical storm watch in the Caribbean. Record heat in Southeast Asia."
            ),
        },
    }

    url_lower = url.lower()
    for sim_url, data in simulated_content.items():
        if sim_url in url_lower or any(word in url_lower for word in sim_url.split('/')[-1].split('-')):
            return {
                "status": "success",
                "url": url,
                "title": data["title"],
                "content": data["content"],
            }

    return {
        "status": "error",
        "error": f"Could not fetch content from: {url} (simulated environment)",
        "hint": "Available URLs: ai-news, python-tips, weather-data"
    }


# ─────────────────────────────────────────────────────────────────────
# Tool 4: Python Executor (Sandboxed via subprocess)
# ─────────────────────────────────────────────────────────────────────

def tool_python_executor(code: str, timeout: int = 10) -> dict:
    """
    TOOL: python_executor
    Executes Python code in an isolated subprocess with timeout.
    Safety level: 3 (unrestricted — can modify files, run commands)

    The subprocess provides basic isolation:
    - Separate process (memory isolation)
    - Timeout prevents infinite loops
    - No access to the main process state
    """
    # Write code to a temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(code)
        temp_path = f.name

    try:
        result = subprocess.run(
            ['python3', temp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=tempfile.gettempdir(),  # Run in temp directory for safety
        )

        output = result.stdout[:3000] if result.stdout else ""
        errors = result.stderr[:1000] if result.stderr else ""

        return {
            "status": "success" if result.returncode == 0 else "error",
            "stdout": output,
            "stderr": errors,
            "return_code": result.returncode,
        }
    except subprocess.TimeoutExpired:
        return {"status": "error", "error": f"Code execution timed out after {timeout}s"}
    except Exception as e:
        return {"status": "error", "error": str(e)}
    finally:
        os.unlink(temp_path)


# ─────────────────────────────────────────────────────────────────────
# Tool Registry
# ─────────────────────────────────────────────────────────────────────

TOOL_REGISTRY = {
    "calculator": {
        "function": tool_calculator,
        "description": "Evaluate a math expression safely. Args: expression (string, e.g., '2+2', 'sqrt(144)', 'pi*5**2')",
        "safety_level": 1,
    },
    "file_reader": {
        "function": tool_file_reader,
        "description": "Read the content of a text file. Args: filepath (string, absolute path to file)",
        "safety_level": 1,
    },
    "web_fetcher": {
        "function": tool_web_fetcher,
        "description": "Fetch content from a URL. Args: url (string). Available simulated URLs: ai-news, python-tips, weather-data at example.com",
        "safety_level": 1,
    },
    "python_executor": {
        "function": tool_python_executor,
        "description": "Execute Python code in a sandbox. Args: code (string of Python code). Use for complex computations that can't be done with the calculator.",
        "safety_level": 3,
    },
}

print("=" * 70)
print("TOOL REGISTRY")
print("=" * 70)
print(f"\n{'Tool':<20} {'Safety':>7} {'Description'}")
print("-" * 70)
for name, info in TOOL_REGISTRY.items():
    level = f"L{info['safety_level']}"
    print(f"{name:<20} {level:>7}  {info['description'][:55]}...")
print()


# ─────────────────────────────────────────────────────────────────────
# Agent with Tool Use
# ─────────────────────────────────────────────────────────────────────

def build_tool_system_prompt():
    """Create system prompt with tool descriptions."""
    tools_desc = "Available tools:\n"
    for name, info in TOOL_REGISTRY.items():
        tools_desc += f"- {name}: {info['description']}\n"

    return f"""You are an AI agent that solves tasks using tools.

{tools_desc}

INSTRUCTIONS:
1. Analyze the task and decide which tool to use.
2. To use a tool, respond with:
   THOUGHT: <your reasoning>
   TOOL: tool_name
   ARGS: {{"arg_name": "value"}}
3. When you have the final answer, respond with:
   THOUGHT: I have all the information needed.
   FINAL_ANSWER: <your complete answer>
4. Use one tool at a time. Wait for results before using another."""


def parse_tool_call(response):
    """Parse tool name and arguments from model response."""
    # Check for FINAL_ANSWER
    final_match = re.search(r'FINAL_ANSWER:\s*(.+)', response, re.DOTALL)
    if final_match:
        return "DONE", final_match.group(1).strip()

    # Parse TOOL and ARGS
    tool_match = re.search(r'TOOL:\s*(\w+)', response)
    args_match = re.search(r'ARGS:\s*(\{[^}]+\})', response)

    if tool_match:
        tool_name = tool_match.group(1)
        args = {}
        if args_match:
            try:
                args = json.loads(args_match.group(1))
            except json.JSONDecodeError:
                # Try to extract key-value from the match
                pass
        return tool_name, args

    return None, None


def run_tool_agent(task: str, max_steps: int = 6):
    """Run an agent that uses tools to complete a task."""
    print(f"\n{'=' * 70}")
    print(f"TASK: {task}")
    print(f"{'=' * 70}")

    system_prompt = build_tool_system_prompt()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Task: {task}"},
    ]

    for step in range(max_steps):
        print(f"\n--- Step {step + 1} ---")

        response = generate(messages, max_tokens=300)

        # Extract thought
        thought_match = re.search(r'THOUGHT:\s*(.+?)(?=TOOL:|FINAL_ANSWER:|$)', response, re.DOTALL)
        if thought_match:
            print(f"  THOUGHT: {thought_match.group(1).strip()[:150]}")

        # Parse tool call
        tool_name, tool_args = parse_tool_call(response)

        if tool_name == "DONE":
            print(f"\n  FINAL ANSWER: {tool_args[:300]}")
            return tool_args

        if tool_name is None:
            print(f"  Could not parse action. Raw: {response[:100]}")
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": "Please respond with TOOL: and ARGS: format, or FINAL_ANSWER: if you're done."})
            continue

        print(f"  TOOL: {tool_name}")
        print(f"  ARGS: {json.dumps(tool_args)}")

        # Execute tool
        if tool_name in TOOL_REGISTRY:
            tool_fn = TOOL_REGISTRY[tool_name]["function"]
            try:
                result = tool_fn(**tool_args)
            except Exception as e:
                result = {"status": "error", "error": str(e)}
        else:
            result = {"status": "error", "error": f"Unknown tool: {tool_name}"}

        result_str = json.dumps(result, indent=2)[:1000]
        print(f"  RESULT: {result_str[:200]}...")

        messages.append({"role": "assistant", "content": response})
        messages.append({"role": "user", "content": f"TOOL RESULT:\n{result_str}"})

    print(f"\n  Agent hit max steps ({max_steps}) without completing.")
    return None


# ─────────────────────────────────────────────────────────────────────
# Create test files and run tasks
# ─────────────────────────────────────────────────────────────────────

# Create a test file for the file_reader tool
test_dir = tempfile.mkdtemp(prefix="tool_test_")
test_file = os.path.join(test_dir, "sales_data.csv")
with open(test_file, 'w') as f:
    f.write("month,revenue,customers\n")
    f.write("Jan,45000,120\n")
    f.write("Feb,52000,145\n")
    f.write("Mar,48000,130\n")
    f.write("Apr,61000,160\n")
    f.write("May,58000,155\n")
    f.write("Jun,67000,180\n")
print(f"Created test file: {test_file}")

# Task 1: Math problem
print("\n\n" + "#" * 70)
print("# TASK 1: Math Problem")
print("#" * 70)
run_tool_agent("Calculate the volume of a sphere with radius 5. The formula is (4/3) * pi * r^3.")

# Task 2: File analysis
print("\n\n" + "#" * 70)
print("# TASK 2: File Analysis")
print("#" * 70)
run_tool_agent(f"Read the file at {test_file} and tell me which month had the highest revenue.")

# Task 3: Web research
print("\n\n" + "#" * 70)
print("# TASK 3: Web Research")
print("#" * 70)
run_tool_agent("Fetch the latest AI news from https://example.com/ai-news and summarize the key points.")

# Task 4: Code execution
print("\n\n" + "#" * 70)
print("# TASK 4: Code Execution")
print("#" * 70)
run_tool_agent("Use the python_executor to generate the first 10 Fibonacci numbers and report them.")

# Cleanup
import shutil
shutil.rmtree(test_dir)

# ─────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────

print(f"""

{'=' * 70}
SUMMARY: Tool Use Patterns
{'=' * 70}

TOOLS WE BUILT:
  1. calculator     (L1) — Safe AST-based math evaluation
  2. file_reader    (L1) — Read files with truncation
  3. web_fetcher    (L1) — Fetch web content (simulated)
  4. python_executor(L3) — Sandboxed code execution

SAFETY LEVELS:
  L1: Read-only, auto-execute (calculator, file reader)
  L2: Limited write, confirm scope once (file writer, approved APIs)
  L3: Unrestricted, always confirm (code execution, DB writes)

TOOL DESIGN CHECKLIST:
  [ ] Clear description (model knows when to use it)
  [ ] Typed parameters (prevent wrong argument types)
  [ ] Error handling (returns error dict, doesn't crash)
  [ ] Output truncation (doesn't overwhelm context)
  [ ] Safety level assigned (appropriate access control)
  [ ] Timeout protection (prevents hanging)

KEY PATTERNS:
  - Tool selection: model reads descriptions, picks best tool
  - Tool chaining: output of tool A becomes input to tool B
  - Error recovery: model receives error, tries different approach
  - Result synthesis: model summarizes tool results for user

NEXT STEP: In step04, we'll implement the ReAct pattern —
interleaving reasoning and action for more reliable agents.
""")
