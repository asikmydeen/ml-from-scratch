"""
Module 11, Step 01: What Are AI Agents?
========================================

Build a minimal agent loop from scratch:
- Agent receives a task
- Has access to tools (list_directory, read_file, get_file_size)
- Runs observe-think-act loop until task is complete
- Prints every step of its reasoning

The key insight: an agent is just an LLM in a loop with tools.

Requirements: transformers, torch
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import os
import time
import json
import re
import tempfile

# ─────────────────────────────────────────────────────────────────────
# Setup: Load model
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
    """Generate a response from chat messages."""
    result = generator(messages, max_new_tokens=max_tokens)
    return result[0]["generated_text"].strip()


# ─────────────────────────────────────────────────────────────────────
# Step 1: Create a workspace with some files for the agent to explore
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("SETTING UP: Creating test files for the agent to explore")
print("=" * 70)

# Create a temporary directory with some Python files
workspace = tempfile.mkdtemp(prefix="agent_workspace_")

# Create several Python files of different sizes
FILES = {
    "hello.py": "# A simple hello world\nprint('Hello, World!')\n",
    "calculator.py": (
        "# Simple calculator\n"
        "def add(a, b):\n    return a + b\n\n"
        "def subtract(a, b):\n    return a - b\n\n"
        "def multiply(a, b):\n    return a * b\n\n"
        "def divide(a, b):\n    if b == 0:\n        raise ValueError('Division by zero')\n"
        "    return a / b\n\n"
        "if __name__ == '__main__':\n"
        "    print(add(2, 3))\n    print(multiply(4, 5))\n"
    ),
    "data_processor.py": (
        "# Data processing utilities\n"
        "import json\nimport csv\nfrom typing import List, Dict\n\n"
        "class DataProcessor:\n"
        "    def __init__(self, data: List[Dict]):\n"
        "        self.data = data\n"
        "        self.processed = []\n\n"
        "    def filter_by(self, key: str, value) -> 'DataProcessor':\n"
        "        self.processed = [d for d in self.data if d.get(key) == value]\n"
        "        return self\n\n"
        "    def sort_by(self, key: str, reverse=False) -> 'DataProcessor':\n"
        "        self.processed.sort(key=lambda d: d.get(key, ''), reverse=reverse)\n"
        "        return self\n\n"
        "    def to_json(self) -> str:\n"
        "        return json.dumps(self.processed, indent=2)\n\n"
        "    def to_csv(self, filepath: str) -> None:\n"
        "        if not self.processed:\n            return\n"
        "        keys = self.processed[0].keys()\n"
        "        with open(filepath, 'w', newline='') as f:\n"
        "            writer = csv.DictWriter(f, fieldnames=keys)\n"
        "            writer.writeheader()\n"
        "            writer.writerows(self.processed)\n\n"
        "    def summary(self) -> Dict:\n"
        "        return {\n"
        "            'total_records': len(self.data),\n"
        "            'processed_records': len(self.processed),\n"
        "            'columns': list(self.data[0].keys()) if self.data else []\n"
        "        }\n"
    ),
    "utils.py": (
        "# Utility functions\n\n"
        "def format_number(n: float, decimals: int = 2) -> str:\n"
        "    return f'{n:,.{decimals}f}'\n\n"
        "def truncate(text: str, max_len: int = 100) -> str:\n"
        "    if len(text) <= max_len:\n        return text\n"
        "    return text[:max_len-3] + '...'\n"
    ),
    "readme.txt": "This is a text file, not Python.\nIt should be ignored.\n",
}

for filename, content in FILES.items():
    filepath = os.path.join(workspace, filename)
    with open(filepath, 'w') as f:
        f.write(content)
    size = len(content)
    print(f"  Created: {filename} ({size} bytes)")

print(f"\nWorkspace: {workspace}")
print()


# ─────────────────────────────────────────────────────────────────────
# Step 2: Define the tools the agent can use
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("DEFINING TOOLS")
print("=" * 70)

# Each tool is a Python function the agent can call
def list_directory(path: str) -> str:
    """List all files in a directory with their sizes."""
    try:
        entries = []
        for name in sorted(os.listdir(path)):
            full_path = os.path.join(path, name)
            if os.path.isfile(full_path):
                size = os.path.getsize(full_path)
                entries.append(f"  {name} ({size} bytes)")
        return "Files:\n" + "\n".join(entries)
    except Exception as e:
        return f"Error: {str(e)}"


def get_file_size(filepath: str) -> str:
    """Get the size of a specific file in bytes."""
    try:
        size = os.path.getsize(filepath)
        return f"{os.path.basename(filepath)}: {size} bytes"
    except Exception as e:
        return f"Error: {str(e)}"


def read_file(filepath: str) -> str:
    """Read the first 500 characters of a file."""
    try:
        with open(filepath, 'r') as f:
            content = f.read(500)
        lines = content.count('\n')
        return f"Content of {os.path.basename(filepath)} ({lines} lines shown):\n{content}"
    except Exception as e:
        return f"Error: {str(e)}"


# Tool registry: what the agent knows about its tools
TOOLS = {
    "list_directory": {
        "function": list_directory,
        "description": "List all files in a directory with their sizes. Args: path (string)",
        "args": ["path"],
    },
    "get_file_size": {
        "function": get_file_size,
        "description": "Get the size of a specific file in bytes. Args: filepath (string)",
        "args": ["filepath"],
    },
    "read_file": {
        "function": read_file,
        "description": "Read the first 500 characters of a file. Args: filepath (string)",
        "args": ["filepath"],
    },
    "done": {
        "function": None,
        "description": "Signal that the task is complete. Args: answer (string with final answer)",
        "args": ["answer"],
    },
}

print("\nAvailable tools:")
for name, tool in TOOLS.items():
    print(f"  - {name}: {tool['description']}")
print()


# ─────────────────────────────────────────────────────────────────────
# Step 3: Build the agent loop
# ─────────────────────────────────────────────────────────────────────

def build_tool_descriptions():
    """Create a string describing all available tools."""
    desc = "Available tools:\n"
    for name, tool in TOOLS.items():
        desc += f"- {name}: {tool['description']}\n"
    return desc


def parse_action(response):
    """Parse the model's response to extract the chosen action and arguments."""
    # Look for ACTION: tool_name(arg) pattern
    action_match = re.search(r'ACTION:\s*(\w+)\(([^)]*)\)', response)
    if action_match:
        tool_name = action_match.group(1)
        arg = action_match.group(2).strip().strip('"\'')
        return tool_name, arg

    # Look for Action: tool_name with arg on next line
    action_match = re.search(r'(?:ACTION|Action|action):\s*(\w+)', response)
    if action_match:
        tool_name = action_match.group(1)
        # Try to find argument
        arg_match = re.search(r'(?:arg|argument|path|filepath|answer):\s*["\']?([^"\']+)["\']?', response, re.IGNORECASE)
        if arg_match:
            return tool_name, arg_match.group(1).strip()
        return tool_name, ""

    # Look for "done" keyword with answer
    if "done" in response.lower() and "answer" in response.lower():
        answer_match = re.search(r'(?:answer|ANSWER|Answer):\s*(.+)', response, re.DOTALL)
        if answer_match:
            return "done", answer_match.group(1).strip()

    return None, None


def run_agent(task: str, workspace_path: str, max_steps: int = 8):
    """
    Run the agent loop:
    1. Present the task and tools to the model
    2. Model decides which tool to use (THINK)
    3. Execute the tool (ACT)
    4. Feed result back to model (OBSERVE)
    5. Repeat until done or max_steps reached
    """
    print("=" * 70)
    print(f"AGENT TASK: {task}")
    print(f"WORKSPACE: {workspace_path}")
    print(f"MAX STEPS: {max_steps}")
    print("=" * 70)

    tool_desc = build_tool_descriptions()

    # System prompt that teaches the agent how to operate
    system_prompt = f"""You are an AI agent that completes tasks using tools.

{tool_desc}

IMPORTANT INSTRUCTIONS:
1. To use a tool, respond with EXACTLY this format:
   THOUGHT: <your reasoning about what to do next>
   ACTION: tool_name("argument")

2. When you have the final answer, use:
   THOUGHT: I now have enough information.
   ACTION: done("your final answer here")

3. Only use one tool per step.
4. The workspace directory is: {workspace_path}
5. Always think before acting.
"""

    # Conversation history for the agent
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Task: {task}"},
    ]

    # THE AGENT LOOP
    for step in range(max_steps):
        print(f"\n--- Step {step + 1}/{max_steps} ---")

        # THINK: Ask the model what to do
        response = generate(messages, max_tokens=200)
        print(f"  MODEL OUTPUT:\n    {response[:300]}")

        # Parse the action
        tool_name, arg = parse_action(response)

        if tool_name is None:
            print("  Could not parse action. Asking model to try again.")
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": (
                "I could not understand your action. Please respond with exactly:\n"
                "THOUGHT: <reasoning>\n"
                'ACTION: tool_name("argument")'
            )})
            continue

        print(f"  PARSED -> Tool: {tool_name}, Arg: {arg}")

        # Check if agent says it is done
        if tool_name == "done":
            print(f"\n{'=' * 70}")
            print(f"AGENT FINISHED!")
            print(f"ANSWER: {arg}")
            print(f"STEPS TAKEN: {step + 1}")
            print(f"{'=' * 70}")
            return arg

        # ACT: Execute the tool
        if tool_name not in TOOLS:
            observation = f"Error: Unknown tool '{tool_name}'. Available tools: {list(TOOLS.keys())}"
        else:
            tool_fn = TOOLS[tool_name]["function"]
            try:
                observation = tool_fn(arg)
            except Exception as e:
                observation = f"Error executing {tool_name}: {str(e)}"

        print(f"  OBSERVATION: {observation[:200]}")

        # OBSERVE: Feed the result back to the model
        messages.append({"role": "assistant", "content": response})
        messages.append({"role": "user", "content": f"OBSERVATION: {observation}"})

    # If we hit max steps without completing
    print(f"\n{'=' * 70}")
    print(f"AGENT HIT MAX STEPS ({max_steps}) WITHOUT COMPLETING")
    print(f"{'=' * 70}")
    return None


# ─────────────────────────────────────────────────────────────────────
# Step 4: Run the agent on tasks
# ─────────────────────────────────────────────────────────────────────

# Task 1: Find the largest Python file
print("\n\n")
print("#" * 70)
print("# TASK 1: Find the largest Python file")
print("#" * 70)

answer1 = run_agent(
    task=f"Find the largest .py file (by size in bytes) in the directory {workspace}. "
         "Tell me the filename and its size.",
    workspace_path=workspace,
    max_steps=8,
)

# Task 2: Summarize what a file does
print("\n\n")
print("#" * 70)
print("# TASK 2: Read and summarize a file")
print("#" * 70)

answer2 = run_agent(
    task=f"Read the file 'data_processor.py' in {workspace} and tell me what classes and methods it defines.",
    workspace_path=workspace,
    max_steps=6,
)

# Task 3: Count Python files
print("\n\n")
print("#" * 70)
print("# TASK 3: Count only Python files")
print("#" * 70)

answer3 = run_agent(
    task=f"List the directory {workspace} and count how many .py files there are (not .txt files).",
    workspace_path=workspace,
    max_steps=6,
)


# ─────────────────────────────────────────────────────────────────────
# Cleanup
# ─────────────────────────────────────────────────────────────────────

import shutil
shutil.rmtree(workspace)
print(f"\nCleaned up workspace: {workspace}")


# ─────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────

print(f"""

{'=' * 70}
WHAT WE BUILT
{'=' * 70}

A minimal AI agent with:
  1. TOOLS: list_directory, get_file_size, read_file, done
  2. LOOP: observe -> think -> act -> observe -> repeat
  3. PARSING: Extract tool name and arguments from model output
  4. ORCHESTRATION: Manage conversation history, execute tools, feed back results

THE AGENT LOOP IN PSEUDOCODE:
  while not done and steps < max_steps:
      response = LLM(system_prompt + history + observations)
      tool, args = parse(response)
      if tool == "done": return args
      result = execute_tool(tool, args)
      history.append(response, result)

KEY OBSERVATIONS:
  - The model decides WHICH tool to use and WHAT argument to pass
  - Each tool result becomes input for the next reasoning step
  - The agent can handle multi-step tasks that require sequential tool use
  - Parsing is fragile — real agents need robust action parsing
  - Max step limits prevent infinite loops

LIMITATIONS OF THIS SIMPLE AGENT:
  - No error recovery (if a tool fails, agent may get stuck)
  - No planning (reacts step by step, doesn't plan ahead)
  - No memory beyond the conversation
  - Parsing is regex-based and brittle
  - Limited tool set

NEXT STEP: In step02, we'll learn about function calling —
the standard way models select and call tools with structured arguments.
""")
