# Step 03: Tool Use

## Prerequisites
- Understanding of AI agents (Step 01) and function calling (Step 02)
- Basic Python programming (file I/O, HTTP requests, subprocess)
- Familiarity with JSON and API concepts

## The Big Idea

Tools extend an agent's capabilities beyond simple function calls to include code execution, file manipulation, web access, and database queries. While function calling (Step 02) gives the model a structured way to invoke predefined functions, tool use is about building a comprehensive toolkit that lets an agent interact with the real world in meaningful ways.

The key design insight is that each tool should be a well-defined unit with clear inputs, outputs, error handling, and safety boundaries. A "calculator" tool that can evaluate arbitrary Python code is powerful but dangerous. A "calculator" tool that only evaluates safe mathematical expressions is both useful and safe. Good tool design is about finding this balance: maximizing capability while minimizing risk.

Modern tool standards like MCP (Model Context Protocol) aim to make tools interoperable -- a tool built for one agent framework works with any other. This is similar to how USB standardized hardware peripherals: instead of every device needing a custom port, one standard lets everything connect. Understanding how to build, register, and compose tools is fundamental to creating agents that can accomplish real work.

## Key Concepts

### 1. Tool Categories

```
COMPUTATION:
  Calculator    — safe math evaluation
  Code executor — run Python/JS in a sandbox
  Data analyzer — pandas operations on data

INFORMATION:
  Web search    — query search engines
  Web scraper   — extract content from URLs
  API caller    — interact with REST/GraphQL APIs

FILE SYSTEM:
  File reader   — read file contents
  File writer   — create/modify files
  Dir explorer  — list and navigate directories

DATA:
  DB querier    — execute SQL queries
  Vector search — semantic similarity search
  Cache         — store/retrieve computed results
```

### 2. Tool Design Principles

| Principle | Why | Example |
|-----------|-----|---------|
| Clear description | Model must know when to use it | "Calculate math: 2+2, sqrt(16), pi*r^2" |
| Typed parameters | Prevent wrong argument types | `radius: float` not `radius: any` |
| Error handling | Graceful failure, not crashes | Return `{"error": "Division by zero"}` |
| Bounded output | Don't overwhelm context | Truncate file reads to 5000 chars |
| Sandboxing | Prevent harmful actions | Code runs in isolated subprocess |
| Idempotent when possible | Safe to retry | GET requests, not duplicate POSTs |

### 3. Tool Safety Levels

```
Level 1 — READ-ONLY (safe to auto-execute):
  - Calculator, file reader, web search
  - Cannot modify state
  - Auto-execute without confirmation

Level 2 — LIMITED WRITE (confirm once):
  - File writer (to specific directory)
  - API calls (to approved endpoints)
  - Human confirms scope, then auto-executes

Level 3 — UNRESTRICTED (always confirm):
  - Code execution, database writes, system commands
  - Could have irreversible effects
  - Require human approval for every execution
```

### 4. MCP (Model Context Protocol)

A standard for tool interoperability:

```
┌──────────────┐     MCP Protocol     ┌──────────────┐
│   AI Agent   │ <==================> │  MCP Server  │
│  (Client)    │  Tool discovery      │  (Provider)  │
│              │  Tool execution      │              │
│  Any model   │  Result streaming    │  Any tool    │
└──────────────┘                      └──────────────┘

Benefits:
  - Build once, use with any agent
  - Standard discovery (agent finds available tools)
  - Standard schemas (consistent argument format)
  - Standard errors (consistent error handling)
```

### 5. Tool Composition

Complex tasks often require using multiple tools in sequence:

```
Task: "Summarize the top news story about AI"

Step 1: web_search("top AI news today")
Step 2: web_scraper(url_from_step_1)
Step 3: text_summarizer(content_from_step_2)

Each tool's output becomes input for the next.
The agent orchestrates the pipeline.
```

### 6. Error Recovery Patterns

```
RETRY:        Tool fails -> try again (network timeout)
FALLBACK:     Primary tool fails -> use backup tool
HUMAN-IN-LOOP: Tool needs permission -> ask human
SKIP:         Non-critical tool fails -> continue without it
ABORT:        Critical tool fails -> stop and report
```

### 7. Tool Registration Pattern

```python
class Tool:
    name: str           # Unique identifier
    description: str    # When to use this tool
    parameters: dict    # JSON Schema for arguments
    safety_level: int   # 1=read, 2=limited-write, 3=unrestricted
    execute(args)       # The actual implementation
```

## Code Walkthrough

**Files:** `tool_use.py`

This script builds a tool-using agent with 4 tools: a safe calculator, a file reader, a web content fetcher (simulated), and a Python code executor (sandboxed in a subprocess). The agent receives a task, selects the appropriate tool(s), uses them in sequence to gather information, and synthesizes a final answer. Each tool has proper error handling and output truncation.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module11_agents_and_tools/step03_tool_use
python tool_use.py
```

## Exercises

### Exercise 1: Build a New Tool
Create a "JSON validator" tool that takes a JSON string, validates it, and returns either "Valid" with the parsed structure or "Invalid" with the error. Register it with the agent.

### Exercise 2: Tool Chaining
Create a task that requires using 3 tools in sequence. Implement the chaining logic where the output of tool A is automatically formatted as input for tool B.

### Exercise 3: Error Recovery
Make one of the tools fail 50% of the time (random failure). Implement retry logic with a maximum of 3 attempts. How does the agent handle intermittent failures?

### Exercise 4: Tool Discovery
Implement a `list_tools()` function the agent can call to discover available tools at runtime. The agent starts not knowing what tools exist and must discover them first.

### Exercise 5: Safety Levels
Implement the 3-tier safety system: Level 1 tools auto-execute, Level 2 tools print a confirmation prompt, Level 3 tools require explicit "yes" input. Test with tools at each level.

## Key Takeaway

Tool use transforms agents from text generators into systems that can interact with the real world. The critical skill is tool design: each tool needs a clear description (so the model knows when to use it), typed parameters (so arguments are correct), proper error handling (so failures do not crash the agent), bounded output (so context is not overwhelmed), and appropriate safety levels (so dangerous actions require confirmation). Well-designed tools make the agent reliable; poorly designed tools make it dangerous.
