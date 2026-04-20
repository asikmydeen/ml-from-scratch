# Step 01: What Are AI Agents?

## Prerequisites
- Prompt engineering basics (Module 10)
- Understanding of LLM inference (generating text from prompts)
- Basic Python programming (functions, loops, dictionaries)

## The Big Idea

An AI agent is a language model that can take actions in the world, not just generate text. A chatbot answers your question and waits for the next one. An agent receives a goal, makes a plan, uses tools to execute that plan, observes the results, adjusts its approach, and repeats until the goal is achieved. The difference is autonomy: a chatbot is reactive (you ask, it answers), while an agent is proactive (you set a goal, it figures out how to achieve it).

The core of every agent is the agent loop: observe the current state, think about what to do next, take an action, observe the result, and repeat. This loop is deceptively simple but incredibly powerful. It means the model can accomplish multi-step tasks that require interacting with the real world -- searching the web, running code, reading files, calling APIs -- all without human intervention between steps.

The current agent landscape is evolving rapidly. Early systems like AutoGPT and BabyAGI demonstrated the concept but suffered from hallucinated actions and infinite loops. Modern frameworks like LangChain, LangGraph, and Claude's tool-use system provide more structured, reliable agent patterns. The key challenge remains: agents amplify both the model's capabilities AND its failure modes. An agent that can write and execute code can also write and execute bad code. Understanding agent design -- the loop, tool selection, error handling, and guardrails -- is essential for building systems that are useful rather than dangerous.

## Key Concepts

### 1. The Agent Loop

Every agent follows the same fundamental cycle:

```
         ┌──────────┐
         │   GOAL   │
         └────┬─────┘
              │
    ┌─────────▼─────────┐
    │    OBSERVE         │ <── Current state, tool results,
    │    (Perception)    │     conversation history
    └─────────┬─────────┘
              │
    ┌─────────▼─────────┐
    │    THINK           │ <── Reasoning about what to do
    │    (Planning)      │     next given the goal and state
    └─────────┬─────────┘
              │
    ┌─────────▼─────────┐
    │    ACT             │ <── Execute a tool or action
    │    (Execution)     │     (search, calculate, code, etc.)
    └─────────┬─────────┘
              │
         ┌────▼─────┐     No
         │  Done?   │────────> Back to OBSERVE
         └────┬─────┘
              │ Yes
         ┌────▼─────┐
         │  ANSWER  │
         └──────────┘
```

### 2. Agents vs Chatbots

| Feature | Chatbot | Agent |
|---------|---------|-------|
| Interaction | Reactive (Q&A) | Proactive (goal-driven) |
| Steps | Single turn | Multi-step loops |
| Tools | None | Can use external tools |
| Memory | Conversation only | Conversation + working state |
| Planning | None | Decomposes goals into steps |
| Autonomy | Human drives each step | Self-directed toward goal |
| Failure mode | Bad answer | Bad action (potentially dangerous) |

### 3. Types of Agents

```
CONVERSATIONAL AGENT:
  Goal: Help user through dialogue
  Tools: Knowledge base search, FAQ lookup
  Example: Customer support agent
  Loop depth: 2-5 steps

TASK-ORIENTED AGENT:
  Goal: Complete a specific task
  Tools: Code execution, file I/O, APIs
  Example: "Find the largest file and summarize it"
  Loop depth: 5-20 steps

AUTONOMOUS AGENT:
  Goal: Open-ended objective
  Tools: Web browsing, coding, planning
  Example: "Research competitors and write a report"
  Loop depth: 20-100+ steps

MULTI-AGENT SYSTEM:
  Goal: Complex task requiring specialization
  Tools: Other agents + individual tools
  Example: "Build a web app" (planner + coder + tester)
  Loop depth: Varies per agent
```

### 4. Agent Capabilities

What tools give agents the ability to do:

| Tool | Capability | Example |
|------|-----------|---------|
| Code execution | Run arbitrary Python | Calculate statistics |
| File I/O | Read/write files | Analyze log files |
| Web search | Query the internet | Research a topic |
| API calls | Interact with services | Check weather, send email |
| Database queries | Read/write data | Look up user records |
| Calculator | Precise arithmetic | Financial calculations |

### 5. The Current Agent Landscape (2024-2026)

| System | Approach | Strengths | Limitations |
|--------|----------|-----------|-------------|
| AutoGPT | Autonomous GPT-4 agent | Early proof of concept | Infinite loops, high cost |
| BabyAGI | Task-driven agent | Simple, elegant | Limited tool use |
| LangChain Agents | Framework with many tools | Huge ecosystem | Complex, abstraction-heavy |
| LangGraph | Graph-based agent workflows | Reliable, structured | Learning curve |
| Claude Tools | Built-in tool use | Clean API, reliable | Anthropic-specific |
| OpenAI Assistants | Managed agent service | Easy to deploy | Vendor lock-in |
| CrewAI | Multi-agent framework | Role-based agents | Newer, less mature |

### 6. Agent Failure Modes

```
HALLUCINATED ACTIONS:
  Agent: "I'll search the database for user_id=12345"
  Reality: There is no database connected.
  Fix: Validate tool availability before calling.

INFINITE LOOPS:
  Agent: search -> not found -> search again -> not found -> ...
  Fix: Maximum iteration count + stuck detection.

POOR PLANNING:
  Agent: Tries to solve step 5 before step 1.
  Fix: Explicit planning step before execution.

WRONG TOOL SELECTION:
  Agent: Uses "calculate" tool when "search" is needed.
  Fix: Clear tool descriptions + examples.

SCOPE CREEP:
  Agent: Asked to find a file, starts reorganizing the directory.
  Fix: Clear goal definition + action constraints.
```

### 7. Building Blocks of an Agent

```
┌─────────────────────────────────────┐
│             AGENT                   │
│                                     │
│  ┌──────────┐   ┌──────────┐       │
│  │   LLM    │   │  TOOLS   │       │
│  │ (Brain)  │   │ (Hands)  │       │
│  └────┬─────┘   └────┬─────┘       │
│       │              │              │
│  ┌────▼──────────────▼─────┐       │
│  │     ORCHESTRATOR        │       │
│  │  (Manages the loop)     │       │
│  └────┬────────────────────┘       │
│       │                             │
│  ┌────▼─────┐   ┌──────────┐       │
│  │  MEMORY  │   │ GUARDRAILS│      │
│  │ (State)  │   │ (Safety)  │      │
│  └──────────┘   └──────────┘       │
└─────────────────────────────────────┘
```

## Code Walkthrough

**Files:** `simple_agent.py`

This script builds a minimal but complete agent loop from scratch. The agent receives a task ("find the largest .py file in a directory"), has access to a list of tools (list_directory, read_file, get_file_size), and must decide which tool to use at each step. It runs the observe-think-act loop until it has enough information to answer, then produces a final response. The script prints every step of the loop so you can see the agent's reasoning process.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module11_agents_and_tools/step01_what_are_agents
python simple_agent.py
```

## Exercises

### Exercise 1: Add a Tool
Add a new tool to the agent: `count_lines(filepath)` that returns the number of lines in a file. Give the agent a new task: "Find the Python file with the most lines of code."

### Exercise 2: Error Handling
Modify the agent to handle tool failures gracefully. What happens if `read_file` is called on a non-existent file? The agent should observe the error and try a different approach.

### Exercise 3: Step Limit
Add a maximum step count (e.g., 10 steps). If the agent has not found the answer by then, it should report what it discovered so far and explain why it could not complete the task.

### Exercise 4: Multi-Step Task
Give the agent a more complex task: "Find all Python files, count their lines, and report which file has the most lines and how many." This requires multiple tool calls in sequence.

### Exercise 5: Agent Reflection
After the agent completes its task, add a "reflection" step where it evaluates its own performance: "Did I take unnecessary steps? Could I have solved this more efficiently?"

## Key Takeaway

An AI agent is fundamentally an LLM wrapped in a loop: observe the world, think about what to do, act using a tool, observe the result, and repeat until the goal is achieved. This simple pattern -- combined with the right tools and guardrails -- enables language models to accomplish complex, multi-step tasks in the real world. The key design challenges are tool selection (giving the agent the right capabilities), loop control (preventing infinite loops and scope creep), and error handling (recovering gracefully when actions fail).
