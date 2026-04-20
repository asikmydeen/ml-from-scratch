# Step 06: Build a Complete Agent

## Prerequisites
- All previous steps in Module 11 (agents, function calling, tools, ReAct, multi-agent)
- Prompt engineering from Module 10
- Comfort with Python classes and error handling

## The Big Idea

This step brings everything together into a production-quality agent. A real-world agent is not just a model with tools -- it is a system with five key components: planning (breaking goals into steps), tools (interacting with the world), memory (remembering what happened), error recovery (handling failures gracefully), and guardrails (preventing harmful actions). Each component is essential, and the agent's quality is limited by its weakest component.

The planning component is often underestimated. Without explicit planning, agents tend to thrash -- jumping between actions without a clear strategy. A good agent first creates a plan (a list of steps to achieve the goal), then executes the plan step by step, checking progress along the way. If a step fails or produces unexpected results, the agent revises the plan rather than blindly retrying.

Error recovery is what separates toy agents from production agents. Real-world tools fail: APIs return errors, files don't exist, calculations produce unexpected results. A production agent has retry logic (try again for transient failures), fallback tools (use an alternative when the primary tool fails), and escalation (ask the user for help when all automated approaches fail). Combined with memory (so the agent doesn't repeat the same mistakes) and guardrails (so the agent doesn't take harmful actions), these components form the "agent stack" that powers every serious AI agent system.

## Key Concepts

### 1. The Agent Stack

```
┌─────────────────────────────────────────┐
│              USER INTERFACE             │
│         (Task input, results)           │
├─────────────────────────────────────────┤
│              GUARDRAILS                 │
│    (Safety checks, output validation)   │
├─────────────────────────────────────────┤
│            ORCHESTRATOR                 │
│     (Plan → Execute → Verify loop)      │
├──────────┬──────────┬───────────────────┤
│ PLANNER  │  MEMORY  │  ERROR RECOVERY   │
│ (Task    │ (Short + │  (Retry, fallback │
│  decomp) │  Long)   │   escalation)     │
├──────────┴──────────┴───────────────────┤
│                TOOLS                    │
│  [search] [calc] [code] [file] [write]  │
├─────────────────────────────────────────┤
│              LLM (Brain)                │
└─────────────────────────────────────────┘
```

### 2. Planning and Decomposition

```
USER: "Analyze this CSV file and create a summary report"

PLANNER creates:
  Step 1: Read the CSV file to understand its structure
  Step 2: Calculate key statistics (mean, median, max, min)
  Step 3: Identify trends or patterns
  Step 4: Write a summary report with findings

Each step has:
  - Description (what to do)
  - Required tools (which tools are needed)
  - Expected output (what success looks like)
  - Dependencies (which prior steps must complete first)
```

### 3. Memory Architecture

```
SHORT-TERM MEMORY (conversation):
  - Current task and plan
  - Tool call history and results
  - Reasoning traces
  - Lives in the prompt context
  - Lost when context window fills up

LONG-TERM MEMORY (persistent):
  - Past task summaries
  - Learned facts and preferences
  - Error patterns and solutions
  - Stored in a database or file
  - Survives across sessions
```

### 4. Error Recovery Strategies

| Strategy | When to Use | Example |
|----------|-------------|---------|
| Retry | Transient failures | Network timeout → try again |
| Retry with modification | Same error twice | Different search query |
| Fallback tool | Primary tool unavailable | Calculator fails → code executor |
| Plan revision | Step impossible | Skip step, add alternative |
| Context gathering | Insufficient info | Search for more context |
| Escalation | All automated approaches fail | Ask user for guidance |

### 5. Guardrails

```
INPUT GUARDRAILS:
  - Reject harmful requests
  - Validate task is within scope
  - Check required permissions

ACTION GUARDRAILS:
  - Confirm dangerous actions with user
  - Rate-limit tool calls
  - Validate tool arguments before execution

OUTPUT GUARDRAILS:
  - Check for PII/sensitive data in outputs
  - Validate output format
  - Verify factual claims against sources
```

### 6. Agent Evaluation Metrics

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| Task completion rate | % of tasks fully completed | > 80% |
| Steps to completion | Average tool calls per task | < 10 |
| Error recovery rate | % of errors handled without human | > 90% |
| Plan accuracy | % of plan steps that execute without revision | > 70% |
| Hallucination rate | % of unsupported claims | < 5% |

### 7. Design Patterns for Production Agents

```
CHECKPOINT PATTERN:
  Save state after each step so the agent can resume if interrupted.

OBSERVABILITY PATTERN:
  Log every decision, tool call, and result for debugging.

CIRCUIT BREAKER:
  If the same tool fails 3 times, stop trying and escalate.

HUMAN-IN-THE-LOOP:
  Pause and ask for human input at critical decision points.

REFLECTION PATTERN:
  After task completion, agent evaluates its own performance
  and identifies what could be improved.
```

## Code Walkthrough

**Files:** `complete_agent.py`

This script builds a full-featured agent with all five components: task planning (decomposes goals into ordered steps), 5+ tools (search, calculate, code_execute, file_read, file_write), conversation memory (tracks all interactions), error handling with retries and fallbacks, and final answer synthesis. The agent is tested on 3 different tasks to demonstrate versatility.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module11_agents_and_tools/step06_build_an_agent
python complete_agent.py
```

## Exercises

### Exercise 1: Add Long-Term Memory
Implement persistent memory: after each task, save a summary to a JSON file. Before starting a new task, load past summaries and include relevant ones in the prompt.

### Exercise 2: Guardrails Implementation
Add input guardrails: the agent should refuse tasks that involve harmful content, personal data, or actions outside its scope. Implement output guardrails that check for sensitive information before returning results.

### Exercise 3: Plan Revision
Make the agent revise its plan when a step fails. Instead of just retrying, the agent should create an alternative step that achieves the same goal through a different approach.

### Exercise 4: Evaluation Framework
Build an evaluation suite: define 10 tasks with expected outcomes. Run the agent on all 10 and compute: completion rate, average steps, error recovery rate, and result quality (scored by the model itself).

### Exercise 5: Agent Reflection
After task completion, add a reflection step where the agent reviews its performance: "What went well? What could I have done more efficiently? What would I do differently next time?" Store these reflections in long-term memory.

## Key Takeaway

A production-quality agent is a system, not just a model with tools. The five essential components -- planning, tools, memory, error recovery, and guardrails -- work together to create reliable, capable AI agents. Planning prevents thrashing, tools enable real-world interaction, memory prevents repeated mistakes, error recovery handles the inevitable failures, and guardrails ensure safety. Building each component well, and connecting them through a clean orchestrator, is the difference between a demo agent and one that can handle real-world tasks reliably.
