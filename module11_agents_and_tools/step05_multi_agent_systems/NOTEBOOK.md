# Step 05: Multi-Agent Systems

## Prerequisites
- AI agents and the agent loop (Step 01)
- Function calling and tool use (Steps 02-03)
- The ReAct pattern (Step 04)

## The Big Idea

A multi-agent system is multiple AI agents working together, each with a specialized role, communicating through a shared protocol to accomplish tasks that would be too complex for any single agent. Just as a software team has a project manager, developers, and QA testers, a multi-agent system has a planner that decomposes tasks, workers that execute subtasks, and reviewers that check quality.

The motivation is specialization. A single agent trying to plan, write code, review code, and write tests simultaneously tends to do all of them poorly. But a planner agent that only plans can create better plans. A coder agent that only codes can write better code. A reviewer agent that only reviews can catch more bugs. By separating concerns into specialized agents, the overall system quality improves -- just like it does in human organizations.

Communication between agents is the key design challenge. Agents need a shared language: message formats, task descriptions, result formats, and status updates. They also need coordination: who works on what, in what order, and what happens when one agent fails. The main communication patterns are hub-and-spoke (one coordinator dispatches to workers), peer-to-peer (agents talk directly to each other), and hierarchical (managers delegate to subordinates who delegate further). Modern frameworks like AutoGen, CrewAI, and LangGraph provide abstractions for these patterns.

## Key Concepts

### 1. Communication Patterns

```
HUB-AND-SPOKE:
  Coordinator dispatches tasks to specialized workers.
  All communication flows through the coordinator.

         ┌──────────┐
         │Coordinator│
         └──┬──┬──┬──┘
           │  │  │
    ┌──────┘  │  └──────┐
    ▼         ▼         ▼
  Agent A   Agent B   Agent C

PEER-TO-PEER:
  Agents communicate directly with each other.
  Flexible but can be chaotic.

  Agent A <──> Agent B
    ▲              ▲
    │              │
    └──> Agent C <─┘

HIERARCHICAL:
  Manager delegates to sub-managers who delegate to workers.
  Scalable for large tasks.

       ┌────────┐
       │ Manager │
       └──┬───┬──┘
          │   │
    ┌─────┘   └─────┐
    ▼               ▼
  Lead A          Lead B
  ┌┴─┐           ┌┴─┐
  W1 W2           W3 W4
```

### 2. Agent Roles

| Role | Responsibility | Input | Output |
|------|---------------|-------|--------|
| Planner | Decompose task into subtasks | High-level goal | Ordered task list |
| Worker | Execute a specific subtask | Task description | Task result |
| Reviewer | Check quality of completed work | Worker output | Feedback/approval |
| Researcher | Gather context and information | Topic/question | Research summary |
| Synthesizer | Combine results into final output | All subtask results | Final deliverable |

### 3. Shared Message Format

```json
{
  "from": "planner",
  "to": "worker_1",
  "type": "task_assignment",
  "content": {
    "task_id": "T001",
    "description": "Write a function to parse CSV files",
    "context": "Part of the data pipeline project",
    "constraints": ["Handle UTF-8", "Support quoted fields"],
    "deadline": null
  },
  "priority": "high",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### 4. Conflict Resolution

When agents disagree:

```
MAJORITY VOTE:
  3 reviewers: 2 say "approve", 1 says "reject"
  -> Approved (majority wins)

AUTHORITY HIERARCHY:
  Worker says "done", Reviewer says "needs changes"
  -> Reviewer overrides (higher authority)

DEBATE PATTERN:
  Agent A argues for approach X
  Agent B argues for approach Y
  Coordinator evaluates both arguments
  -> Coordinator decides based on strength of arguments
```

### 5. Shared State / Memory

```
┌─────────────────────────────────────────────┐
│           SHARED MESSAGE QUEUE              │
│                                             │
│  [Task 1: assigned -> worker_1]             │
│  [Task 2: completed -> pending_review]      │
│  [Task 3: unassigned]                       │
│  [Review 1: feedback for worker_1]          │
│                                             │
│  All agents read from and write to this     │
│  queue. Coordinator manages ordering.       │
└─────────────────────────────────────────────┘
```

### 6. Real-World Multi-Agent Frameworks

| Framework | Pattern | Key Feature |
|-----------|---------|-------------|
| AutoGen (Microsoft) | Conversational agents | Flexible agent chat |
| CrewAI | Role-based crews | Simple role definitions |
| LangGraph | Graph-based workflows | State machines, checkpointing |
| OpenAI Swarm | Lightweight handoffs | Minimal framework |
| MetaGPT | Software team simulation | SOP-driven agents |

### 7. When to Use Multi-Agent

```
SINGLE AGENT is better when:
  - Task is simple and focused
  - No need for quality checks
  - Low latency requirement
  - Limited compute budget

MULTI-AGENT is better when:
  - Task has distinct subtasks requiring different skills
  - Quality review is important
  - Parallel execution would save time
  - Task benefits from multiple perspectives (debate)
  - Complex planning + execution + verification needed
```

## Code Walkthrough

**Files:** `multi_agent.py`

This script builds a 3-agent system from scratch:
- **Planner** -- receives a high-level task and breaks it into subtasks
- **Worker** -- executes each subtask and produces results
- **Reviewer** -- checks each result for quality and provides feedback

The agents communicate through a shared message queue. The Planner decomposes the task, the Worker executes subtasks one at a time, and the Reviewer evaluates each result. If the Reviewer rejects a result, the Worker revises it. The script demonstrates the full lifecycle on a concrete task.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module11_agents_and_tools/step05_multi_agent_systems
python multi_agent.py
```

## Exercises

### Exercise 1: Add a Researcher Agent
Add a 4th agent -- Researcher -- that gathers background information before the Worker starts a subtask. The Planner assigns research tasks alongside work tasks.

### Exercise 2: Parallel Workers
Modify the system so 2 Workers can operate in parallel on independent subtasks. Implement the coordination logic to prevent them from working on the same subtask.

### Exercise 3: Debate Pattern
Implement a debate between 2 agents: one argues FOR a particular approach, the other argues AGAINST. A judge agent evaluates both arguments and decides.

### Exercise 4: Agent Failure
What happens when the Worker fails on a subtask? Implement retry logic: Worker gets 2 attempts, then if still failing, Planner reassigns or modifies the subtask.

### Exercise 5: Metrics
Add metrics tracking: how many messages are exchanged, how many subtasks are completed on first attempt vs requiring revision, total time. Optimize the system to reduce unnecessary message round-trips.

## Key Takeaway

Multi-agent systems improve on single agents by applying the software engineering principle of separation of concerns: specialized agents do their specific job better than one generalist agent trying to do everything. The key design decisions are choosing the right communication pattern (hub-and-spoke for most tasks), defining clear agent roles with specific inputs and outputs, and implementing a shared message format that all agents understand. The tradeoff is complexity: multi-agent systems have more moving parts and communication overhead, so they should be used when the task genuinely benefits from specialization.
