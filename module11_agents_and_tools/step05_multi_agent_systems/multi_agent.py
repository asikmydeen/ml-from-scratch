"""
Module 11, Step 05: Multi-Agent Systems
=========================================

Build a 3-agent system:
- Planner: Decomposes tasks into subtasks
- Worker: Executes subtasks
- Reviewer: Checks quality and provides feedback

Agents communicate through a shared message queue.

Requirements: transformers, torch
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional
from collections import deque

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
    max_new_tokens=400,
    do_sample=True,
    temperature=0.7,
    return_full_text=False,
)

print(f"Model loaded in {time.time() - start:.1f}s\n")


def generate(messages, max_tokens=400):
    result = generator(messages, max_new_tokens=max_tokens)
    return result[0]["generated_text"].strip()


# ─────────────────────────────────────────────────────────────────────
# Message System
# ─────────────────────────────────────────────────────────────────────

@dataclass
class Message:
    """A message between agents."""
    sender: str
    receiver: str
    msg_type: str  # task, result, review, feedback, revision
    content: str
    task_id: Optional[str] = None
    status: str = "pending"  # pending, in_progress, completed, rejected


class MessageQueue:
    """Shared message queue for agent communication."""

    def __init__(self):
        self.messages: list[Message] = []
        self.task_counter = 0

    def send(self, msg: Message):
        """Add a message to the queue."""
        self.messages.append(msg)
        print(f"  [{msg.sender} -> {msg.receiver}] ({msg.msg_type}) "
              f"Task:{msg.task_id or 'N/A'} Status:{msg.status}")

    def get_messages_for(self, receiver: str, msg_type: Optional[str] = None) -> list[Message]:
        """Get pending messages for a specific agent."""
        result = [m for m in self.messages
                  if m.receiver == receiver and m.status == "pending"]
        if msg_type:
            result = [m for m in result if m.msg_type == msg_type]
        return result

    def mark_processed(self, msg: Message):
        """Mark a message as processed."""
        msg.status = "processed"

    def next_task_id(self) -> str:
        self.task_counter += 1
        return f"T{self.task_counter:03d}"

    def summary(self):
        """Print a summary of all messages."""
        print(f"\n  Message Queue Summary ({len(self.messages)} total messages):")
        for m in self.messages:
            print(f"    [{m.sender}->{m.receiver}] {m.msg_type}: {m.content[:60]}... [{m.status}]")


# ─────────────────────────────────────────────────────────────────────
# Agent Definitions
# ─────────────────────────────────────────────────────────────────────

class PlannerAgent:
    """
    Planner: Decomposes a high-level task into subtasks.
    Sends task assignments to the Worker.
    """

    SYSTEM_PROMPT = """You are a Planner agent. Your job is to decompose high-level tasks into clear, actionable subtasks.

RULES:
1. Break the task into 2-4 focused subtasks
2. Each subtask should be independently completable
3. Order subtasks logically (dependencies first)
4. Be specific about what each subtask should produce

OUTPUT FORMAT (use this exactly):
SUBTASK 1: [clear description of what to do]
SUBTASK 2: [clear description of what to do]
SUBTASK 3: [clear description of what to do]

Keep each subtask description under 50 words."""

    def __init__(self, queue: MessageQueue):
        self.queue = queue
        self.name = "planner"

    def plan(self, task: str) -> list[str]:
        """Decompose a task into subtasks."""
        print(f"\n{'=' * 60}")
        print(f"PLANNER: Decomposing task")
        print(f"{'=' * 60}")
        print(f"  Task: {task}")

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": f"Decompose this task into subtasks:\n{task}"},
        ]

        response = generate(messages)
        print(f"  Plan:\n    {response[:400]}")

        # Parse subtasks
        subtasks = []
        for match in re.finditer(r'SUBTASK\s*\d+:\s*(.+?)(?=SUBTASK\s*\d+:|$)', response, re.DOTALL):
            subtask = match.group(1).strip()
            if subtask:
                subtasks.append(subtask)

        # Fallback: split by numbered lines
        if not subtasks:
            for line in response.split('\n'):
                line = line.strip()
                if line and re.match(r'^\d+[\.\):]', line):
                    subtasks.append(re.sub(r'^\d+[\.\):]\s*', '', line))

        # If still no subtasks, treat the whole response as one task
        if not subtasks:
            subtasks = [response[:200]]

        # Send subtasks to Worker
        for subtask in subtasks:
            task_id = self.queue.next_task_id()
            self.queue.send(Message(
                sender=self.name,
                receiver="worker",
                msg_type="task",
                content=subtask,
                task_id=task_id,
            ))

        print(f"  Dispatched {len(subtasks)} subtasks to Worker")
        return subtasks


class WorkerAgent:
    """
    Worker: Executes subtasks and produces results.
    """

    SYSTEM_PROMPT = """You are a Worker agent. Your job is to execute tasks and produce clear, detailed results.

RULES:
1. Focus only on the assigned task
2. Produce concrete, actionable output
3. Be thorough but concise
4. If the task asks you to write something, write it completely
5. Format your output clearly

Start your response with RESULT: and then provide your work."""

    def __init__(self, queue: MessageQueue):
        self.queue = queue
        self.name = "worker"

    def work(self) -> list[tuple[str, str]]:
        """Process all pending tasks and return results."""
        tasks = self.queue.get_messages_for(self.name, "task")
        results = []

        for task_msg in tasks:
            print(f"\n{'=' * 60}")
            print(f"WORKER: Executing {task_msg.task_id}")
            print(f"{'=' * 60}")
            print(f"  Task: {task_msg.content[:150]}")

            messages = [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": f"Execute this task:\n{task_msg.content}"},
            ]

            response = generate(messages)

            # Extract result
            result_match = re.search(r'RESULT:\s*(.+)', response, re.DOTALL)
            result = result_match.group(1).strip() if result_match else response

            print(f"  Result: {result[:200]}...")

            self.queue.mark_processed(task_msg)
            self.queue.send(Message(
                sender=self.name,
                receiver="reviewer",
                msg_type="result",
                content=result,
                task_id=task_msg.task_id,
            ))

            results.append((task_msg.task_id, result))

        return results

    def revise(self, task_id: str, original: str, feedback: str) -> str:
        """Revise work based on reviewer feedback."""
        print(f"\n{'=' * 60}")
        print(f"WORKER: Revising {task_id}")
        print(f"{'=' * 60}")
        print(f"  Feedback: {feedback[:150]}")

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Your previous work received feedback. Please revise.\n\n"
                f"ORIGINAL WORK:\n{original[:500]}\n\n"
                f"REVIEWER FEEDBACK:\n{feedback}\n\n"
                f"Please provide the improved version.\n"
                f"Start with RESULT:"
            )},
        ]

        response = generate(messages)
        result_match = re.search(r'RESULT:\s*(.+)', response, re.DOTALL)
        result = result_match.group(1).strip() if result_match else response

        print(f"  Revised: {result[:200]}...")
        return result


class ReviewerAgent:
    """
    Reviewer: Checks quality of Worker output and provides feedback.
    """

    SYSTEM_PROMPT = """You are a Reviewer agent. Your job is to evaluate work quality and provide constructive feedback.

EVALUATION CRITERIA:
1. Completeness: Does the result fully address the task?
2. Accuracy: Is the information correct?
3. Clarity: Is the result well-organized and clear?
4. Quality: Does it meet professional standards?

OUTPUT FORMAT (use this exactly):
VERDICT: APPROVE or REJECT
SCORE: [1-10]
FEEDBACK: [specific, actionable feedback]

Only REJECT if there are significant issues that must be fixed."""

    def __init__(self, queue: MessageQueue):
        self.queue = queue
        self.name = "reviewer"

    def review(self) -> list[dict]:
        """Review all pending results."""
        results = self.queue.get_messages_for(self.name, "result")
        reviews = []

        for result_msg in results:
            print(f"\n{'=' * 60}")
            print(f"REVIEWER: Evaluating {result_msg.task_id}")
            print(f"{'=' * 60}")

            messages = [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": (
                    f"Review this work:\n\n{result_msg.content[:800]}"
                )},
            ]

            response = generate(messages, max_tokens=200)
            print(f"  Review: {response[:200]}")

            # Parse verdict
            verdict_match = re.search(r'VERDICT:\s*(APPROVE|REJECT)', response, re.IGNORECASE)
            score_match = re.search(r'SCORE:\s*(\d+)', response)
            feedback_match = re.search(r'FEEDBACK:\s*(.+)', response, re.DOTALL)

            verdict = verdict_match.group(1).upper() if verdict_match else "APPROVE"
            score = int(score_match.group(1)) if score_match else 7
            feedback = feedback_match.group(1).strip() if feedback_match else "Acceptable work."

            review = {
                "task_id": result_msg.task_id,
                "verdict": verdict,
                "score": score,
                "feedback": feedback,
                "original_result": result_msg.content,
            }

            self.queue.mark_processed(result_msg)

            if verdict == "REJECT":
                self.queue.send(Message(
                    sender=self.name,
                    receiver="worker",
                    msg_type="feedback",
                    content=feedback,
                    task_id=result_msg.task_id,
                    status="pending",
                ))

            reviews.append(review)
            print(f"  Verdict: {verdict} (Score: {score}/10)")

        return reviews


# ─────────────────────────────────────────────────────────────────────
# Multi-Agent Orchestrator
# ─────────────────────────────────────────────────────────────────────

def run_multi_agent(task: str, max_revisions: int = 1):
    """
    Run the full multi-agent pipeline:
    1. Planner decomposes task
    2. Worker executes subtasks
    3. Reviewer evaluates results
    4. Worker revises if needed
    5. Final synthesis
    """
    print("\n" + "#" * 70)
    print(f"# MULTI-AGENT SYSTEM")
    print(f"# Task: {task}")
    print("#" * 70)

    # Initialize shared queue and agents
    queue = MessageQueue()
    planner = PlannerAgent(queue)
    worker = WorkerAgent(queue)
    reviewer = ReviewerAgent(queue)

    # Phase 1: PLANNING
    print("\n" + "~" * 50)
    print("PHASE 1: PLANNING")
    print("~" * 50)
    subtasks = planner.plan(task)

    # Phase 2: EXECUTION
    print("\n" + "~" * 50)
    print("PHASE 2: EXECUTION")
    print("~" * 50)
    results = worker.work()

    # Phase 3: REVIEW
    print("\n" + "~" * 50)
    print("PHASE 3: REVIEW")
    print("~" * 50)
    reviews = reviewer.review()

    # Phase 4: REVISION (if needed)
    final_results = {}
    for review in reviews:
        if review["verdict"] == "REJECT" and max_revisions > 0:
            print("\n" + "~" * 50)
            print(f"PHASE 4: REVISION for {review['task_id']}")
            print("~" * 50)
            revised = worker.revise(
                review["task_id"],
                review["original_result"],
                review["feedback"]
            )
            final_results[review["task_id"]] = revised
        else:
            final_results[review["task_id"]] = review["original_result"]

    # Phase 5: SYNTHESIS
    print("\n" + "~" * 50)
    print("PHASE 5: FINAL OUTPUT")
    print("~" * 50)

    print(f"\n  Task: {task}")
    print(f"  Subtasks: {len(subtasks)}")
    print(f"  Reviews: {len(reviews)}")
    approvals = sum(1 for r in reviews if r["verdict"] == "APPROVE")
    rejections = sum(1 for r in reviews if r["verdict"] == "REJECT")
    avg_score = sum(r["score"] for r in reviews) / max(len(reviews), 1)
    print(f"  Approved: {approvals}, Rejected: {rejections}")
    print(f"  Average score: {avg_score:.1f}/10")

    print(f"\n  Final Results:")
    for task_id, result in final_results.items():
        print(f"\n  [{task_id}]:")
        for line in result[:300].split('\n'):
            print(f"    {line}")

    # Show message queue summary
    queue.summary()

    return final_results


# ─────────────────────────────────────────────────────────────────────
# Run on example tasks
# ─────────────────────────────────────────────────────────────────────

# Task 1: Content creation
run_multi_agent(
    "Write a brief technical explanation of how hash tables work, "
    "including: what they are, how hashing works, how collisions are handled, "
    "and what the time complexity is for common operations."
)

# Task 2: Analysis task
run_multi_agent(
    "Analyze the pros and cons of microservices vs monolithic architecture "
    "for a startup building its first product. Include: scalability, "
    "development speed, operational complexity, and team size considerations."
)


# ─────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────

print(f"""

{'=' * 70}
SUMMARY: Multi-Agent System
{'=' * 70}

AGENTS WE BUILT:
  1. Planner  — decomposes tasks into subtasks
  2. Worker   — executes subtasks, produces results
  3. Reviewer — evaluates quality, provides feedback

COMMUNICATION:
  - Hub-and-spoke pattern (queue as central hub)
  - Typed messages (task, result, review, feedback)
  - Each message has sender, receiver, type, content, task_id

WORKFLOW:
  Plan -> Execute -> Review -> Revise (if needed) -> Synthesize

  Planner ──tasks──> Worker ──results──> Reviewer
                       ▲                    │
                       └──feedback──────────┘

KEY DESIGN DECISIONS:
  1. Shared message queue (vs direct agent-to-agent calls)
  2. Hub-and-spoke (vs peer-to-peer) for simplicity
  3. Review gate (vs auto-accept) for quality
  4. Limited revisions (vs infinite loops) for safety

WHAT MULTI-AGENT GIVES US:
  - Specialization: each agent is optimized for its role
  - Quality control: reviewer catches issues worker missed
  - Modularity: can swap/upgrade individual agents
  - Audit trail: message queue records all decisions

TRADEOFFS:
  - More LLM calls = higher cost and latency
  - Communication overhead (formatting/parsing messages)
  - Coordination complexity (who does what when)
  - Error propagation (bad plan = bad execution)

NEXT STEP: In step06, we'll build a complete production-quality
agent with planning, tools, memory, and error recovery.
""")
