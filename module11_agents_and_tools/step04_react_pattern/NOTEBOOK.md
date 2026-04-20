# Step 04: The ReAct Pattern

## Prerequisites
- Understanding of agents (Step 01), function calling (Step 02), and tool use (Step 03)
- Chain-of-Thought prompting (Module 10, Step 03)
- Familiarity with how LLMs generate text sequentially

## The Big Idea

ReAct (Reasoning + Acting) is a prompting pattern where the model alternates between thinking and acting: it generates a reasoning trace (Thought), executes an action (Action), observes the result (Observation), and repeats. This interleaving of reasoning and action is more reliable than either pure reasoning (Chain-of-Thought without actions) or pure acting (tools without reasoning).

The key insight is that reasoning helps the agent plan its next action, and action results inform subsequent reasoning. Without reasoning traces, the agent blindly calls tools without explaining why. Without actions, the model reasons about what it would do but never gets real-world feedback. ReAct combines both: the Thought step lets the model plan and reflect, the Action step executes tools, and the Observation step grounds the next Thought in reality.

The pattern is elegant in its simplicity. You structure the conversation as: Thought (what I know and what I should do next) -> Action (the specific tool call) -> Observation (the tool's result) -> Thought (what I learned and what to do next) -> ... -> Final Answer. By using stop sequences (the model stops generating when it outputs "Action:"), you can inject real tool results between reasoning steps. This creates a tight feedback loop between the model's planning and the real world.

## Key Concepts

### 1. The ReAct Format

```
Question: What is the population of the country where the Eiffel Tower is located?

Thought 1: I need to find which country has the Eiffel Tower, then look up its population.
            The Eiffel Tower is in Paris, France. Let me search for France's population.
Action 1: search("population of France 2024")
Observation 1: France has a population of approximately 68.2 million as of 2024.

Thought 2: I found that France has about 68.2 million people. I can now answer.
Final Answer: The population of France (where the Eiffel Tower is located) is approximately 68.2 million.
```

### 2. Why Interleaving Helps

```
PURE REASONING (CoT only, no tools):
  "The Eiffel Tower is in France. France's population is... 
   about 67 million?"  <-- may hallucinate, no verification

PURE ACTING (tools only, no reasoning):
  Action: search("Eiffel Tower population")  <-- wrong query!
  The model didn't reason about what to search for.

ReAct (reasoning + acting):
  Thought: Need to find the country first, then its population.
  Action: search("population of France")  <-- correct query
  The reasoning step guides the action.
```

| Method | Accuracy (HotpotQA) | Why |
|--------|-------------------|-----|
| Standard prompting | ~29% | No reasoning, no tools |
| Chain-of-Thought | ~34% | Reasoning but may hallucinate facts |
| Act-only | ~25% | Tools but poor tool selection |
| ReAct | ~35% | Reasoning guides tool use, results ground reasoning |

### 3. ReAct vs Other Patterns

```
                    Has Reasoning?    Has Actions?
                    ──────────────    ────────────
Standard Prompt:        No                No
Chain-of-Thought:       Yes               No
Act-only Agent:         No                Yes
ReAct:                  Yes               Yes
```

### 4. Implementation with Stop Sequences

```python
# The model generates until it hits "Observation:"
# Then we inject the real tool result

prompt = "Thought: I should search for...\nAction: search('query')\nObservation:"
#                                                                  ↑ STOP HERE
# We execute search('query') and append the result:
prompt += " [real search result]\n"
# Then let the model continue generating the next Thought
```

### 5. Error Handling in ReAct

```
Thought 3: The search returned no results. I should try a different query.
Action 3: search("France population statistics 2024")
Observation 3: France: 68.17 million (2024 estimate, INSEE)

Thought 4: Now I have a reliable source. The population is 68.17 million.
```

The reasoning step lets the model reflect on failures and adapt.

### 6. ReAct Failure Modes

| Failure | Example | Mitigation |
|---------|---------|------------|
| Repetitive actions | Searches same query repeatedly | Track action history, detect loops |
| Premature answering | Gives answer without enough evidence | Require minimum observations |
| Over-reasoning | 10 thought steps before first action | Limit consecutive thoughts |
| Wrong tool selection | Uses calculator when search is needed | Better tool descriptions |
| Observation ignoring | Ignores tool result, follows prior belief | Explicitly reference observations |

### 7. ReAct Template

```
Answer the following question using the available tools.
Use this exact format:

Thought: [your reasoning about what to do next]
Action: [tool_name(arguments)]
Observation: [tool result - will be filled in automatically]
... (repeat Thought/Action/Observation as needed)
Thought: [I now have enough information to answer]
Final Answer: [your answer based on observations]

Available tools:
- search(query): Search for information
- calculate(expression): Evaluate a math expression
- lookup(term): Look up a definition

Question: [user's question]
```

## Code Walkthrough

**Files:** `react_agent.py`

This script implements the ReAct pattern from scratch. The model receives a question and alternates between generating Thoughts (reasoning), Actions (tool calls), and Observations (tool results) until it reaches a Final Answer. The script includes tools for search (simulated knowledge base), calculation, and lookup. It shows the full reasoning trace for each question, demonstrating how interleaving reasoning and action leads to better answers than either alone.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module11_agents_and_tools/step04_react_pattern
python react_agent.py
```

## Exercises

### Exercise 1: Loop Detection
Implement loop detection: if the agent calls the same action with the same arguments twice in a row, force it to try a different approach. Add a message like "You already tried this. Try a different action."

### Exercise 2: Confidence Tracking
After each Observation, have the agent rate its confidence (1-5) that it has enough information to answer. Only allow Final Answer when confidence is 4+.

### Exercise 3: ReAct vs Direct
Compare ReAct against direct prompting on 10 questions of varying difficulty. Track accuracy and the number of tool calls. At what difficulty level does ReAct start to outperform direct?

### Exercise 4: Thought Quality
Analyze the agent's Thought steps. Are they actually useful for planning, or just restating what happened? Try improving the system prompt to encourage more strategic thinking.

### Exercise 5: Multi-Hop Questions
Test with questions that require 3+ hops of reasoning: "What is the GDP per capita of the country that won the 2022 FIFA World Cup?" This requires: finding the winner -> finding the country -> finding GDP -> calculating per capita.

## Key Takeaway

ReAct is the most widely used pattern for building reliable tool-using agents because it combines the strengths of reasoning (Chain-of-Thought) and acting (tool use). The Thought step lets the model plan its next action and reflect on previous results. The Action step grounds reasoning in real data. The Observation step provides feedback that improves subsequent reasoning. The pattern is simple to implement (alternate text generation with tool execution using stop sequences) and dramatically reduces hallucination compared to pure reasoning or pure acting approaches.
