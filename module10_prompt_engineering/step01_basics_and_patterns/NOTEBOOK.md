# Step 01: Prompt Engineering Basics and Patterns

## Prerequisites
- Basic understanding of how LLMs generate text (token-by-token prediction)
- Familiarity with the transformer architecture (Module 02)
- Experience running inference with HuggingFace models (Module 04)

## The Big Idea

Prompt engineering is the art and science of crafting inputs to language models to get desired outputs. The same model can produce wildly different results depending on how you phrase your request. A vague prompt like "tell me about Python" might get a rambling essay, while a precise prompt like "List the top 5 Python libraries for data science with one-sentence descriptions in a markdown table" gets exactly what you need.

This matters because prompt engineering is often the highest-leverage skill in working with LLMs. Before you spend weeks fine-tuning a model, you can frequently get the behavior you want just by writing a better prompt. The difference between a novice and expert prompt can be the difference between a 40% and 90% task completion rate -- same model, same compute, just better instructions.

Think of it like giving directions to a brilliant but extremely literal assistant. They will do exactly what you ask, but "exactly what you ask" might not be "what you meant." Prompt engineering closes that gap by making your intent explicit, providing examples, setting constraints, and specifying output format.

## Key Concepts

### 1. Prompt Anatomy

Every prompt has components, even if some are implicit:

```
+--------------------------------------------------+
|  SYSTEM CONTEXT (optional)                       |
|  "You are a Python expert..."                    |
+--------------------------------------------------+
|  TASK INSTRUCTION                                |
|  "Analyze the following code for bugs"           |
+--------------------------------------------------+
|  INPUT / CONTEXT                                 |
|  "def add(a, b): return a - b"                   |
+--------------------------------------------------+
|  FORMAT SPECIFICATION (optional)                 |
|  "Return as JSON with fields: bug, fix, line"    |
+--------------------------------------------------+
|  CONSTRAINTS (optional)                          |
|  "Focus only on logic errors, not style"         |
+--------------------------------------------------+
|  EXAMPLES (optional)                             |
|  "Example: Input: ... Output: ..."               |
+--------------------------------------------------+
```

The more components you fill in, the more predictable your output.

### 2. Core Pattern: Direct Instruction

The simplest pattern. Tell the model exactly what to do:

```
Translate the following English text to French:
"The weather is beautiful today."
```

Keys to good direct instructions:
- Use imperative verbs: "Translate", "Summarize", "List", "Explain"
- Be specific about scope: "in 3 sentences" vs just "briefly"
- Specify what NOT to include: "Do not include code examples"

### 3. Core Pattern: Role Assignment

Assign a persona to shape the model's response style and expertise:

```
You are a senior Python developer with 15 years of experience.
Review the following code and identify potential issues.
```

| Role | Effect on Output |
|------|-----------------|
| "You are a teacher explaining to a 10-year-old" | Simple language, analogies |
| "You are a senior engineer" | Technical depth, best practices |
| "You are a concise technical writer" | Clean, structured, no fluff |
| "You are a creative fiction author" | Vivid language, narrative style |

### 4. Core Pattern: Structured Output

Tell the model exactly what format you want:

```
Extract the following fields from the text below:
- name: (string)
- age: (integer)
- occupation: (string)

Return as JSON. Example:
{"name": "Alice", "age": 30, "occupation": "Engineer"}
```

Without format specification, the model guesses -- and often guesses wrong.

### 5. Core Pattern: Step-by-Step Decomposition

Break complex tasks into explicit steps:

```
Analyze the customer review below. Follow these steps:
1. Identify the sentiment (positive/negative/mixed)
2. List the specific products mentioned
3. Rate the urgency of any complaints (1-5)
4. Suggest a response strategy
```

This works because LLMs process sequentially. Giving them a roadmap prevents them from jumping to conclusions or skipping aspects of the task.

### 6. Core Pattern: Constraints and Boundaries

Tell the model what NOT to do. Models tend to be verbose and eager to please:

```
Answer the question below.
- Use ONLY information from the provided context
- If the answer is not in the context, say "Not found"
- Do not speculate or use outside knowledge
- Keep your answer under 50 words
```

Common constraints: word/sentence limits, forbidden topics, required sources, confidence levels.

### 7. Core Pattern: Examples (Few-Shot)

Show the model what you want by example (covered in depth in Step 02):

```
Classify the sentiment of each review.

Review: "This product is amazing!" -> Positive
Review: "Terrible experience, waste of money" -> Negative
Review: "It's okay, nothing special" -> Neutral

Review: "I love the design but the battery dies fast" -> 
```

### 8. Common Mistakes

| Mistake | Example | Fix |
|---------|---------|-----|
| Too vague | "Tell me about AI" | "Explain 3 key differences between supervised and unsupervised learning" |
| No format spec | "Analyze this data" | "Analyze this data and return a markdown table with columns: metric, value, trend" |
| Contradictory instructions | "Be concise. Explain in detail." | Pick one: "Explain in 2-3 sentences" |
| Assuming context | "Fix the bug" (no code provided) | "Fix the bug in the following Python function: ..." |
| Kitchen sink | 500-word prompt for a simple task | Match prompt complexity to task complexity |
| No examples | "Format it correctly" | Show one example of correct format |

## Code Walkthrough

**Files:** `prompt_patterns.py`

This script demonstrates 8+ distinct prompt patterns using a local model loaded via HuggingFace transformers. For each pattern, it sends the same underlying question but framed differently, then prints the model's response so you can see how prompt structure changes output quality. The patterns covered are: direct instruction, role-based, structured output, step-by-step, constrained, example-based, comparative, and negative (what-not-to-do) prompting.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module10_prompt_engineering/step01_basics_and_patterns
python prompt_patterns.py
```

Note: This uses a small local model. Results are illustrative -- larger models show even more dramatic differences between prompt patterns.

## Exercises

### Exercise 1: Prompt Comparison
Take one of the 8 patterns from the code and write 3 variations of the prompt. Run all 3 and compare outputs. Which variation gives the best result? Why?

### Exercise 2: Prompt Debugging
Write an intentionally bad prompt (vague, no format, no examples). Then iteratively improve it through 3 revisions. Document what you changed at each step and how the output improved.

### Exercise 3: Pattern Combination
Combine 3+ patterns into a single prompt (e.g., role + structured output + constraints). Does combining patterns improve results? Is there a point of diminishing returns?

### Exercise 4: Domain Application
Pick a real task you do regularly (code review, email writing, data analysis). Write a prompt using at least 3 patterns from this step. Test it and iterate until you get consistent, high-quality output.

### Exercise 5: Prompt Length vs Quality
For the same task, write a 1-line prompt, a 5-line prompt, and a 15-line prompt. Compare outputs. Document the relationship between prompt specificity and output quality.

## Key Takeaway

Prompt engineering is not about tricks or magic words -- it is about being explicit and precise in your communication with a language model. The core patterns (direct instruction, role assignment, structured output, step-by-step, constraints, examples) can be combined and adapted for virtually any task. The most common failure mode is under-specifying: if you would not be satisfied with a random interpretation of your instructions, you need a more specific prompt.
