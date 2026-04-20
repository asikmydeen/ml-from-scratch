# Step 04: Structured Outputs

## Prerequisites
- Prompt engineering basics and patterns (Step 01)
- Few-shot learning (Step 02)
- Familiarity with JSON, basic understanding of schemas

## The Big Idea

One of the most practically important prompt engineering challenges is getting language models to produce structured, machine-readable output. Models naturally generate free-form text, but real applications need JSON, XML, tables, or other precise formats that downstream code can parse. A response that is 99% correct JSON but has one missing comma is useless to a JSON parser.

There are several approaches to solving this, ranging from simple (prompt engineering + post-processing) to sophisticated (grammar-constrained decoding where the model is physically incapable of producing invalid tokens). The right approach depends on your reliability requirements: for a prototype, prompt engineering with retry logic may suffice. For production, you want schema validation with Pydantic models or grammar-constrained generation.

The key insight is that structured output is not just about formatting -- it is about making LLM outputs composable with the rest of your software stack. When a model reliably outputs valid JSON that matches a schema, you can pipe that output directly into your application logic, store it in a database, or pass it to another model. This is the foundation of reliable agentic systems and tool use.

## Key Concepts

### 1. The Structured Output Challenge

```
WHAT WE WANT:                      WHAT WE OFTEN GET:
{"name": "Alice", "age": 30}       Here's the JSON:
                                    {"name": "Alice", "age": 30}
                                    Let me know if you need anything else!

Or worse:
{"name": "Alice" "age": 30}        <-- missing comma, invalid JSON
{'name': 'Alice', 'age': 30}       <-- single quotes, invalid JSON
{name: Alice, age: 30}             <-- no quotes, invalid JSON
```

### 2. Prompt-Based Approaches

**Direct instruction:**
```
Return ONLY valid JSON. No explanation, no markdown, no extra text.
Output format: {"name": string, "age": integer, "city": string}
```

**Schema specification:**
```
Return JSON matching this exact schema:
{
  "name": {"type": "string", "description": "Full name"},
  "age": {"type": "integer", "minimum": 0},
  "city": {"type": "string", "description": "City of residence"}
}
```

**Example-based:**
```
Extract info as JSON. Example:
Input: "Bob is 25, lives in NYC"
Output: {"name": "Bob", "age": 25, "city": "NYC"}

Input: "Alice is 30, lives in London"
Output:
```

### 3. Post-Processing and Validation

Even with good prompts, always validate:

```
Step 1: Extract JSON from response
  - Strip markdown code fences (```json ... ```)
  - Find first { to last }
  - Handle common errors (trailing commas, single quotes)

Step 2: Parse JSON
  - json.loads() with error handling
  - Retry with cleaned string if parse fails

Step 3: Validate schema
  - Check required fields exist
  - Check types match expectations
  - Check value ranges/formats

Step 4: If validation fails, retry with error feedback
  - "Your previous output had invalid JSON: {error}.
     Please fix and return ONLY valid JSON."
```

### 4. Pydantic for Schema Validation

Pydantic models define expected structure and validate automatically:

```python
from pydantic import BaseModel, Field

class Person(BaseModel):
    name: str = Field(description="Full name")
    age: int = Field(ge=0, le=150)
    city: str = Field(description="City of residence")

# Parse and validate in one step
person = Person.model_validate_json('{"name": "Alice", "age": 30, "city": "London"}')
```

Benefits:
- Type checking (age must be int, not string)
- Range validation (age >= 0)
- Clear error messages ("age must be >= 0")
- Auto-generates JSON schema for the prompt

### 5. Grammar-Constrained Generation

The most reliable approach -- constrain the model at the token level:

```
Normal generation:
  Token options at each step: ANY token in vocabulary (~32,000)

Grammar-constrained:
  After '{"name": '  -> only " is allowed (start of string)
  After '"Alice"'     -> only , or } allowed
  After ','           -> only " allowed (next key must start)
```

Libraries that support this:
| Library | Approach | Works With |
|---------|----------|------------|
| `outlines` | Finite state machine on vocab | Any HF model |
| `guidance` | Token-level constraints | GPT, local models |
| `lmql` | Query language for LLMs | Various backends |
| `vllm` (guided decoding) | JSON schema enforcement | vLLM serving |

### 6. Common Output Formats

| Format | Use Case | Reliability |
|--------|----------|-------------|
| JSON | API responses, data extraction | Medium-High |
| Markdown table | Human-readable structured data | Medium |
| CSV | Tabular data for spreadsheets | Medium |
| XML | Legacy system integration | Medium |
| YAML | Configuration, readable format | Low (indentation sensitive) |
| Function calls | Tool use, API integration | High (model-specific) |

### 7. Failure Modes and Fixes

| Failure | Cause | Fix |
|---------|-------|-----|
| Extra text around JSON | Model adds explanation | "Return ONLY JSON" + extract between {} |
| Missing fields | Ambiguous input | Provide default values in schema |
| Wrong types | "30" instead of 30 | Post-process: convert strings to ints |
| Hallucinated fields | Model adds extra keys | Validate against schema, strip extras |
| Truncated JSON | Output too long | Increase max_tokens, simplify schema |
| Nested object errors | Complex schemas | Few-shot with nested examples |

## Code Walkthrough

**Files:** `structured_output.py`

This script demonstrates four approaches to getting structured output:
1. **Prompt-only** -- using careful instructions to request JSON
2. **Pydantic validation** -- parsing model output and validating against a schema
3. **Retry with feedback** -- when validation fails, feeding the error back to the model
4. **Extraction pipeline** -- extracting structured data from unstructured text descriptions

For each approach, it shows the raw model output, the parsing/validation step, and the final result.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module10_prompt_engineering/step04_structured_outputs
python structured_output.py
```

## Exercises

### Exercise 1: Schema Complexity
Start with a simple 3-field JSON schema. Gradually add: nested objects, arrays, optional fields, enum values. At what point does the model start making errors? What prompt techniques help?

### Exercise 2: Error Recovery
Intentionally create situations where the model produces invalid JSON. Implement a retry loop that: (a) catches the error, (b) sends the error message back to the model, (c) gets a corrected response. How many retries are typically needed?

### Exercise 3: Multiple Formats
For the same extraction task, get the model to output: JSON, markdown table, CSV, and XML. Which format does the model produce most reliably? Why?

### Exercise 4: Batch Extraction
Give the model a paragraph with 5 different entities. Extract all 5 into a JSON array. Compare single-prompt extraction vs extracting one at a time. Which is more accurate?

### Exercise 5: Real-World Extraction
Find a real web page or document (a job listing, a recipe, a product page). Design a schema for the structured data you want to extract. Use the techniques from this step to extract it reliably.

## Key Takeaway

Getting reliable structured output from language models requires a layered approach: clear prompt instructions set the expectation, few-shot examples demonstrate the format, post-processing handles common errors, Pydantic validation catches schema violations, and grammar-constrained generation provides the ultimate guarantee. For production systems, always validate model output against a schema rather than trusting the model to be perfectly formatted every time.
