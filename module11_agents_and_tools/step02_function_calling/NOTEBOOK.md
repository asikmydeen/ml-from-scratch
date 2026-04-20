# Step 02: Function Calling

## Prerequisites
- Understanding of AI agents and the agent loop (Step 01)
- Basic prompt engineering (Module 10)
- Familiarity with JSON and JSON Schema

## The Big Idea

Function calling is the mechanism by which language models output structured requests to execute specific functions rather than generating free-form text. Instead of the model saying "I would search the database for users named Alice," the model outputs a structured call like `{"function": "search_database", "arguments": {"name": "Alice", "limit": 10}}` that your code can directly execute.

This is a fundamental upgrade from the regex-based action parsing in Step 01. With function calling, the model has been trained (or prompted) to understand function schemas -- it knows that `search_database` takes a `name` parameter (string) and an optional `limit` parameter (integer). It produces valid, structured output that requires no fragile text parsing. This is what makes reliable tool use possible.

The function calling flow is a structured conversation: you define available functions as JSON schemas, the user asks a question, the model decides which function to call (if any), your code executes the function with the provided arguments, you feed the result back to the model, and the model generates a natural language response incorporating the function result. This pattern is now the standard approach used by OpenAI, Anthropic, Google, and open-source models for tool use.

## Key Concepts

### 1. Function Calling Flow

```
Step 1: DEFINE functions (developer provides schemas)
  ┌─────────────────────────────────────────┐
  │ get_weather(city: str) -> str           │
  │ search_database(query: str) -> list     │
  │ calculate(expression: str) -> float     │
  └─────────────────────────────────────────┘

Step 2: USER asks a question
  "What's the weather like in London?"

Step 3: MODEL selects a function + arguments
  {"function": "get_weather", "arguments": {"city": "London"}}

Step 4: CODE executes the function
  result = get_weather("London")
  -> "London: 15°C, cloudy, light rain"

Step 5: RESULT fed back to model
  Function result: "London: 15°C, cloudy, light rain"

Step 6: MODEL generates final response
  "The weather in London is 15°C with cloudy skies and light rain."
```

### 2. Function Schemas (JSON Schema)

Functions are described using JSON Schema format:

```json
{
  "name": "get_weather",
  "description": "Get current weather for a city",
  "parameters": {
    "type": "object",
    "properties": {
      "city": {
        "type": "string",
        "description": "City name, e.g., 'London'"
      },
      "units": {
        "type": "string",
        "enum": ["celsius", "fahrenheit"],
        "description": "Temperature units"
      }
    },
    "required": ["city"]
  }
}
```

Key schema elements:
| Element | Purpose | Example |
|---------|---------|---------|
| `name` | Function identifier | "get_weather" |
| `description` | When to use this function | "Get current weather..." |
| `parameters` | Argument structure | JSON Schema object |
| `required` | Mandatory arguments | ["city"] |
| `enum` | Allowed values | ["celsius", "fahrenheit"] |

### 3. When the Model Should NOT Call Functions

Not every query needs a function call. The model must decide:

```
"What's the weather in London?"
  -> Call get_weather (needs real-time data)

"What is weather?"
  -> No function call (general knowledge question)

"Calculate 15 * 23"
  -> Call calculate (precise computation)

"What is multiplication?"
  -> No function call (conceptual question)
```

Good function descriptions help the model make this decision.

### 4. Parallel Function Calling

Some queries need multiple function calls:

```
User: "Compare the weather in London and Tokyo"

Model output:
  Call 1: get_weather(city="London")
  Call 2: get_weather(city="Tokyo")

Both execute in parallel. Results fed back together.

Model: "London is 15°C and rainy, while Tokyo is 22°C and sunny."
```

### 5. Function Calling vs Prompt-Based Tool Use

| Aspect | Function Calling | Prompt-Based (Step 01) |
|--------|-----------------|----------------------|
| Output format | Structured JSON | Free text, needs parsing |
| Reliability | High (trained behavior) | Medium (prompt-dependent) |
| Argument types | Type-checked by schema | Untyped strings |
| Error handling | Schema validation | Regex failures |
| Model support | Specific models | Any model |
| Setup complexity | Define schemas | Write prompt instructions |

### 6. Simulating Function Calling with Open Models

Not all models support native function calling. You can simulate it:

```
System prompt:
"You have access to these functions:
 [function schemas here]

When you need to call a function, respond with ONLY:
FUNCTION_CALL: {"name": "...", "arguments": {...}}

When you have the final answer (after seeing function results),
respond normally with text."
```

This is less reliable than native support but works with any model.

## Code Walkthrough

**Files:** `function_calling.py`

This script defines 3 functions (get_weather, search_database, calculate), provides their schemas to a model, and shows the model choosing the right function for different queries. It executes the selected function, feeds the result back, and shows the model's final response. The script demonstrates both single-function and multi-function scenarios.

## How to Run

```bash
cd ~/learning/ml-from-scratch/module11_agents_and_tools/step02_function_calling
python function_calling.py
```

## Exercises

### Exercise 1: Add a New Function
Add a `convert_currency(amount, from_currency, to_currency)` function with a proper schema. Test that the model calls it correctly for "Convert 100 USD to EUR."

### Exercise 2: Ambiguous Queries
Test with queries that could match multiple functions: "What's 72 degrees in Celsius?" (weather or calculate?). How does the model decide? Can you improve the function descriptions to help?

### Exercise 3: Chained Functions
Create a scenario where the output of one function must be passed to another: "Get the weather in London and calculate the temperature in Fahrenheit." Implement the chaining logic.

### Exercise 4: Error Handling
What happens when the model calls a function with invalid arguments? Implement proper error handling that feeds the error back to the model so it can self-correct.

### Exercise 5: Function Discovery
Give the model 10 functions but ask a question that needs only 1. Can the model correctly identify the right function even with many options? At what point does too many functions confuse the model?

## Key Takeaway

Function calling transforms language models from text generators into reliable tool users. By defining function schemas in JSON Schema format, you give the model a structured vocabulary for actions -- it knows what functions exist, what arguments they take, and when to use them. This eliminates the fragile regex parsing of prompt-based tool use and is the foundation of every production agent system. The pattern is simple: define schemas, let the model choose, execute the function, feed back the result.
