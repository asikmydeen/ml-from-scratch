"""
Module 11, Step 02: Function Calling
=====================================

Define functions with schemas, let the model choose which to call,
execute the function, feed results back to the model.

Demonstrates:
- Function schema definition (JSON Schema format)
- Model selecting the right function for a query
- Executing functions and feeding results back
- Handling queries that don't need function calls

Requirements: transformers, torch
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import json
import re
import time
import math
import ast
import operator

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
    max_new_tokens=300,
    do_sample=False,
    return_full_text=False,
)

print(f"Model loaded in {time.time() - start:.1f}s\n")


def generate(messages, max_tokens=300):
    result = generator(messages, max_new_tokens=max_tokens)
    return result[0]["generated_text"].strip()


# ─────────────────────────────────────────────────────────────────────
# Step 1: Define functions and their implementations
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("DEFINING FUNCTIONS AND SCHEMAS")
print("=" * 70)

# ── Function 1: Weather ──

def get_weather(city: str, units: str = "celsius") -> str:
    """Simulated weather lookup."""
    # In a real app, this would call a weather API
    weather_data = {
        "london": {"temp_c": 15, "condition": "cloudy with light rain", "humidity": 78},
        "tokyo": {"temp_c": 22, "condition": "sunny and clear", "humidity": 55},
        "new york": {"temp_c": 8, "condition": "windy and cold", "humidity": 65},
        "sydney": {"temp_c": 28, "condition": "warm and sunny", "humidity": 45},
        "paris": {"temp_c": 18, "condition": "partly cloudy", "humidity": 60},
    }

    city_lower = city.lower()
    if city_lower not in weather_data:
        return json.dumps({"error": f"Weather data not available for '{city}'"})

    data = weather_data[city_lower]
    temp = data["temp_c"]
    if units == "fahrenheit":
        temp = temp * 9 / 5 + 32

    return json.dumps({
        "city": city,
        "temperature": temp,
        "units": units,
        "condition": data["condition"],
        "humidity": data["humidity"],
    })


WEATHER_SCHEMA = {
    "name": "get_weather",
    "description": "Get the current weather for a specific city. Use this when the user asks about weather conditions, temperature, or climate in a particular location.",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "The city name, e.g., 'London', 'Tokyo', 'New York'"
            },
            "units": {
                "type": "string",
                "enum": ["celsius", "fahrenheit"],
                "description": "Temperature units. Default: celsius"
            }
        },
        "required": ["city"]
    }
}


# ── Function 2: Database Search ──

def search_database(query: str, limit: int = 5) -> str:
    """Simulated database search."""
    # Simulated product database
    products = [
        {"id": 1, "name": "Laptop Pro X", "category": "electronics", "price": 1299.99, "rating": 4.5},
        {"id": 2, "name": "Wireless Mouse", "category": "electronics", "price": 29.99, "rating": 4.2},
        {"id": 3, "name": "Standing Desk", "category": "furniture", "price": 599.00, "rating": 4.7},
        {"id": 4, "name": "Mechanical Keyboard", "category": "electronics", "price": 149.99, "rating": 4.8},
        {"id": 5, "name": "Monitor 27 inch", "category": "electronics", "price": 449.99, "rating": 4.3},
        {"id": 6, "name": "Desk Lamp LED", "category": "furniture", "price": 45.00, "rating": 4.1},
        {"id": 7, "name": "USB Hub", "category": "electronics", "price": 24.99, "rating": 3.9},
        {"id": 8, "name": "Ergonomic Chair", "category": "furniture", "price": 799.00, "rating": 4.6},
    ]

    query_lower = query.lower()
    results = [p for p in products if query_lower in p["name"].lower() or query_lower in p["category"].lower()]
    return json.dumps({"query": query, "results": results[:limit], "total_found": len(results)})


SEARCH_SCHEMA = {
    "name": "search_database",
    "description": "Search the product database for items matching a query. Use when the user asks about products, inventory, or wants to find items.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query to match against product names and categories"
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of results to return. Default: 5"
            }
        },
        "required": ["query"]
    }
}


# ── Function 3: Calculator ──

# Safe math evaluator using AST parsing (no eval)
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

SAFE_FUNCTIONS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "pow": pow,
    "min": min,
    "max": max,
}

SAFE_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
}


def safe_eval_expr(node):
    """Safely evaluate an AST expression node (no arbitrary code execution)."""
    if isinstance(node, ast.Expression):
        return safe_eval_expr(node.body)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value)}")
    elif isinstance(node, ast.Name):
        if node.id in SAFE_CONSTANTS:
            return SAFE_CONSTANTS[node.id]
        raise ValueError(f"Unknown variable: {node.id}")
    elif isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        left = safe_eval_expr(node.left)
        right = safe_eval_expr(node.right)
        return SAFE_OPERATORS[op_type](left, right)
    elif isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        operand = safe_eval_expr(node.operand)
        return SAFE_OPERATORS[op_type](operand)
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in SAFE_FUNCTIONS:
            args = [safe_eval_expr(arg) for arg in node.args]
            return SAFE_FUNCTIONS[node.func.id](*args)
        raise ValueError(f"Unsupported function call")
    else:
        raise ValueError(f"Unsupported expression type: {type(node).__name__}")


def calculate(expression: str) -> str:
    """Safe math expression evaluator using AST parsing."""
    try:
        tree = ast.parse(expression, mode='eval')
        result = safe_eval_expr(tree)
        return json.dumps({"expression": expression, "result": result})
    except Exception as e:
        return json.dumps({"expression": expression, "error": str(e)})


CALCULATE_SCHEMA = {
    "name": "calculate",
    "description": "Evaluate a mathematical expression. Use for arithmetic, trigonometry, or any math calculation the user requests.",
    "parameters": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Mathematical expression to evaluate, e.g., '15 * 23 + 7', 'sqrt(144)', 'pi * 5**2'"
            }
        },
        "required": ["expression"]
    }
}

# ── Function Registry ──

FUNCTION_REGISTRY = {
    "get_weather": {"function": get_weather, "schema": WEATHER_SCHEMA},
    "search_database": {"function": search_database, "schema": SEARCH_SCHEMA},
    "calculate": {"function": calculate, "schema": CALCULATE_SCHEMA},
}

print("\nRegistered functions:")
for name, info in FUNCTION_REGISTRY.items():
    print(f"  - {name}: {info['schema']['description'][:60]}...")
print()


# ─────────────────────────────────────────────────────────────────────
# Step 2: Build the function calling system
# ─────────────────────────────────────────────────────────────────────

def build_function_system_prompt():
    """Create a system prompt that teaches function calling."""
    schemas = [info["schema"] for info in FUNCTION_REGISTRY.values()]
    schema_str = json.dumps(schemas, indent=2)

    return f"""You are a helpful assistant with access to functions.

AVAILABLE FUNCTIONS:
{schema_str}

INSTRUCTIONS:
1. When the user's question requires real data (weather, products, calculations),
   call the appropriate function.
2. To call a function, respond with EXACTLY this JSON format and nothing else:
   FUNCTION_CALL: {{"name": "function_name", "arguments": {{"arg1": "value1"}}}}
3. If the user's question can be answered from your knowledge (no function needed),
   just respond normally with text.
4. After receiving a function result, incorporate it into a natural response.
5. Only call ONE function at a time."""


def parse_function_call(response):
    """Extract function call from model response."""
    # Look for FUNCTION_CALL: {...}
    match = re.search(r'FUNCTION_CALL:\s*(\{[^}]+\})', response)
    if match:
        try:
            call = json.loads(match.group(1))
            return call.get("name"), call.get("arguments", {})
        except json.JSONDecodeError:
            pass

    # Look for JSON object with "name" and "arguments"
    match = re.search(r'\{[^{]*"name"\s*:\s*"(\w+)"[^}]*"arguments"\s*:\s*(\{[^}]+\})[^}]*\}', response)
    if match:
        name = match.group(1)
        try:
            args = json.loads(match.group(2))
            return name, args
        except json.JSONDecodeError:
            pass

    return None, None


def execute_function(name, arguments):
    """Execute a function from the registry."""
    if name not in FUNCTION_REGISTRY:
        return json.dumps({"error": f"Unknown function: {name}"})

    func = FUNCTION_REGISTRY[name]["function"]
    try:
        result = func(**arguments)
        return result
    except TypeError as e:
        return json.dumps({"error": f"Invalid arguments for {name}: {str(e)}"})
    except Exception as e:
        return json.dumps({"error": f"Function {name} failed: {str(e)}"})


def function_calling_pipeline(user_query):
    """
    Complete function calling pipeline:
    1. Send query to model with function schemas
    2. If model calls a function, execute it
    3. Feed result back to model for final response
    """
    print(f"\n{'─' * 60}")
    print(f"USER: {user_query}")
    print(f"{'─' * 60}")

    system_prompt = build_function_system_prompt()

    # Step 1: Ask model what to do
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
    ]

    response = generate(messages)
    print(f"\nMODEL (step 1): {response[:200]}")

    # Step 2: Check if model wants to call a function
    func_name, func_args = parse_function_call(response)

    if func_name is None:
        # Model responded directly (no function call needed)
        print(f"\n  -> No function call. Direct response.")
        print(f"  FINAL: {response[:300]}")
        return response

    print(f"\n  -> Function call detected: {func_name}({json.dumps(func_args)})")

    # Step 3: Execute the function
    result = execute_function(func_name, func_args)
    print(f"  -> Function result: {result[:200]}")

    # Step 4: Feed result back to model
    messages.append({"role": "assistant", "content": response})
    messages.append({"role": "user", "content": f"FUNCTION RESULT: {result}\n\nNow provide a helpful response to the user based on this result."})

    final_response = generate(messages)
    print(f"\nMODEL (step 2 - final): {final_response[:300]}")

    return final_response


# ─────────────────────────────────────────────────────────────────────
# Step 3: Test with various queries
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("TESTING FUNCTION CALLING WITH VARIOUS QUERIES")
print("=" * 70)

# Queries that should trigger function calls
FUNCTION_QUERIES = [
    "What's the weather like in Tokyo right now?",
    "Search for electronics products in the database",
    "Calculate the area of a circle with radius 7",
    "What's the temperature in London in fahrenheit?",
    "Find furniture items in our product catalog",
    "What is 15 * 14 * 13 * 12 * 11 * 10 * 9 * 8 * 7 * 6 * 5 * 4 * 3 * 2 * 1",
]

# Queries that should NOT trigger function calls
DIRECT_QUERIES = [
    "What is the capital of France?",
    "Explain how function calling works in AI",
]

print("\n--- Queries that SHOULD trigger function calls ---")
for query in FUNCTION_QUERIES:
    function_calling_pipeline(query)

print("\n\n--- Queries that should NOT trigger function calls ---")
for query in DIRECT_QUERIES:
    function_calling_pipeline(query)


# ─────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────

print(f"""

{'=' * 70}
DETAILED FLOW: How Function Calling Works
{'=' * 70}

1. DEVELOPER defines function schemas (JSON Schema format):
   - Name, description, parameter types, required fields
   - These go in the system prompt or special API field

2. USER sends a natural language query:
   "What's the weather in Tokyo?"

3. MODEL receives query + schemas and decides:
   - Does this need a function? YES
   - Which function? get_weather
   - What arguments? {{"city": "Tokyo"}}

4. MODEL outputs structured function call:
   FUNCTION_CALL: {{"name": "get_weather", "arguments": {{"city": "Tokyo"}}}}

5. YOUR CODE parses and executes:
   result = get_weather(city="Tokyo")
   -> '{{"city": "Tokyo", "temperature": 22, "condition": "sunny"}}'

6. RESULT fed back to model as a new message:
   "FUNCTION RESULT: {{result}}"

7. MODEL generates natural language response:
   "The weather in Tokyo is 22C and sunny!"

WHY THIS IS BETTER THAN REGEX-BASED PARSING (Step 01):
  - Structured output: JSON instead of free text
  - Type safety: Schema defines argument types
  - Clear contract: Function description tells model when to use it
  - Reliability: Models trained on function calling are much more consistent

PRODUCTION CONSIDERATIONS:
  - Validate arguments against schema before executing
  - Handle errors gracefully and feed them back to the model
  - Set timeouts on function execution
  - Log all function calls for debugging
  - Rate-limit expensive functions (API calls, DB queries)

NEXT STEP: In step03, we'll expand beyond functions to full tool
use -- code execution, web browsing, file manipulation, and more.
""")
