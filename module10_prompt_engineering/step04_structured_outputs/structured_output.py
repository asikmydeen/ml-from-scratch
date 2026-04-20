"""
Module 10, Step 04: Structured Outputs
=======================================

Demonstrates getting models to output structured, machine-readable data:
1. Prompt-based JSON generation
2. Pydantic schema validation
3. Retry-with-feedback loop
4. Multi-entity extraction from unstructured text

Requirements: transformers, torch, pydantic
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import json
import re
import time
from typing import Optional
from pydantic import BaseModel, Field, ValidationError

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
    do_sample=False,
    return_full_text=False,
)

print(f"Model loaded in {time.time() - start:.1f}s\n")


def generate(messages, max_tokens=400):
    """Generate a response from chat messages."""
    result = generator(messages, max_new_tokens=max_tokens)
    return result[0]["generated_text"].strip()


def extract_json(text):
    """Extract JSON from model output, handling common issues."""
    # Step 1: Remove markdown code fences
    text = re.sub(r'```(?:json)?\s*', '', text)
    text = re.sub(r'```\s*$', '', text)

    # Step 2: Try to find JSON object or array
    # Look for outermost { } or [ ]
    for start_char, end_char in [('{', '}'), ('[', ']')]:
        start_idx = text.find(start_char)
        if start_idx == -1:
            continue

        # Find matching closing bracket
        depth = 0
        for i in range(start_idx, len(text)):
            if text[i] == start_char:
                depth += 1
            elif text[i] == end_char:
                depth -= 1
                if depth == 0:
                    json_str = text[start_idx:i + 1]
                    break
        else:
            json_str = text[start_idx:]

        # Step 3: Clean common errors
        # Fix single quotes -> double quotes (simple cases)
        json_str = json_str.replace("'", '"')
        # Remove trailing commas before } or ]
        json_str = re.sub(r',\s*([}\]])', r'\1', json_str)

        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            continue

    return None


# ─────────────────────────────────────────────────────────────────────
# APPROACH 1: PROMPT-ONLY JSON GENERATION
# ─────────────────────────────────────────────────────────────────────

print("=" * 70)
print("APPROACH 1: PROMPT-ONLY JSON GENERATION")
print("=" * 70)
print("\nUsing careful instructions to get JSON output.\n")

# Test with 3 different prompting strategies for the same task
text_input = (
    "Dr. Sarah Chen is a 42-year-old cardiologist at Massachusetts General Hospital. "
    "She graduated from Harvard Medical School in 2008 and specializes in interventional "
    "cardiology. Her office phone is 617-555-0123."
)

# Strategy A: Minimal instruction
print("Strategy A: Minimal instruction")
messages_a = [{"role": "user", "content": f"Extract info as JSON from: {text_input}"}]
response_a = generate(messages_a)
parsed_a = extract_json(response_a)
print(f"  Raw response: {response_a[:200]}")
print(f"  Parsed JSON:  {json.dumps(parsed_a, indent=2) if parsed_a else 'PARSE FAILED'}")
print()

# Strategy B: Detailed format specification
print("Strategy B: Detailed format specification")
messages_b = [{"role": "user", "content": (
    f"Extract information from the text below as JSON.\n\n"
    f"Required fields:\n"
    f'- "name": full name (string)\n'
    f'- "age": age in years (integer)\n'
    f'- "specialty": medical specialty (string)\n'
    f'- "hospital": workplace (string)\n'
    f'- "phone": phone number (string)\n\n'
    f"Return ONLY the JSON object. No explanation or extra text.\n\n"
    f"Text: {text_input}"
)}]
response_b = generate(messages_b)
parsed_b = extract_json(response_b)
print(f"  Raw response: {response_b[:200]}")
print(f"  Parsed JSON:  {json.dumps(parsed_b, indent=2) if parsed_b else 'PARSE FAILED'}")
print()

# Strategy C: Few-shot with example
print("Strategy C: Few-shot with example")
messages_c = [{"role": "user", "content": (
    "Extract doctor information as JSON.\n\n"
    "Example:\n"
    'Input: "Dr. John Doe is a 55-year-old surgeon at City Hospital. Phone: 555-1234."\n'
    'Output: {"name": "Dr. John Doe", "age": 55, "specialty": "surgeon", '
    '"hospital": "City Hospital", "phone": "555-1234"}\n\n'
    f'Input: "{text_input}"\n'
    "Output:"
)}]
response_c = generate(messages_c)
parsed_c = extract_json(response_c)
print(f"  Raw response: {response_c[:200]}")
print(f"  Parsed JSON:  {json.dumps(parsed_c, indent=2) if parsed_c else 'PARSE FAILED'}")

print("\nObservation: Strategy C (few-shot) most reliably produces clean JSON")
print("because the example sets exact format expectations.")


# ─────────────────────────────────────────────────────────────────────
# APPROACH 2: PYDANTIC SCHEMA VALIDATION
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("APPROACH 2: PYDANTIC SCHEMA VALIDATION")
print("=" * 70)
print("\nDefine expected schema with Pydantic, validate model output.\n")


# Define the schema
class DoctorInfo(BaseModel):
    """Schema for doctor information extraction."""
    name: str = Field(description="Full name including title")
    age: int = Field(ge=0, le=120, description="Age in years")
    specialty: str = Field(description="Medical specialty")
    hospital: str = Field(description="Hospital or workplace name")
    phone: Optional[str] = Field(default=None, description="Phone number")
    graduation_year: Optional[int] = Field(default=None, ge=1900, le=2030)


# Generate the JSON schema from Pydantic model
schema_str = json.dumps(DoctorInfo.model_json_schema(), indent=2)
print(f"Pydantic-generated JSON Schema:")
print(f"{schema_str[:300]}...")
print()

# Use the schema in the prompt
messages = [{"role": "user", "content": (
    f"Extract doctor information from the text below.\n"
    f"Return valid JSON matching this schema:\n{schema_str}\n\n"
    f"Text: {text_input}\n\n"
    f"Return ONLY the JSON object."
)}]

response = generate(messages)
parsed = extract_json(response)
print(f"Raw model output: {response[:200]}")
print()

# Validate with Pydantic
if parsed:
    try:
        doctor = DoctorInfo.model_validate(parsed)
        print(f"Pydantic validation: PASSED")
        print(f"  name:            {doctor.name}")
        print(f"  age:             {doctor.age}")
        print(f"  specialty:       {doctor.specialty}")
        print(f"  hospital:        {doctor.hospital}")
        print(f"  phone:           {doctor.phone}")
        print(f"  graduation_year: {doctor.graduation_year}")
    except ValidationError as e:
        print(f"Pydantic validation: FAILED")
        for error in e.errors():
            print(f"  Field '{error['loc'][0]}': {error['msg']}")
else:
    print("JSON extraction failed - could not find valid JSON in response")


# ─────────────────────────────────────────────────────────────────────
# APPROACH 3: RETRY WITH FEEDBACK
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("APPROACH 3: RETRY WITH ERROR FEEDBACK")
print("=" * 70)
print("\nWhen validation fails, feed the error back and ask for correction.\n")


class ProductReview(BaseModel):
    """Schema for product review analysis."""
    product_name: str
    sentiment: str = Field(pattern=r'^(positive|negative|neutral|mixed)$')
    rating: float = Field(ge=1.0, le=5.0)
    pros: list[str] = Field(min_length=1)
    cons: list[str]
    would_recommend: bool


review_text = (
    "I bought the UltraClean 3000 vacuum cleaner last month. The suction power "
    "is incredible and it handles pet hair like a champ. Battery lasts about 40 "
    "minutes which is decent. However, it's quite heavy at 12 pounds and the "
    "dustbin is smaller than I'd like. The noise level is also higher than advertised. "
    "Overall, I'd give it 3.5 stars - good for pet owners, but not perfect."
)

MAX_RETRIES = 3


def attempt_extraction(review, schema_model, max_retries=MAX_RETRIES):
    """Try to extract and validate, with retries on failure."""
    schema_str = json.dumps(schema_model.model_json_schema(), indent=2)

    messages_history = [
        {"role": "user", "content": (
            f"Analyze this product review and return structured JSON.\n"
            f"Schema: {schema_str}\n\n"
            f'IMPORTANT: "sentiment" must be exactly one of: positive, negative, neutral, mixed\n'
            f'"would_recommend" must be true or false (boolean)\n\n'
            f"Review: {review}\n\n"
            f"Return ONLY valid JSON."
        )}
    ]

    for attempt in range(max_retries):
        print(f"  Attempt {attempt + 1}/{max_retries}:")
        response = generate(messages_history)
        parsed = extract_json(response)

        if parsed is None:
            error_msg = "Could not parse valid JSON from your response."
            print(f"    JSON parsing failed. Response: {response[:100]}...")
        else:
            try:
                result = schema_model.model_validate(parsed)
                print(f"    Validation PASSED!")
                return result, attempt + 1
            except ValidationError as e:
                errors = "; ".join(
                    f"Field '{err['loc'][0]}': {err['msg']}" for err in e.errors()
                )
                error_msg = f"JSON parsed but validation failed: {errors}"
                print(f"    Validation failed: {errors}")

        # Add error feedback for retry
        messages_history = [
            {"role": "user", "content": (
                f"Analyze this product review and return structured JSON.\n"
                f"Schema: {schema_str}\n\n"
                f'IMPORTANT: "sentiment" must be exactly one of: positive, negative, neutral, mixed\n'
                f'"would_recommend" must be true or false (boolean)\n\n'
                f"Review: {review}\n\n"
                f"Your previous attempt had this error: {error_msg}\n"
                f"Please fix the issue and return ONLY valid JSON."
            )}
        ]

    print(f"    All {max_retries} attempts failed.")
    return None, max_retries


result, attempts = attempt_extraction(review_text, ProductReview)
if result:
    print(f"\n  Final result (took {attempts} attempt(s)):")
    print(f"    Product:         {result.product_name}")
    print(f"    Sentiment:       {result.sentiment}")
    print(f"    Rating:          {result.rating}")
    print(f"    Pros:            {result.pros}")
    print(f"    Cons:            {result.cons}")
    print(f"    Would recommend: {result.would_recommend}")


# ─────────────────────────────────────────────────────────────────────
# APPROACH 4: MULTI-ENTITY EXTRACTION FROM UNSTRUCTURED TEXT
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("APPROACH 4: MULTI-ENTITY EXTRACTION PIPELINE")
print("=" * 70)
print("\nExtract multiple structured entities from a paragraph.\n")


class Event(BaseModel):
    """Schema for an event extracted from text."""
    name: str = Field(description="Event name")
    date: str = Field(description="Date of the event")
    location: str = Field(description="Where the event takes place")
    price: Optional[str] = Field(default=None, description="Ticket price if mentioned")


unstructured_text = """
This weekend is packed with events! The Downtown Jazz Festival kicks off on Saturday,
March 15th at Central Park, with tickets starting at $25. On Sunday, the Spring Art
Fair will be held at the Convention Center on Main Street - it's free admission! Don't
forget the Tech Meetup happening Friday evening at the Innovation Hub, 123 Tech Drive,
which costs $10 for non-members. There's also a charity 5K Run on Saturday morning at
Riverside Trail, registration fee is $35.
"""

print(f"Input text: {unstructured_text.strip()[:100]}...")
print()

messages = [{"role": "user", "content": (
    "Extract ALL events from the text below as a JSON array.\n"
    "Each event should have: name, date, location, price (null if free or not mentioned).\n\n"
    "Example format:\n"
    '[{"name": "Concert", "date": "Jan 1", "location": "Park", "price": "$50"}]\n\n'
    f"Text: {unstructured_text}\n\n"
    "Return ONLY the JSON array."
)}]

response = generate(messages, max_tokens=500)
print(f"Raw response:\n{response[:500]}")
print()

parsed = extract_json(response)
if parsed and isinstance(parsed, list):
    print(f"Extracted {len(parsed)} events:")
    print(f"\n{'Event Name':<30} {'Date':<20} {'Location':<25} {'Price':<10}")
    print("-" * 85)

    for item in parsed:
        try:
            event = Event.model_validate(item)
            price_str = event.price if event.price else "Free"
            print(f"{event.name:<30} {event.date:<20} {event.location:<25} {price_str:<10}")
        except ValidationError as e:
            print(f"  Invalid event: {e.errors()[0]['msg']}")
else:
    print("Could not extract event array from response")


# ─────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────

print(f"""

{'=' * 70}
SUMMARY: Structured Output Techniques
{'=' * 70}

Approach             Reliability    Complexity    Best For
--------             -----------    ----------    --------
Prompt-only          Medium         Low           Prototyping, simple schemas
Pydantic validation  Medium-High    Medium        Production, type safety
Retry with feedback  High           Medium        When first attempt may fail
Grammar-constrained  Very High      High          Critical systems, complex schemas

RELIABILITY LADDER:
  1. Start with good prompts (explicit format, examples)
  2. Add JSON extraction (strip markdown, find brackets)
  3. Add Pydantic validation (type checking, ranges)
  4. Add retry with error feedback (self-correction)
  5. For maximum reliability: grammar-constrained generation

PRACTICAL TIPS:
  - Always use extract_json() — never trust raw model output to be clean JSON
  - Define Pydantic models for your schemas — they generate JSON schemas for prompts
  - Include one example in the prompt — most reliable format enforcement
  - Set max_tokens high enough — truncated JSON is unrecoverable
  - Use temperature=0 for structured output — creativity causes format errors

NEXT STEP: In step05, we'll explore system prompts — persistent
instructions that shape model behavior across an entire conversation.
""")
