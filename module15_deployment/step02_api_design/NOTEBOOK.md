# Step 02: API Design — Building OpenAI-Compatible ML APIs

## Prerequisites
- Understanding of REST APIs (HTTP methods, status codes)
- Familiarity with FastAPI and Pydantic
- Basic understanding of model serving (Step 01)
- Understanding of token-based text generation

## The Big Idea

The OpenAI API has become the de facto standard for interacting with language models. Its `/v1/chat/completions` endpoint defines a clear contract: you send messages in a conversation format, and you get back a structured response with the generated text, token counts, and metadata. By implementing this same API, your self-hosted model becomes a drop-in replacement for the OpenAI API, and any tool or library built for OpenAI works with your model out of the box.

Good API design for ML goes beyond just matching the OpenAI format. You need proper request validation (reject malformed inputs before they reach the model), meaningful error messages (not just "500 Internal Server Error"), token counting (users need to know their usage), rate limiting (prevent abuse), and streaming support (for real-time chat UX). The API is the contract between your model and the world — getting it right means your users can build reliable applications on top of it.

This step builds a complete OpenAI-compatible API with both chat completions and embeddings endpoints, proper Pydantic schemas, streaming support, and automatic Swagger documentation. The patterns here are the same ones used by vLLM, Ollama, and every other OpenAI-compatible serving framework.

## Key Concepts

### 1. The OpenAI Chat Completions Format

```
POST /v1/chat/completions

Request:
{
  "model": "gpt-4",
  "messages": [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "What is 2+2?"}
  ],
  "temperature": 0.7,
  "max_tokens": 100,
  "stream": false
}

Response:
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1234567890,
  "model": "gpt-4",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "2+2 equals 4."},
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 15,
    "completion_tokens": 8,
    "total_tokens": 23
  }
}
```

### 2. Streaming Format (SSE)

```
POST /v1/chat/completions (with "stream": true)

Response (Server-Sent Events):
data: {"id":"chatcmpl-abc","choices":[{"delta":{"role":"assistant"},"index":0}]}

data: {"id":"chatcmpl-abc","choices":[{"delta":{"content":"2"},"index":0}]}

data: {"id":"chatcmpl-abc","choices":[{"delta":{"content":"+"},"index":0}]}

data: {"id":"chatcmpl-abc","choices":[{"delta":{"content":"2"},"index":0}]}

data: {"id":"chatcmpl-abc","choices":[{"delta":{"content":" equals 4."},"index":0}]}

data: {"id":"chatcmpl-abc","choices":[{"delta":{},"index":0,"finish_reason":"stop"}]}

data: [DONE]
```

### 3. Request Validation

```
Pydantic models enforce correct input:

class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]  # At least one required
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(None, ge=1, le=4096)
    stream: bool = False
    top_p: float = Field(1.0, ge=0.0, le=1.0)

Invalid requests get automatic 422 errors with details.
```

### 4. Token Counting

```
Users need to know token usage for:
  - Cost calculation (API billing)
  - Context window management
  - Rate limiting

Token counting approaches:
  1. Exact: use the tokenizer to count
     count = len(tokenizer.encode(text))

  2. Approximate: ~4 characters per token (English)
     count = len(text) // 4

  3. tiktoken (for OpenAI models):
     import tiktoken
     enc = tiktoken.encoding_for_model("gpt-4")
     count = len(enc.encode(text))
```

### 5. Error Handling

```
HTTP Status    | When                        | Error Body
---------------|-----------------------------|--------------------------
400            | Invalid request format      | {"error": {"message": "..."}}
401            | Missing/invalid API key     | {"error": {"message": "..."}}
404            | Model not found             | {"error": {"message": "..."}}
422            | Validation error (Pydantic) | {"detail": [...]}
429            | Rate limit exceeded         | {"error": {"message": "..."}}
500            | Internal server error       | {"error": {"message": "..."}}
503            | Model not ready             | {"error": {"message": "..."}}

OpenAI error format:
{
  "error": {
    "message": "Incorrect API key provided",
    "type": "invalid_request_error",
    "param": null,
    "code": "invalid_api_key"
  }
}
```

### 6. Embeddings Endpoint

```
POST /v1/embeddings

Request:
{
  "model": "text-embedding-ada-002",
  "input": "What is machine learning?"
}

Response:
{
  "object": "list",
  "data": [{
    "object": "embedding",
    "embedding": [0.0023, -0.0091, ...],  // 1536 floats
    "index": 0
  }],
  "model": "text-embedding-ada-002",
  "usage": {"prompt_tokens": 5, "total_tokens": 5}
}
```

### 7. API Documentation (OpenAPI/Swagger)

```
FastAPI auto-generates documentation:

  GET /docs     -> Swagger UI (interactive)
  GET /redoc    -> ReDoc (clean documentation)
  GET /openapi.json -> OpenAPI spec (machine-readable)

This means your API is self-documenting.
Clients can discover endpoints, parameters, and types automatically.
```

## Code Walkthrough

**Files:**
- `ml_api.py` — Builds a complete OpenAI-compatible API with FastAPI: `/v1/chat/completions` (with streaming), `/v1/embeddings`, proper Pydantic request/response schemas, token counting, error handling, and automatic Swagger documentation. Includes a built-in test client.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module15_deployment/step02_api_design/

# Run self-test (no server needed)
python ml_api.py

# Run as server
python ml_api.py --serve

# Then visit http://localhost:8000/docs for Swagger UI
```

## Exercises

1. **Client Library**: Write a Python client class that wraps the API with methods like `chat()`, `embed()`, and `stream_chat()`. Make it work with both your server and the OpenAI API by changing only the base URL.

2. **Rate Limiting**: Add a token bucket rate limiter (e.g., 100 requests per minute per IP). Return proper 429 responses with Retry-After headers.

3. **API Key Auth**: Add API key authentication. Keys stored in a simple dict or environment variable. Return 401 for missing or invalid keys.

4. **Batch Embeddings**: Extend the embeddings endpoint to accept a list of strings and return embeddings for all of them efficiently.

5. **Usage Tracking**: Add a `/v1/usage` endpoint that returns cumulative token usage statistics (total prompt tokens, completion tokens, and request count).

## Key Takeaway

The OpenAI API format has become the standard interface for language models. By implementing this same format, your self-hosted model becomes compatible with thousands of existing tools and libraries. Good API design includes proper validation (Pydantic), meaningful errors (structured error responses), streaming support (SSE for real-time chat), and automatic documentation (Swagger). These patterns are the same ones used by production serving frameworks like vLLM and Ollama.
