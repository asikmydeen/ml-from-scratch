"""
OpenAI-Compatible ML API with FastAPI
========================================

This script demonstrates:
1. /v1/chat/completions endpoint (streaming + non-streaming)
2. /v1/embeddings endpoint
3. Proper Pydantic request/response schemas
4. Token counting and usage tracking
5. Error handling with OpenAI-compatible error format
6. Built-in test client

Implements the OpenAI API format so any OpenAI-compatible client
can use your self-hosted model as a drop-in replacement.
"""

import argparse
import json
import time
import uuid
import sys
from typing import List, Optional, Literal
from threading import Lock

# ============================================================
# Model management
# ============================================================
model = None
tokenizer = None
model_lock = Lock()
MODEL_NAME = "gpt2"

# Usage tracking
usage_stats = {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0}


def load_model_resources():
    """Load model and tokenizer."""
    global model, tokenizer
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_NAME} on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    model.requires_grad_(False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("Model loaded.")


def count_tokens(text: str) -> int:
    """Count tokens in a text string."""
    return len(tokenizer.encode(text))


def format_messages(messages: list) -> str:
    """Format chat messages into a prompt string."""
    prompt_parts = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            prompt_parts.append(f"System: {content}")
        elif role == "user":
            prompt_parts.append(f"User: {content}")
        elif role == "assistant":
            prompt_parts.append(f"Assistant: {content}")
    prompt_parts.append("Assistant:")
    return "\n".join(prompt_parts)


def generate_completion(prompt: str, max_tokens: int = 100, temperature: float = 0.7):
    """Generate a completion (non-streaming)."""
    import torch

    device = next(model.parameters()).device
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    with model_lock:
        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 0.01),
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )

    generated_ids = outputs[0][input_ids.shape[1]:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return generated_text, input_ids.shape[1], len(generated_ids)


def generate_stream_tokens(prompt: str, max_tokens: int = 100, temperature: float = 0.7):
    """Generate tokens one at a time (for streaming)."""
    import torch

    device = next(model.parameters()).device
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    generated_ids = input_ids.clone()
    past_key_values = None

    prompt_tokens = input_ids.shape[1]
    completion_tokens = 0

    with model_lock:
        for _ in range(max_tokens):
            with torch.no_grad():
                if past_key_values is None:
                    outputs = model(generated_ids, use_cache=True)
                else:
                    outputs = model(
                        generated_ids[:, -1:],
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                past_key_values = outputs.past_key_values

            logits = outputs.logits[:, -1, :]
            if temperature > 0:
                logits = logits / max(temperature, 0.01)
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)

            if next_token.item() == tokenizer.eos_token_id:
                yield None, "stop", prompt_tokens, completion_tokens
                return

            generated_ids = torch.cat([generated_ids, next_token], dim=-1)
            token_text = tokenizer.decode(next_token[0], skip_special_tokens=True)
            completion_tokens += 1
            yield token_text, None, prompt_tokens, completion_tokens

    yield None, "length", prompt_tokens, completion_tokens


def compute_embedding(text: str) -> list:
    """Compute text embedding using the model's hidden states."""
    import torch

    device = next(model.parameters()).device
    input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)

    with model_lock:
        with torch.no_grad():
            outputs = model(input_ids, output_hidden_states=True)

    # Use mean of last hidden state as embedding
    last_hidden = outputs.hidden_states[-1]
    embedding = last_hidden.mean(dim=1).squeeze().cpu().float().tolist()

    return embedding


# ============================================================
# FastAPI App
# ============================================================

def create_app():
    """Create the OpenAI-compatible FastAPI app."""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import StreamingResponse, JSONResponse
        from pydantic import BaseModel, Field
    except ImportError:
        print("FastAPI not installed. Install: pip install fastapi uvicorn")
        return None

    app = FastAPI(
        title="OpenAI-Compatible ML API",
        description="A self-hosted LLM API compatible with the OpenAI format",
        version="1.0.0",
    )

    # ---- Pydantic Schemas ----

    class ChatMessage(BaseModel):
        role: Literal["system", "user", "assistant"]
        content: str

    class ChatCompletionRequest(BaseModel):
        model: str = MODEL_NAME
        messages: List[ChatMessage]
        temperature: float = Field(default=0.7, ge=0.0, le=2.0)
        max_tokens: Optional[int] = Field(default=100, ge=1, le=4096)
        stream: bool = False
        top_p: float = Field(default=1.0, ge=0.0, le=1.0)

    class EmbeddingRequest(BaseModel):
        model: str = MODEL_NAME
        input: str

    class APIError(BaseModel):
        message: str
        type: str = "invalid_request_error"
        param: Optional[str] = None
        code: Optional[str] = None

    # ---- Events ----

    @app.on_event("startup")
    async def startup():
        load_model_resources()

    # ---- Endpoints ----

    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    @app.get("/v1/models")
    async def list_models():
        """List available models."""
        return {
            "object": "list",
            "data": [{
                "id": MODEL_NAME,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
            }]
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest):
        """OpenAI-compatible chat completions endpoint."""
        if model is None:
            return JSONResponse(
                status_code=503,
                content={"error": {"message": "Model not loaded", "type": "server_error"}},
            )

        # Format messages into a prompt
        messages_dicts = [{"role": m.role, "content": m.content} for m in request.messages]
        prompt = format_messages(messages_dicts)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if request.stream:
            # Streaming response
            async def stream_response():
                # Initial chunk with role
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": request.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"

                # Content chunks
                for token_text, finish_reason, p_tok, c_tok in generate_stream_tokens(
                    prompt, request.max_tokens or 100, request.temperature
                ):
                    if token_text is not None:
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": request.model,
                            "choices": [{"index": 0, "delta": {"content": token_text}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    if finish_reason is not None:
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": request.model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                        usage_stats["prompt_tokens"] += p_tok
                        usage_stats["completion_tokens"] += c_tok
                        usage_stats["requests"] += 1

                yield "data: [DONE]\n\n"

            return StreamingResponse(stream_response(), media_type="text/event-stream")

        else:
            # Non-streaming response
            text, prompt_tokens, completion_tokens = generate_completion(
                prompt, request.max_tokens or 100, request.temperature
            )

            usage_stats["prompt_tokens"] += prompt_tokens
            usage_stats["completion_tokens"] += completion_tokens
            usage_stats["requests"] += 1

            return {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": request.model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }

    @app.post("/v1/embeddings")
    async def embeddings(request: EmbeddingRequest):
        """OpenAI-compatible embeddings endpoint."""
        if model is None:
            return JSONResponse(
                status_code=503,
                content={"error": {"message": "Model not loaded"}},
            )

        embedding = compute_embedding(request.input)
        prompt_tokens = count_tokens(request.input)

        return {
            "object": "list",
            "data": [{
                "object": "embedding",
                "embedding": embedding,
                "index": 0,
            }],
            "model": request.model,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "total_tokens": prompt_tokens,
            },
        }

    @app.get("/v1/usage")
    async def get_usage():
        """Get cumulative usage statistics."""
        return {
            "total_prompt_tokens": usage_stats["prompt_tokens"],
            "total_completion_tokens": usage_stats["completion_tokens"],
            "total_requests": usage_stats["requests"],
        }

    return app


# ============================================================
# Self-Test Mode
# ============================================================

def run_self_test():
    """Run a self-test demonstrating the API functionality."""
    print("=" * 60)
    print("  OPENAI-COMPATIBLE ML API -- Self-Test")
    print("=" * 60)

    load_model_resources()

    # Test 1: Chat completion
    print("\n  --- Test 1: Chat Completion ---")
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is machine learning?"},
    ]
    prompt = format_messages(messages)
    print(f"  Formatted prompt ({count_tokens(prompt)} tokens):")
    print(f"    {prompt[:80]}...")

    text, p_tokens, c_tokens = generate_completion(prompt, max_tokens=50)
    print(f"  Response: {text[:100]}...")
    print(f"  Prompt tokens: {p_tokens}, Completion tokens: {c_tokens}")

    # Test 2: Streaming
    print("\n  --- Test 2: Streaming ---")
    print("  Stream: ", end="", flush=True)
    for token, finish, _, _ in generate_stream_tokens(prompt, max_tokens=30):
        if token:
            print(token, end="", flush=True)
    print()

    # Test 3: Embeddings
    print("\n  --- Test 3: Embeddings ---")
    text = "Machine learning is a subset of artificial intelligence."
    embedding = compute_embedding(text)
    print(f"  Text: '{text}'")
    print(f"  Embedding dim: {len(embedding)}")
    print(f"  First 5 values: {embedding[:5]}")
    norm = sum(x*x for x in embedding) ** 0.5
    print(f"  L2 norm: {norm:.4f}")

    # Test 4: OpenAI response format
    print("\n  --- Test 4: Response Format ---")
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    response = {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_NAME,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text[:50]},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "total_tokens": p_tokens + c_tokens,
        },
    }
    print(f"  {json.dumps(response, indent=2)[:300]}...")

    print("\n" + "=" * 60)
    print("  API ENDPOINTS (when running as server)")
    print("=" * 60)
    print("""
  GET  /health               -> Health check
  GET  /v1/models            -> List available models
  POST /v1/chat/completions  -> Chat completion (streaming/non-streaming)
  POST /v1/embeddings        -> Text embeddings
  GET  /v1/usage             -> Usage statistics
  GET  /docs                 -> Swagger documentation

  Compatible with OpenAI Python client:
    import openai
    client = openai.OpenAI(base_url="http://localhost:8000/v1", api_key="none")
    response = client.chat.completions.create(
        model="gpt2", messages=[{"role": "user", "content": "Hi"}]
    )
    """)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.serve:
        app = create_app()
        if app:
            import uvicorn
            uvicorn.run(app, host="0.0.0.0", port=args.port)
    else:
        run_self_test()
