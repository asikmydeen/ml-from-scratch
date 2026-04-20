"""
Simple Model Serving API with FastAPI
========================================

This script demonstrates:
1. Loading a model once at startup
2. Handling generation requests
3. Streaming responses with Server-Sent Events (SSE)
4. Health check endpoints
5. Concurrent request handling
6. A built-in test client

Run as server:  python simple_server.py --serve
Run self-test:  python simple_server.py
"""

import argparse
import asyncio
import json
import time
import sys
from typing import Optional
from threading import Thread, Lock

# ============================================================
# Model loading (shared by both server and test modes)
# ============================================================

model = None
tokenizer = None
model_lock = Lock()
MODEL_NAME = "gpt2"
SERVER_READY = False


def load_model():
    """Load the model and tokenizer once."""
    global model, tokenizer, SERVER_READY
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_NAME} on {device}...")
    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    model.requires_grad_(False)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    elapsed = time.time() - start
    print(f"Model loaded in {elapsed:.1f}s")
    SERVER_READY = True
    return model, tokenizer


def generate_text(prompt: str, max_tokens: int = 100, temperature: float = 0.7):
    """Generate text from a prompt (non-streaming)."""
    import torch

    device = next(model.parameters()).device
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    with model_lock:  # Thread safety: only one GPU operation at a time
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

    return {
        "text": generated_text,
        "prompt_tokens": input_ids.shape[1],
        "generated_tokens": len(generated_ids),
    }


def generate_stream(prompt: str, max_tokens: int = 100, temperature: float = 0.7):
    """Generate text token by token (for streaming)."""
    import torch

    device = next(model.parameters()).device
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    generated_ids = input_ids.clone()
    past_key_values = None

    with model_lock:
        for step in range(max_tokens):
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

            generated_ids = torch.cat([generated_ids, next_token], dim=-1)

            if next_token.item() == tokenizer.eos_token_id:
                break

            token_text = tokenizer.decode(next_token[0], skip_special_tokens=True)
            yield token_text


# ============================================================
# FastAPI Server
# ============================================================

def create_app():
    """Create the FastAPI application."""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import StreamingResponse, JSONResponse
        from pydantic import BaseModel, Field
    except ImportError:
        print("FastAPI not installed. Install with: pip install fastapi uvicorn")
        print("Running in test mode only.")
        return None

    app = FastAPI(
        title="ML Model Server",
        description="A simple model serving API with streaming support",
        version="1.0.0",
    )

    # Request/Response models
    class GenerateRequest(BaseModel):
        prompt: str
        max_tokens: int = Field(default=100, ge=1, le=1024)
        temperature: float = Field(default=0.7, ge=0.0, le=2.0)
        stream: bool = False

    class GenerateResponse(BaseModel):
        text: str
        prompt_tokens: int
        generated_tokens: int
        model: str
        generation_time_ms: float

    # Startup event
    @app.on_event("startup")
    async def startup_event():
        load_model()

    # Health check endpoints
    @app.get("/health")
    async def health():
        """Liveness check -- is the server running?"""
        return {"status": "healthy", "timestamp": time.time()}

    @app.get("/ready")
    async def ready():
        """Readiness check -- is the model loaded?"""
        if not SERVER_READY or model is None:
            raise HTTPException(status_code=503, detail="Model not ready")
        return {
            "status": "ready",
            "model": MODEL_NAME,
        }

    # Generation endpoint
    @app.post("/generate")
    async def generate(request: GenerateRequest):
        """Generate text from a prompt."""
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        if request.stream:
            # Streaming response using Server-Sent Events
            async def event_stream():
                for token in generate_stream(
                    request.prompt,
                    request.max_tokens,
                    request.temperature,
                ):
                    data = json.dumps({"token": token})
                    yield f"data: {data}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                event_stream(),
                media_type="text/event-stream",
            )
        else:
            # Non-streaming response
            start = time.time()
            result = generate_text(
                request.prompt,
                request.max_tokens,
                request.temperature,
            )
            elapsed_ms = (time.time() - start) * 1000

            return GenerateResponse(
                text=result["text"],
                prompt_tokens=result["prompt_tokens"],
                generated_tokens=result["generated_tokens"],
                model=MODEL_NAME,
                generation_time_ms=elapsed_ms,
            )

    # Model info endpoint
    @app.get("/model/info")
    async def model_info():
        """Get information about the loaded model."""
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        import torch
        param_count = sum(p.numel() for p in model.parameters())
        device = str(next(model.parameters()).device)

        return {
            "model_name": MODEL_NAME,
            "parameters": param_count,
            "device": device,
            "dtype": str(next(model.parameters()).dtype),
            "vocab_size": tokenizer.vocab_size,
        }

    return app


# ============================================================
# Self-Test Mode (no server needed)
# ============================================================

def run_self_test():
    """Run a self-test demonstrating all serving concepts."""
    print("=" * 60)
    print("  MODEL SERVING BASICS -- Self-Test Mode")
    print("=" * 60)

    # Load model
    load_model()

    # Test 1: Non-streaming generation
    print("\n  --- Test 1: Non-Streaming Generation ---")
    start = time.time()
    result = generate_text("The future of AI is", max_tokens=50)
    elapsed = time.time() - start

    print(f"  Prompt: 'The future of AI is'")
    print(f"  Generated: {result['text'][:100]}...")
    print(f"  Prompt tokens: {result['prompt_tokens']}")
    print(f"  Generated tokens: {result['generated_tokens']}")
    print(f"  Time: {elapsed*1000:.0f}ms")
    print(f"  Tokens/s: {result['generated_tokens']/elapsed:.1f}")

    # Test 2: Streaming generation
    print("\n  --- Test 2: Streaming Generation ---")
    print("  Streaming: ", end="", flush=True)
    start = time.time()
    first_token_time = None
    token_count = 0
    for token in generate_stream("Once upon a time", max_tokens=50):
        if first_token_time is None:
            first_token_time = time.time() - start
        print(token, end="", flush=True)
        token_count += 1
    elapsed = time.time() - start
    print()
    print(f"  Time to first token: {first_token_time*1000:.0f}ms")
    print(f"  Total time: {elapsed*1000:.0f}ms")
    print(f"  Tokens: {token_count}")

    # Test 3: Concurrent requests (simulated)
    print("\n  --- Test 3: Sequential Request Handling ---")
    from concurrent.futures import ThreadPoolExecutor

    prompts = [
        "Explain gravity in one sentence:",
        "What is Python?",
        "The meaning of life is",
        "How to make coffee:",
    ]

    start = time.time()
    results = []
    for p in prompts:
        r = generate_text(p, max_tokens=30)
        results.append(r)
    sequential_time = time.time() - start

    print(f"  {len(prompts)} requests processed sequentially")
    print(f"  Total time: {sequential_time:.2f}s")
    print(f"  Avg per request: {sequential_time/len(prompts)*1000:.0f}ms")
    total_tokens = sum(r['generated_tokens'] for r in results)
    print(f"  Total tokens: {total_tokens}")
    print(f"  Throughput: {total_tokens/sequential_time:.1f} tok/s")

    # Test 4: Health check simulation
    print("\n  --- Test 4: Health Check ---")
    print(f"  Server ready: {SERVER_READY}")
    print(f"  Model loaded: {model is not None}")
    print(f"  Model name: {MODEL_NAME}")

    # Summary
    print("\n" + "=" * 60)
    print("  SERVING PATTERNS DEMONSTRATED")
    print("=" * 60)
    print("""
  1. MODEL LOADING: Loaded once at startup, reused for all requests
  2. NON-STREAMING: Complete response returned at once
  3. STREAMING: Tokens yielded one-by-one (better UX)
  4. THREAD SAFETY: model_lock ensures one GPU op at a time
  5. HEALTH CHECKS: /health and /ready endpoints for orchestration
  6. REQUEST HANDLING: Pydantic validation, proper error responses

  To run as an actual server:
    python simple_server.py --serve

  Then test with:
    curl http://localhost:8000/health
    curl -X POST http://localhost:8000/generate \\
      -H "Content-Type: application/json" \\
      -d '{"prompt": "Hello", "max_tokens": 50}'
    """)


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Serving Demo")
    parser.add_argument("--serve", action="store_true", help="Run as HTTP server")
    parser.add_argument("--host", default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    args = parser.parse_args()

    if args.serve:
        app = create_app()
        if app is None:
            print("Cannot start server without FastAPI. Install: pip install fastapi uvicorn")
            sys.exit(1)
        import uvicorn
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        run_self_test()
