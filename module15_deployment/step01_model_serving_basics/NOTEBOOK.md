# Step 01: Model Serving Basics — From Script to Production

## Prerequisites
- Basic understanding of web APIs (HTTP, REST)
- Familiarity with Python web frameworks (Flask/FastAPI helpful)
- Understanding of LLM inference (Module 14)
- Basic understanding of concurrency concepts

## The Big Idea

There is a massive gap between running a model in a Jupyter notebook and serving it to users in production. In a notebook, you load a model, run inference once, and look at the output. In production, you need to handle hundreds of concurrent requests, load the model once and keep it in memory, stream responses token by token, handle errors gracefully, monitor performance, and shut down cleanly. Model serving is the engineering discipline that bridges this gap.

The serving stack has converged on a few patterns. FastAPI is the most popular choice for building ML APIs due to its async support, automatic documentation, and Pydantic validation. For higher-scale deployments, dedicated frameworks like vLLM, TGI, or Triton handle the complexities of batching and GPU management. The key architectural decision is between hosting your own serving infrastructure (more control, more work) and using a managed service (less control, less work).

This step covers the fundamentals: loading a model once at startup, handling concurrent requests safely, streaming responses with Server-Sent Events (SSE), implementing health checks for orchestration systems, and gracefully shutting down without dropping requests. These patterns apply regardless of which serving framework you eventually use.

## Key Concepts

### 1. Model Loading: Once at Startup

```
WRONG (loads model per request -- slow, wasteful):
  @app.post("/generate")
  def generate(prompt):
      model = load_model()  # 30 seconds every request!
      return model.generate(prompt)

RIGHT (load once, reuse):
  model = None

  @app.on_event("startup")
  def startup():
      global model
      model = load_model()  # Once, at server start

  @app.post("/generate")
  def generate(prompt):
      return model.generate(prompt)  # Uses pre-loaded model
```

### 2. Batch vs Real-Time Inference

```
Batch Inference:
  - Process all data at once (offline)
  - Higher throughput, higher latency
  - Use case: nightly processing, bulk classification
  - Tools: Spark, Ray, simple scripts

Real-Time Inference:
  - Process requests as they arrive (online)
  - Lower throughput, lower latency required
  - Use case: chatbots, autocomplete, search
  - Tools: FastAPI, vLLM, TGI

Latency Requirements:
  Use Case          | Target Latency | Serving Pattern
  ------------------|----------------|------------------
  Autocomplete      | < 100ms        | Real-time, cached
  Chat response     | < 2s TTFT      | Real-time, streaming
  Document summary  | < 10s          | Real-time
  Batch processing  | Hours          | Batch
  Email generation  | < 5s           | Real-time, async
```

### 3. Streaming Responses (SSE)

```
Without streaming:
  User waits 5 seconds... then sees complete response.
  Bad UX -- feels slow even if total time is acceptable.

With streaming (Server-Sent Events):
  User sees tokens appear one by one, starting in ~200ms.
  Same total time, but feels much faster!

  SSE Protocol:
    Client -> GET /stream (with Accept: text/event-stream)
    Server -> data: {"token": "The"}
    Server -> data: {"token": " quick"}
    Server -> data: {"token": " brown"}
    ...
    Server -> data: [DONE]

  FastAPI implementation:
    from fastapi.responses import StreamingResponse

    @app.post("/generate")
    async def generate(request):
        return StreamingResponse(
            token_generator(),
            media_type="text/event-stream",
        )
```

### 4. Concurrency and Thread Safety

```
GPU models are NOT thread-safe by default!

  Problem:
    Request 1 -> model.generate() on GPU
    Request 2 -> model.generate() on GPU (at same time)
    -> CUDA error or corrupted output

  Solutions:
    1. AsyncIO with queue (recommended):
       - Single inference worker
       - Requests queued, processed one at a time
       - Simple, correct, predictable

    2. Semaphore:
       - Limit concurrent GPU access
       - Allow CPU processing in parallel

    3. Batching:
       - Collect requests, process as batch
       - Higher throughput, higher latency
       - What vLLM does internally
```

### 5. Health Checks

```
Why: Orchestration systems (Kubernetes, Docker) need to know
     if your server is healthy.

  /health      -> Is the server running? (liveness)
  /ready       -> Is the model loaded and ready? (readiness)
  /health/gpu  -> Is the GPU accessible? (custom)

  Kubernetes uses these:
    livenessProbe:  /health  -> restart if dead
    readinessProbe: /ready   -> don't send traffic until ready
    startupProbe:   /ready   -> wait for model to load

  Implementation:
    @app.get("/health")
    def health():
        return {"status": "healthy"}

    @app.get("/ready")
    def ready():
        if model is None:
            raise HTTPException(503, "Model not loaded")
        return {"status": "ready", "model": model_name}
```

### 6. Graceful Shutdown

```
Without graceful shutdown:
  Server receives SIGTERM -> immediate exit
  -> In-flight requests get dropped
  -> Clients see connection errors

With graceful shutdown:
  Server receives SIGTERM
  -> Stop accepting new requests
  -> Wait for in-flight requests to complete (with timeout)
  -> Clean up resources (free GPU memory)
  -> Exit

  FastAPI + uvicorn handles this:
    uvicorn.run(app, host="0.0.0.0", port=8000,
                timeout_graceful_shutdown=30)
```

### 7. Serving Frameworks Comparison

```
Framework    | Async | Streaming | Batching | GPU Mgmt | Complexity
-------------|-------|-----------|----------|----------|----------
FastAPI      | Yes   | Yes (SSE) | Manual   | Manual   | Low
Ray Serve    | Yes   | Yes       | Auto     | Auto     | Medium
TGI          | Yes   | Yes       | Auto     | Auto     | Low
vLLM         | Yes   | Yes       | Auto     | Auto     | Low
Triton       | Yes   | Yes       | Auto     | Auto     | High
BentoML      | Yes   | Yes       | Auto     | Auto     | Medium
```

## Code Walkthrough

**Files:**
- `simple_server.py` — Builds a complete model serving API with FastAPI: loads model once at startup, handles concurrent requests with proper GPU synchronization, streams responses with SSE, adds health check endpoints, and includes a test client. Runnable as both a server and a self-test.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module15_deployment/step01_model_serving_basics/

# Run the server
python simple_server.py

# In another terminal, test it:
# curl http://localhost:8000/health
# curl -X POST http://localhost:8000/generate \
#   -H "Content-Type: application/json" \
#   -d '{"prompt": "Hello world", "max_tokens": 50}'
```

Expected runtime: Server runs continuously; self-test takes ~1 minute.

## Exercises

1. **Load Testing**: Use Python's `concurrent.futures` to send 10 concurrent requests. Measure average latency and throughput.

2. **Streaming Client**: Write a client that consumes the SSE stream and prints tokens as they arrive. Measure time to first token (TTFT).

3. **Error Handling**: Add proper error handling for: model not loaded, invalid input, GPU out of memory, generation timeout.

4. **Request Logging**: Add structured logging that records: request ID, prompt length, generation time, tokens generated, and any errors.

5. **Rate Limiting**: Implement basic rate limiting (e.g., max 10 requests per second). Return 429 Too Many Requests when exceeded.

## Key Takeaway

Model serving transforms a single-use script into a production-ready service. The key patterns are: load the model once at startup, handle concurrency safely, stream responses for better UX, expose health checks for orchestration, and shut down gracefully. FastAPI provides an excellent foundation for building ML APIs, and these patterns transfer directly to more sophisticated serving frameworks like vLLM and TGI.
