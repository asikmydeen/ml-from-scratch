# Step 05: Monitoring ML Systems — Knowing When Things Go Wrong

## Prerequisites
- Understanding of model serving (Steps 01-02)
- Basic understanding of HTTP APIs and metrics
- Familiarity with the concept of observability (logs, metrics, traces)
- Basic Python scripting

## The Big Idea

An ML system in production without monitoring is a ticking time bomb. Unlike traditional software where bugs are deterministic (same input always produces the same wrong output), ML systems can degrade silently. The model might start producing lower-quality outputs due to data drift, a GPU might be throttling due to thermal issues, latency might be creeping up as the KV cache fills, or a memory leak might be slowly consuming all available RAM. Without monitoring, you discover these problems when users complain — by which time the damage is done.

ML monitoring has unique challenges beyond standard application monitoring. You need to track not just whether the server is up (health checks) and how fast it responds (latency), but also model-specific metrics: tokens generated per second (throughput), GPU utilization and memory (hardware health), cache hit rates (efficiency), and output quality signals (model health). The standard approach is Prometheus for metrics collection and Grafana for visualization, often paired with structured logging for debugging.

The key metrics for an ML serving system fall into four categories. First, request metrics: latency (p50, p95, p99), throughput (requests per second), error rate, and queue depth. Second, model metrics: tokens per second, time to first token (TTFT), inter-token latency (ITL), and generation length distribution. Third, hardware metrics: GPU utilization, GPU memory usage, CPU usage, and system RAM. Fourth, business metrics: cost per request, cache hit rate, and user satisfaction signals.

Prometheus works by "scraping" — it periodically pulls metrics from a `/metrics` endpoint on your server. Your server maintains counters, histograms, and gauges that Prometheus reads. This is the opposite of "pushing" metrics (like StatsD), and it works well because Prometheus controls the scrape rate and can detect when a target goes down. Grafana connects to Prometheus as a data source and provides dashboards for visualizing these metrics over time.

This step adds Prometheus instrumentation to a FastAPI ML server and demonstrates all four categories of metrics.

## Key Concepts

### 1. Metric Types

```
Type        | What it tracks              | Example
------------|-----------------------------|---------------------------------
Counter     | Cumulative total (only up)  | Total requests, total tokens
Gauge       | Current value (up or down)  | GPU memory used, queue depth
Histogram   | Distribution of values      | Request latency distribution
Summary     | Similar to histogram        | Latency percentiles (client-side)

Counter: requests_total = 1, 2, 3, 4, 5, ...  (never decreases)
Gauge:   gpu_memory_used = 4.2, 4.5, 3.8, 4.1  (fluctuates)
Histogram: latency_seconds = [0.1, 0.2, 0.15, 0.3, ...]  (bucketed)
```

### 2. Prometheus Metric Naming

```
Convention: <namespace>_<subsystem>_<name>_<unit>

Examples:
  ml_api_request_duration_seconds       # Histogram
  ml_api_requests_total                 # Counter (always _total suffix)
  ml_api_tokens_generated_total         # Counter
  ml_api_gpu_memory_bytes               # Gauge
  ml_api_active_requests                # Gauge
  ml_api_model_load_duration_seconds    # Gauge

Labels add dimensions:
  ml_api_requests_total{method="POST", endpoint="/v1/chat/completions", status="200"}
  ml_api_request_duration_seconds{endpoint="/v1/chat/completions", quantile="0.95"}
```

### 3. Key ML Metrics

```
Category     | Metric                        | Type      | Why It Matters
-------------|-------------------------------|-----------|------------------------------
Request      | request_duration_seconds      | Histogram | User-facing latency
Request      | requests_total                | Counter   | Traffic volume
Request      | active_requests               | Gauge     | Current load
Request      | errors_total                  | Counter   | Reliability
Model        | tokens_generated_total        | Counter   | Throughput
Model        | time_to_first_token_seconds   | Histogram | Responsiveness (streaming)
Model        | generation_length_tokens      | Histogram | Output distribution
Hardware     | gpu_utilization_percent       | Gauge     | GPU efficiency
Hardware     | gpu_memory_used_bytes         | Gauge     | Memory pressure
Hardware     | gpu_memory_total_bytes        | Gauge     | Capacity
Cache        | cache_hits_total              | Counter   | Cache effectiveness
Cache        | cache_misses_total            | Counter   | Cache misses
```

### 4. Prometheus in FastAPI

```python
from prometheus_client import (
    Counter, Histogram, Gauge,
    generate_latest, CONTENT_TYPE_LATEST,
)
from fastapi import FastAPI, Response

# Define metrics
REQUEST_COUNT = Counter(
    'ml_api_requests_total',
    'Total requests',
    ['method', 'endpoint', 'status'],
)

REQUEST_LATENCY = Histogram(
    'ml_api_request_duration_seconds',
    'Request latency',
    ['endpoint'],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)

# Expose /metrics endpoint
app = FastAPI()

@app.get("/metrics")
async def metrics():
    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )
```

### 5. Alerting Rules

```
Critical alerts (page someone):
  - Error rate > 5% for 5 minutes
  - P95 latency > 10 seconds for 5 minutes
  - GPU memory > 95% for 10 minutes
  - Health check failing for 2 minutes

Warning alerts (notify via Slack):
  - Error rate > 1% for 15 minutes
  - P95 latency > 5 seconds for 15 minutes
  - GPU utilization < 10% for 30 minutes (wasting money)
  - Cache hit rate < 50% for 1 hour

Prometheus alerting rule example:
  - alert: HighErrorRate
    expr: rate(ml_api_errors_total[5m]) / rate(ml_api_requests_total[5m]) > 0.05
    for: 5m
    labels:
      severity: critical
    annotations:
      summary: "Error rate above 5%"
```

### 6. Structured Logging

```python
import json
import logging

# JSON structured logging for machine-parseable logs
def log_request(request_id, prompt_tokens, completion_tokens, latency_ms, status):
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "request_id": request_id,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_ms": latency_ms,
        "status": status,
        "model": "gpt2",
    }
    logging.info(json.dumps(log_entry))

# Example output:
# {"timestamp": "2024-01-15T10:30:00", "request_id": "abc123",
#  "prompt_tokens": 50, "completion_tokens": 100,
#  "latency_ms": 1250, "status": 200, "model": "gpt2"}
```

## Code Walkthrough

**Files:**
- `monitoring_demo.py` — Adds comprehensive Prometheus metrics to a FastAPI ML server: request counters, latency histograms, token throughput, GPU metrics, cache metrics, and a simulated load test. Includes a `/metrics` endpoint and demonstrates how to instrument every aspect of an ML serving system.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module15_deployment/step05_monitoring/

# Run the demo (includes simulated load test)
python monitoring_demo.py

# Run as a monitored server (with Prometheus endpoint)
python monitoring_demo.py --serve

# Then scrape metrics:
# curl http://localhost:8000/metrics
```

Expected runtime: 2-3 minutes for the self-test, continuous for server mode.

## Exercises

1. **Grafana Dashboard**: Set up Grafana (Docker: `docker run -p 3000:3000 grafana/grafana`) and create a dashboard showing request latency, throughput, and GPU utilization from your Prometheus metrics.

2. **Custom Alerts**: Write Prometheus alerting rules for: high latency, high error rate, GPU memory near capacity, and low cache hit rate. Test them by injecting failures.

3. **Latency Breakdown**: Add separate metrics for: tokenization time, prefill time, decode time, and detokenization time. Which phase dominates at different prompt lengths?

4. **Log Analysis**: Implement structured JSON logging for every request. Write a script that parses the logs and produces a summary report (average latency, error rate, token distribution).

5. **Load Testing**: Write a script that sends increasing load (1, 5, 10, 20, 50 concurrent requests) and records how metrics change. At what point does latency degrade? What is the maximum throughput?

## Key Takeaway

ML monitoring goes beyond uptime and latency. You need to track model-specific metrics (tokens/sec, TTFT, generation quality), hardware metrics (GPU utilization, memory), and business metrics (cost, cache efficiency). Prometheus provides the collection layer, Grafana the visualization, and alerting rules ensure you know about problems before users do. The investment in monitoring pays for itself the first time it catches a silent degradation that would otherwise go unnoticed.
