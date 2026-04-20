"""
Monitoring ML Systems with Prometheus Metrics
================================================

This script demonstrates:
1. Defining Prometheus metrics (counters, histograms, gauges)
2. Instrumenting a FastAPI ML server with metrics
3. Tracking request latency, throughput, errors, and tokens
4. Monitoring GPU utilization and memory
5. Cache hit/miss tracking
6. Simulated load test with metric collection
7. Generating a metrics report

Can run as:
  - Self-test mode: python monitoring_demo.py (simulates load, prints report)
  - Server mode: python monitoring_demo.py --serve (exposes /metrics endpoint)

Prometheus client library: pip install prometheus-client
"""

import argparse
import json
import random
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime
from threading import Lock

# ============================================================
# Section 1: Metric Definitions
# ============================================================
# These metrics follow Prometheus naming conventions:
#   <namespace>_<subsystem>_<name>_<unit>
#
# We define them here even without the prometheus_client library,
# using a simple simulation layer for portability.

# Try to import prometheus_client; fall back to simulation
try:
    from prometheus_client import (
        Counter,
        Gauge,
        Histogram,
        Info,
        generate_latest,
        CONTENT_TYPE_LATEST,
        REGISTRY,
    )
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False


class SimulatedMetric:
    """Simple metric simulation when prometheus_client is not installed."""

    def __init__(self, name, description, labels=None, buckets=None):
        self.name = name
        self.description = description
        self.label_names = labels or []
        self._values = defaultdict(float)
        self._observations = defaultdict(list)

    def labels(self, *args, **kwargs):
        key = str(args) + str(kwargs)
        return SimulatedLabeledMetric(self, key)

    def inc(self, amount=1):
        self._values["default"] += amount

    def dec(self, amount=1):
        self._values["default"] -= amount

    def set(self, value):
        self._values["default"] = value

    def observe(self, value):
        self._observations["default"].append(value)

    def get_value(self, key="default"):
        return self._values.get(key, 0)

    def get_observations(self, key="default"):
        return self._observations.get(key, [])


class SimulatedLabeledMetric:
    """Labeled metric simulation."""

    def __init__(self, parent, key):
        self.parent = parent
        self.key = key

    def inc(self, amount=1):
        self.parent._values[self.key] += amount

    def dec(self, amount=1):
        self.parent._values[self.key] -= amount

    def set(self, value):
        self.parent._values[self.key] = value

    def observe(self, value):
        self.parent._observations[self.key].append(value)


def create_metrics():
    """Create all Prometheus metrics for the ML API."""
    metrics = {}

    if PROMETHEUS_AVAILABLE:
        # -- Request Metrics --
        metrics["request_count"] = Counter(
            "ml_api_requests_total",
            "Total number of API requests",
            ["method", "endpoint", "status"],
        )
        metrics["request_latency"] = Histogram(
            "ml_api_request_duration_seconds",
            "Request latency in seconds",
            ["endpoint"],
            buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0],
        )
        metrics["active_requests"] = Gauge(
            "ml_api_active_requests",
            "Number of requests currently being processed",
        )
        metrics["errors"] = Counter(
            "ml_api_errors_total",
            "Total number of errors",
            ["endpoint", "error_type"],
        )

        # -- Model Metrics --
        metrics["tokens_generated"] = Counter(
            "ml_api_tokens_generated_total",
            "Total tokens generated",
        )
        metrics["prompt_tokens"] = Counter(
            "ml_api_prompt_tokens_total",
            "Total prompt tokens processed",
        )
        metrics["ttft"] = Histogram(
            "ml_api_time_to_first_token_seconds",
            "Time to first token (streaming)",
            buckets=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0],
        )
        metrics["generation_length"] = Histogram(
            "ml_api_generation_length_tokens",
            "Number of tokens in each generation",
            buckets=[10, 25, 50, 100, 200, 500, 1000],
        )

        # -- Hardware Metrics --
        metrics["gpu_utilization"] = Gauge(
            "ml_api_gpu_utilization_percent",
            "GPU utilization percentage",
            ["gpu_id"],
        )
        metrics["gpu_memory_used"] = Gauge(
            "ml_api_gpu_memory_used_bytes",
            "GPU memory used in bytes",
            ["gpu_id"],
        )
        metrics["gpu_memory_total"] = Gauge(
            "ml_api_gpu_memory_total_bytes",
            "GPU total memory in bytes",
            ["gpu_id"],
        )
        metrics["gpu_temperature"] = Gauge(
            "ml_api_gpu_temperature_celsius",
            "GPU temperature",
            ["gpu_id"],
        )

        # -- Cache Metrics --
        metrics["cache_hits"] = Counter(
            "ml_api_cache_hits_total",
            "Total cache hits",
        )
        metrics["cache_misses"] = Counter(
            "ml_api_cache_misses_total",
            "Total cache misses",
        )
        metrics["cache_size"] = Gauge(
            "ml_api_cache_entries",
            "Number of entries in response cache",
        )

        # -- System Metrics --
        metrics["model_loaded"] = Gauge(
            "ml_api_model_loaded",
            "Whether the model is loaded (1=yes, 0=no)",
        )
        metrics["uptime"] = Gauge(
            "ml_api_uptime_seconds",
            "Server uptime in seconds",
        )

    else:
        # Simulated metrics (same interface)
        metric_defs = [
            ("request_count", "Total requests", ["method", "endpoint", "status"]),
            ("request_latency", "Request latency", ["endpoint"]),
            ("active_requests", "Active requests", []),
            ("errors", "Total errors", ["endpoint", "error_type"]),
            ("tokens_generated", "Tokens generated", []),
            ("prompt_tokens", "Prompt tokens", []),
            ("ttft", "Time to first token", []),
            ("generation_length", "Generation length", []),
            ("gpu_utilization", "GPU utilization", ["gpu_id"]),
            ("gpu_memory_used", "GPU memory used", ["gpu_id"]),
            ("gpu_memory_total", "GPU memory total", ["gpu_id"]),
            ("gpu_temperature", "GPU temperature", ["gpu_id"]),
            ("cache_hits", "Cache hits", []),
            ("cache_misses", "Cache misses", []),
            ("cache_size", "Cache entries", []),
            ("model_loaded", "Model loaded", []),
            ("uptime", "Uptime seconds", []),
        ]
        for name, desc, labels in metric_defs:
            metrics[name] = SimulatedMetric(name, desc, labels)

    return metrics


# ============================================================
# Section 2: Metric Collection Helpers
# ============================================================

class MetricsCollector:
    """
    Collects and records metrics for an ML serving system.

    This class wraps Prometheus metrics and provides convenient
    methods for recording different types of events.
    """

    def __init__(self, metrics: dict):
        self.metrics = metrics
        self.start_time = time.time()
        self._request_log = []  # Structured log of all requests
        self._lock = Lock()

    def record_request(self, method: str, endpoint: str, status: int,
                       latency: float, prompt_tokens: int,
                       completion_tokens: int, cached: bool = False):
        """Record a complete request with all its metrics."""
        m = self.metrics

        # Request metrics
        m["request_count"].labels(
            method=method, endpoint=endpoint, status=str(status)
        ).inc()
        m["request_latency"].labels(endpoint=endpoint).observe(latency)

        # Token metrics
        m["prompt_tokens"].inc(prompt_tokens)
        m["tokens_generated"].inc(completion_tokens)
        m["generation_length"].observe(completion_tokens)

        # Cache metrics
        if cached:
            m["cache_hits"].inc()
        else:
            m["cache_misses"].inc()

        # Error tracking
        if status >= 400:
            error_type = "client_error" if status < 500 else "server_error"
            m["errors"].labels(endpoint=endpoint, error_type=error_type).inc()

        # Structured log entry
        with self._lock:
            self._request_log.append({
                "timestamp": datetime.now().isoformat(),
                "request_id": uuid.uuid4().hex[:8],
                "method": method,
                "endpoint": endpoint,
                "status": status,
                "latency_ms": latency * 1000,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cached": cached,
            })

    def record_ttft(self, seconds: float):
        """Record time to first token for a streaming request."""
        self.metrics["ttft"].observe(seconds)

    def update_gpu_metrics(self, gpu_id: str, utilization: float,
                           memory_used: int, memory_total: int,
                           temperature: float):
        """Update GPU hardware metrics."""
        m = self.metrics
        m["gpu_utilization"].labels(gpu_id=gpu_id).set(utilization)
        m["gpu_memory_used"].labels(gpu_id=gpu_id).set(memory_used)
        m["gpu_memory_total"].labels(gpu_id=gpu_id).set(memory_total)
        m["gpu_temperature"].labels(gpu_id=gpu_id).set(temperature)

    def set_model_loaded(self, loaded: bool):
        """Set whether the model is loaded."""
        self.metrics["model_loaded"].set(1 if loaded else 0)

    def update_active_requests(self, delta: int):
        """Increment or decrement active request count."""
        if delta > 0:
            self.metrics["active_requests"].inc(delta)
        else:
            self.metrics["active_requests"].dec(abs(delta))

    def update_cache_size(self, size: int):
        """Set the current cache size."""
        self.metrics["cache_size"].set(size)

    def update_uptime(self):
        """Update the uptime metric."""
        self.metrics["uptime"].set(time.time() - self.start_time)

    def get_request_log(self) -> list:
        """Return the structured request log."""
        with self._lock:
            return list(self._request_log)

    def generate_report(self) -> dict:
        """Generate a summary report from collected metrics."""
        log = self.get_request_log()

        if not log:
            return {"total_requests": 0}

        latencies = [r["latency_ms"] for r in log]
        statuses = [r["status"] for r in log]
        prompt_tokens = [r["prompt_tokens"] for r in log]
        completion_tokens = [r["completion_tokens"] for r in log]
        cached = [r["cached"] for r in log]

        total = len(log)
        errors = sum(1 for s in statuses if s >= 400)
        cache_hits = sum(1 for c in cached if c)

        # Percentile calculation
        sorted_lat = sorted(latencies)
        p50_idx = int(total * 0.50)
        p95_idx = int(total * 0.95)
        p99_idx = int(total * 0.99)

        return {
            "total_requests": total,
            "error_count": errors,
            "error_rate": errors / total if total > 0 else 0,
            "latency_ms": {
                "mean": sum(latencies) / total,
                "p50": sorted_lat[min(p50_idx, total - 1)],
                "p95": sorted_lat[min(p95_idx, total - 1)],
                "p99": sorted_lat[min(p99_idx, total - 1)],
                "min": min(latencies),
                "max": max(latencies),
            },
            "tokens": {
                "total_prompt": sum(prompt_tokens),
                "total_completion": sum(completion_tokens),
                "avg_prompt": sum(prompt_tokens) / total,
                "avg_completion": sum(completion_tokens) / total,
            },
            "cache": {
                "hits": cache_hits,
                "misses": total - cache_hits,
                "hit_rate": cache_hits / total if total > 0 else 0,
            },
            "throughput": {
                "requests_per_second": total / (sum(latencies) / 1000) if latencies else 0,
                "tokens_per_second": sum(completion_tokens) / (sum(latencies) / 1000) if latencies else 0,
            },
        }


# ============================================================
# Section 3: GPU Metrics Collection
# ============================================================

def get_real_gpu_metrics() -> list:
    """
    Get real GPU metrics via nvidia-smi or PyTorch.

    Returns a list of dicts with GPU info, or empty list if no GPU.
    """
    gpu_metrics = []

    # Try PyTorch first
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                mem_allocated = torch.cuda.memory_allocated(i)
                mem_total = getattr(props, 'total_memory', getattr(props, 'total_mem', 0))
                gpu_metrics.append({
                    "gpu_id": str(i),
                    "name": props.name,
                    "utilization": 0.0,  # PyTorch doesn't expose this directly
                    "memory_used": mem_allocated,
                    "memory_total": mem_total,
                    "temperature": 0.0,  # Not available via PyTorch
                })
            return gpu_metrics
    except ImportError:
        pass

    # Try nvidia-smi
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            for line in result.stdout.strip().split("\n"):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 6:
                    gpu_metrics.append({
                        "gpu_id": parts[0],
                        "name": parts[1],
                        "utilization": float(parts[2]),
                        "memory_used": int(float(parts[3]) * 1024 * 1024),  # MB to bytes
                        "memory_total": int(float(parts[4]) * 1024 * 1024),
                        "temperature": float(parts[5]),
                    })
            return gpu_metrics
    except Exception:
        pass

    return []


def simulate_gpu_metrics() -> list:
    """Simulate GPU metrics for demonstration purposes."""
    return [{
        "gpu_id": "0",
        "name": "NVIDIA L40S (simulated)",
        "utilization": random.uniform(30, 90),
        "memory_used": int(random.uniform(8, 38) * 1024 * 1024 * 1024),  # 8-38 GB
        "memory_total": 46 * 1024 * 1024 * 1024,  # 46 GB
        "temperature": random.uniform(45, 75),
    }]


# ============================================================
# Section 4: Simulated Load Test
# ============================================================

def simulate_request() -> dict:
    """
    Simulate a single ML API request with realistic characteristics.

    Returns a dict with request details and metrics.
    """
    # Simulate different request types
    request_type = random.choices(
        ["chat_completion", "embedding", "health"],
        weights=[0.7, 0.2, 0.1],
    )[0]

    if request_type == "chat_completion":
        # Chat completions: variable latency based on tokens
        prompt_tokens = random.randint(10, 500)
        completion_tokens = random.randint(20, 300)

        # Latency model: base + per-token cost
        base_latency = random.uniform(0.05, 0.2)  # Prefill
        per_token_latency = random.uniform(0.01, 0.03)  # Per decode step
        latency = base_latency + (completion_tokens * per_token_latency)

        # Add noise and occasional slow requests
        latency *= random.uniform(0.8, 1.2)
        if random.random() < 0.05:  # 5% chance of slow request
            latency *= random.uniform(2, 5)

        # Cache hit: same prompt seen before
        cached = random.random() < 0.2  # 20% cache hit rate
        if cached:
            latency = random.uniform(0.001, 0.01)  # Cache is fast
            completion_tokens = 0  # Cached, no generation

        # Errors: occasional failures
        if random.random() < 0.02:  # 2% error rate
            status = random.choice([500, 503, 429])
            completion_tokens = 0
        else:
            status = 200

        return {
            "method": "POST",
            "endpoint": "/v1/chat/completions",
            "status": status,
            "latency": latency,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached": cached,
            "ttft": base_latency * random.uniform(0.3, 0.7) if status == 200 else None,
        }

    elif request_type == "embedding":
        prompt_tokens = random.randint(5, 200)
        latency = random.uniform(0.01, 0.1)
        return {
            "method": "POST",
            "endpoint": "/v1/embeddings",
            "status": 200,
            "latency": latency,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 0,
            "cached": random.random() < 0.3,
            "ttft": None,
        }

    else:  # health
        return {
            "method": "GET",
            "endpoint": "/health",
            "status": 200,
            "latency": random.uniform(0.001, 0.005),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached": False,
            "ttft": None,
        }


def run_load_simulation(collector: MetricsCollector, num_requests: int = 200):
    """
    Simulate a load test and collect metrics.

    Sends `num_requests` simulated requests and records all metrics.
    """
    print(f"  Simulating {num_requests} requests...")
    print()

    start_time = time.time()
    cache_size = 0

    for i in range(num_requests):
        req = simulate_request()

        # Record the request
        collector.record_request(
            method=req["method"],
            endpoint=req["endpoint"],
            status=req["status"],
            latency=req["latency"],
            prompt_tokens=req["prompt_tokens"],
            completion_tokens=req["completion_tokens"],
            cached=req["cached"],
        )

        # Record TTFT for streaming requests
        if req["ttft"] is not None:
            collector.record_ttft(req["ttft"])

        # Update cache size
        if not req["cached"] and req["status"] == 200:
            cache_size += 1
        collector.update_cache_size(min(cache_size, 1000))

        # Simulate active request tracking
        collector.update_active_requests(1)
        collector.update_active_requests(-1)

        # Periodically update GPU metrics
        if i % 20 == 0:
            gpu_metrics = get_real_gpu_metrics()
            if not gpu_metrics:
                gpu_metrics = simulate_gpu_metrics()

            for gpu in gpu_metrics:
                collector.update_gpu_metrics(
                    gpu_id=gpu["gpu_id"],
                    utilization=gpu["utilization"],
                    memory_used=gpu["memory_used"],
                    memory_total=gpu["memory_total"],
                    temperature=gpu["temperature"],
                )

        # Progress indicator
        if (i + 1) % 50 == 0:
            elapsed = time.time() - start_time
            print(f"    Processed {i + 1}/{num_requests} requests ({elapsed:.1f}s)")

    collector.update_uptime()
    elapsed = time.time() - start_time
    print(f"\n  Completed {num_requests} requests in {elapsed:.2f}s")
    print(f"  Simulated throughput: {num_requests / elapsed:.0f} req/s")


# ============================================================
# Section 5: Metrics Report
# ============================================================

def print_metrics_report(collector: MetricsCollector):
    """Print a comprehensive metrics report."""
    report = collector.generate_report()

    print()
    print("  " + "=" * 54)
    print("  METRICS REPORT")
    print("  " + "=" * 54)

    # Request metrics
    print()
    print("  --- Request Metrics ---")
    print(f"  Total requests:      {report['total_requests']}")
    print(f"  Error count:         {report['error_count']}")
    print(f"  Error rate:          {report['error_rate']:.2%}")
    print()
    lat = report["latency_ms"]
    print(f"  Latency (ms):")
    print(f"    Mean:              {lat['mean']:.1f}")
    print(f"    P50 (median):      {lat['p50']:.1f}")
    print(f"    P95:               {lat['p95']:.1f}")
    print(f"    P99:               {lat['p99']:.1f}")
    print(f"    Min:               {lat['min']:.1f}")
    print(f"    Max:               {lat['max']:.1f}")

    # Token metrics
    print()
    print("  --- Token Metrics ---")
    tok = report["tokens"]
    print(f"  Total prompt tokens:     {tok['total_prompt']:,}")
    print(f"  Total completion tokens: {tok['total_completion']:,}")
    print(f"  Avg prompt tokens:       {tok['avg_prompt']:.0f}")
    print(f"  Avg completion tokens:   {tok['avg_completion']:.0f}")

    # Cache metrics
    print()
    print("  --- Cache Metrics ---")
    cache = report["cache"]
    print(f"  Cache hits:          {cache['hits']}")
    print(f"  Cache misses:        {cache['misses']}")
    print(f"  Hit rate:            {cache['hit_rate']:.2%}")

    # Throughput
    print()
    print("  --- Throughput ---")
    tp = report["throughput"]
    print(f"  Requests/sec:        {tp['requests_per_second']:.1f}")
    print(f"  Tokens/sec:          {tp['tokens_per_second']:.0f}")

    # GPU metrics (latest snapshot)
    print()
    print("  --- GPU Metrics (latest snapshot) ---")
    gpu_metrics = get_real_gpu_metrics()
    if not gpu_metrics:
        gpu_metrics = simulate_gpu_metrics()
        print("  (simulated)")

    for gpu in gpu_metrics:
        mem_used_gb = gpu["memory_used"] / (1024 ** 3)
        mem_total_gb = gpu["memory_total"] / (1024 ** 3)
        print(f"  GPU {gpu['gpu_id']}: {gpu['name']}")
        print(f"    Utilization:       {gpu['utilization']:.1f}%")
        print(f"    Memory:            {mem_used_gb:.1f} / {mem_total_gb:.1f} GB "
              f"({mem_used_gb / mem_total_gb * 100:.0f}%)")
        print(f"    Temperature:       {gpu['temperature']:.0f} C")


# ============================================================
# Section 6: Prometheus Metrics Output
# ============================================================

def print_prometheus_format(collector: MetricsCollector):
    """Show what the /metrics endpoint would return."""
    print()
    print("  " + "=" * 54)
    print("  PROMETHEUS /metrics OUTPUT (sample)")
    print("  " + "=" * 54)
    print()

    if PROMETHEUS_AVAILABLE:
        # Real Prometheus output
        output = generate_latest().decode("utf-8")
        # Show first 80 lines
        lines = output.split("\n")
        for line in lines[:80]:
            print(f"  {line}")
        if len(lines) > 80:
            print(f"  ... ({len(lines) - 80} more lines)")
    else:
        # Simulated Prometheus format
        report = collector.generate_report()
        lines = [
            "# HELP ml_api_requests_total Total number of API requests",
            "# TYPE ml_api_requests_total counter",
            f'ml_api_requests_total{{method="POST",endpoint="/v1/chat/completions",status="200"}} {int(report["total_requests"] * 0.68)}',
            f'ml_api_requests_total{{method="POST",endpoint="/v1/embeddings",status="200"}} {int(report["total_requests"] * 0.2)}',
            f'ml_api_requests_total{{method="GET",endpoint="/health",status="200"}} {int(report["total_requests"] * 0.1)}',
            f'ml_api_requests_total{{method="POST",endpoint="/v1/chat/completions",status="500"}} {report["error_count"]}',
            "",
            "# HELP ml_api_request_duration_seconds Request latency in seconds",
            "# TYPE ml_api_request_duration_seconds histogram",
            f'ml_api_request_duration_seconds_bucket{{endpoint="/v1/chat/completions",le="0.1"}} {int(report["total_requests"] * 0.1)}',
            f'ml_api_request_duration_seconds_bucket{{endpoint="/v1/chat/completions",le="0.5"}} {int(report["total_requests"] * 0.3)}',
            f'ml_api_request_duration_seconds_bucket{{endpoint="/v1/chat/completions",le="1.0"}} {int(report["total_requests"] * 0.5)}',
            f'ml_api_request_duration_seconds_bucket{{endpoint="/v1/chat/completions",le="2.5"}} {int(report["total_requests"] * 0.7)}',
            f'ml_api_request_duration_seconds_bucket{{endpoint="/v1/chat/completions",le="5.0"}} {int(report["total_requests"] * 0.9)}',
            f'ml_api_request_duration_seconds_bucket{{endpoint="/v1/chat/completions",le="+Inf"}} {report["total_requests"]}',
            f'ml_api_request_duration_seconds_sum{{endpoint="/v1/chat/completions"}} {report["latency_ms"]["mean"] * report["total_requests"] / 1000:.2f}',
            f'ml_api_request_duration_seconds_count{{endpoint="/v1/chat/completions"}} {report["total_requests"]}',
            "",
            "# HELP ml_api_tokens_generated_total Total tokens generated",
            "# TYPE ml_api_tokens_generated_total counter",
            f"ml_api_tokens_generated_total {report['tokens']['total_completion']}",
            "",
            "# HELP ml_api_prompt_tokens_total Total prompt tokens processed",
            "# TYPE ml_api_prompt_tokens_total counter",
            f"ml_api_prompt_tokens_total {report['tokens']['total_prompt']}",
            "",
            "# HELP ml_api_gpu_utilization_percent GPU utilization",
            "# TYPE ml_api_gpu_utilization_percent gauge",
            f'ml_api_gpu_utilization_percent{{gpu_id="0"}} {random.uniform(40, 80):.1f}',
            "",
            "# HELP ml_api_gpu_memory_used_bytes GPU memory used",
            "# TYPE ml_api_gpu_memory_used_bytes gauge",
            f'ml_api_gpu_memory_used_bytes{{gpu_id="0"}} {int(random.uniform(8, 38) * 1024 ** 3)}',
            "",
            "# HELP ml_api_cache_hits_total Cache hits",
            "# TYPE ml_api_cache_hits_total counter",
            f"ml_api_cache_hits_total {report['cache']['hits']}",
            "",
            "# HELP ml_api_cache_misses_total Cache misses",
            "# TYPE ml_api_cache_misses_total counter",
            f"ml_api_cache_misses_total {report['cache']['misses']}",
        ]

        for line in lines:
            print(f"  {line}")


# ============================================================
# Section 7: Structured Log Output
# ============================================================

def print_structured_logs(collector: MetricsCollector, num_entries: int = 10):
    """Show sample structured log entries."""
    print()
    print("  " + "=" * 54)
    print("  STRUCTURED LOG ENTRIES (sample)")
    print("  " + "=" * 54)
    print()

    log = collector.get_request_log()
    for entry in log[:num_entries]:
        print(f"  {json.dumps(entry)}")

    if len(log) > num_entries:
        print(f"  ... ({len(log) - num_entries} more entries)")

    print()
    print("  Structured logs enable:")
    print("    - Machine-parseable format (JSON)")
    print("    - Easy filtering (by status, endpoint, latency)")
    print("    - Aggregation (avg latency per endpoint)")
    print("    - Alerting (error rate thresholds)")
    print("    - Debugging (trace specific request IDs)")


# ============================================================
# Section 8: FastAPI Server Mode
# ============================================================

def create_monitored_app():
    """Create a FastAPI app with Prometheus metrics instrumentation."""
    try:
        from fastapi import FastAPI, Response
        from fastapi.responses import JSONResponse
    except ImportError:
        print("FastAPI not installed. Install: pip install fastapi uvicorn")
        return None

    app = FastAPI(
        title="Monitored ML API",
        description="ML API with Prometheus metrics",
        version="1.0.0",
    )

    metrics = create_metrics()
    collector = MetricsCollector(metrics)
    collector.set_model_loaded(True)

    @app.get("/health")
    async def health():
        collector.update_uptime()
        return {"status": "healthy"}

    @app.get("/metrics")
    async def metrics_endpoint():
        collector.update_uptime()
        # Update GPU metrics on each scrape
        gpu = get_real_gpu_metrics()
        if gpu:
            for g in gpu:
                collector.update_gpu_metrics(
                    gpu_id=g["gpu_id"],
                    utilization=g["utilization"],
                    memory_used=g["memory_used"],
                    memory_total=g["memory_total"],
                    temperature=g["temperature"],
                )

        if PROMETHEUS_AVAILABLE:
            return Response(
                generate_latest(),
                media_type=CONTENT_TYPE_LATEST,
            )
        else:
            return JSONResponse(collector.generate_report())

    @app.get("/report")
    async def report():
        return collector.generate_report()

    return app


# ============================================================
# Section 9: Self-Test Mode
# ============================================================

def run_self_test():
    """Run the monitoring demo in self-test mode."""
    print("=" * 60)
    print("  ML MONITORING DEMO -- Self-Test Mode")
    print("=" * 60)
    print()
    print(f"  Prometheus client: {'installed' if PROMETHEUS_AVAILABLE else 'simulated'}")
    print()

    # Create metrics and collector
    metrics = create_metrics()
    collector = MetricsCollector(metrics)
    collector.set_model_loaded(True)

    # Run simulated load test
    print("  " + "-" * 56)
    print("  Phase 1: Simulated Load Test")
    print("  " + "-" * 56)
    print()
    run_load_simulation(collector, num_requests=200)

    # Print comprehensive report
    print()
    print("  " + "-" * 56)
    print("  Phase 2: Metrics Report")
    print("  " + "-" * 56)
    print_metrics_report(collector)

    # Show Prometheus format
    print()
    print("  " + "-" * 56)
    print("  Phase 3: Prometheus Format Output")
    print("  " + "-" * 56)
    print_prometheus_format(collector)

    # Show structured logs
    print()
    print("  " + "-" * 56)
    print("  Phase 4: Structured Logging")
    print("  " + "-" * 56)
    print_structured_logs(collector, num_entries=5)

    # Alerting rules reference
    print()
    print("  " + "-" * 56)
    print("  Phase 5: Alerting Rules Reference")
    print("  " + "-" * 56)
    print()
    print("  Critical Alerts (page someone):")
    print("    - Error rate > 5% for 5 min")
    print("      expr: rate(ml_api_errors_total[5m])")
    print("            / rate(ml_api_requests_total[5m]) > 0.05")
    print("    - P95 latency > 10s for 5 min")
    print("      expr: histogram_quantile(0.95,")
    print("            rate(ml_api_request_duration_seconds_bucket[5m])) > 10")
    print("    - GPU memory > 95% for 10 min")
    print("      expr: ml_api_gpu_memory_used_bytes")
    print("            / ml_api_gpu_memory_total_bytes > 0.95")
    print()
    print("  Warning Alerts (Slack notification):")
    print("    - Cache hit rate < 50% for 1 hour")
    print("      expr: rate(ml_api_cache_hits_total[1h])")
    print("            / (rate(ml_api_cache_hits_total[1h])")
    print("            + rate(ml_api_cache_misses_total[1h])) < 0.5")
    print("    - GPU utilization < 10% for 30 min (wasting money)")
    print("      expr: ml_api_gpu_utilization_percent < 10")

    # Summary
    print()
    print("=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print("""
  ML monitoring covers four metric categories:

  1. REQUEST METRICS: Latency, throughput, errors, queue depth
     - Most important: P95 latency and error rate
     - Use histograms for latency (not averages!)

  2. MODEL METRICS: Tokens/sec, TTFT, generation length
     - TTFT matters most for streaming UX
     - Track tokens/sec for capacity planning

  3. HARDWARE METRICS: GPU util, memory, temperature
     - High memory = risk of OOM
     - Low utilization = wasting money

  4. CACHE METRICS: Hit rate, size, evictions
     - Good cache = fewer GPU cycles = lower cost
     - Monitor hit rate to tune cache size

  Stack: Prometheus (collection) + Grafana (visualization) + Alertmanager (alerts)

  To run as a monitored server:
    python monitoring_demo.py --serve
    curl http://localhost:8000/metrics
    """)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ML Monitoring Demo")
    parser.add_argument("--serve", action="store_true", help="Run as monitored server")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    args = parser.parse_args()

    if args.serve:
        app = create_monitored_app()
        if app:
            import uvicorn
            print("Starting monitored ML API server...")
            print(f"  Metrics: http://localhost:{args.port}/metrics")
            print(f"  Report:  http://localhost:{args.port}/report")
            print(f"  Health:  http://localhost:{args.port}/health")
            uvicorn.run(app, host="0.0.0.0", port=args.port)
        else:
            sys.exit(1)
    else:
        run_self_test()
