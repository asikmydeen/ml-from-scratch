"""
Cost Optimization for ML Inference
=====================================

This script demonstrates:
1. Self-hosting vs API cost comparison calculator
2. Response caching with LRU eviction and hit rate tracking
3. Model routing cost analysis (small vs large model)
4. Quantization cost impact calculator
5. Comprehensive cost optimization report with recommendations

No external dependencies required — pure calculation and simulation.
"""

import hashlib
import json
import math
import random
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional


# ============================================================
# Section 1: Pricing Data
# ============================================================

# GPU instance pricing (approximate, USD per hour, on-demand)
GPU_PRICING = {
    "A10G (24GB)": {"hourly": 1.00, "spot": 0.35, "memory_gb": 24, "fp16_tflops": 31},
    "A100 40GB": {"hourly": 3.00, "spot": 1.10, "memory_gb": 40, "fp16_tflops": 78},
    "A100 80GB": {"hourly": 4.00, "spot": 1.50, "memory_gb": 80, "fp16_tflops": 78},
    "H100 80GB": {"hourly": 6.00, "spot": 2.50, "memory_gb": 80, "fp16_tflops": 267},
    "L40S (48GB)": {"hourly": 1.80, "spot": 0.70, "memory_gb": 48, "fp16_tflops": 73},
    "T4 (16GB)": {"hourly": 0.50, "spot": 0.15, "memory_gb": 16, "fp16_tflops": 8},
}

# API pricing (USD per 1M tokens)
API_PRICING = {
    "GPT-4o": {"input": 2.50, "output": 10.00},
    "GPT-4o-mini": {"input": 0.15, "output": 0.60},
    "GPT-3.5-turbo": {"input": 0.50, "output": 1.50},
    "Claude 3.5 Sonnet": {"input": 3.00, "output": 15.00},
    "Claude 3.5 Haiku": {"input": 0.80, "output": 4.00},
    "Gemini 1.5 Pro": {"input": 1.25, "output": 5.00},
    "Gemini 1.5 Flash": {"input": 0.075, "output": 0.30},
}

# Model memory requirements (approximate, FP16)
MODEL_MEMORY = {
    "GPT-2 (124M)": {"params_b": 0.124, "fp16_gb": 0.25, "int8_gb": 0.13, "int4_gb": 0.07},
    "Llama 3.2 3B": {"params_b": 3.0, "fp16_gb": 6.0, "int8_gb": 3.0, "int4_gb": 1.8},
    "Llama 3.1 8B": {"params_b": 8.0, "fp16_gb": 16.0, "int8_gb": 8.0, "int4_gb": 4.5},
    "Llama 3.1 70B": {"params_b": 70.0, "fp16_gb": 140.0, "int8_gb": 70.0, "int4_gb": 40.0},
    "Llama 3.1 405B": {"params_b": 405.0, "fp16_gb": 810.0, "int8_gb": 405.0, "int4_gb": 230.0},
    "Mistral 7B": {"params_b": 7.0, "fp16_gb": 14.0, "int8_gb": 7.0, "int4_gb": 4.0},
    "Mixtral 8x7B": {"params_b": 47.0, "fp16_gb": 94.0, "int8_gb": 47.0, "int4_gb": 27.0},
}


# ============================================================
# Section 2: Self-Hosting Cost Calculator
# ============================================================

@dataclass
class SelfHostingConfig:
    """Configuration for self-hosting cost calculation."""
    gpu_type: str = "L40S (48GB)"
    num_gpus: int = 1
    use_spot: bool = False
    hours_per_day: float = 24.0
    days_per_month: float = 30.0
    # Overhead costs
    networking_monthly: float = 50.0  # Data transfer, load balancer
    storage_monthly: float = 20.0  # Model weights, logs
    engineering_hours_monthly: float = 10.0  # Maintenance
    engineering_rate: float = 75.0  # $/hour


def calculate_self_hosting_cost(config: SelfHostingConfig) -> dict:
    """
    Calculate monthly self-hosting costs.

    Includes GPU compute, networking, storage, and engineering time.
    """
    gpu = GPU_PRICING[config.gpu_type]
    rate = gpu["spot"] if config.use_spot else gpu["hourly"]

    gpu_monthly = rate * config.num_gpus * config.hours_per_day * config.days_per_month
    engineering_monthly = config.engineering_hours_monthly * config.engineering_rate

    total = (
        gpu_monthly
        + config.networking_monthly
        + config.storage_monthly
        + engineering_monthly
    )

    return {
        "gpu_type": config.gpu_type,
        "num_gpus": config.num_gpus,
        "pricing": "spot" if config.use_spot else "on-demand",
        "gpu_hourly_rate": rate,
        "gpu_monthly": gpu_monthly,
        "networking_monthly": config.networking_monthly,
        "storage_monthly": config.storage_monthly,
        "engineering_monthly": engineering_monthly,
        "total_monthly": total,
        "cost_per_hour": total / (config.hours_per_day * config.days_per_month),
    }


# ============================================================
# Section 3: API Cost Calculator
# ============================================================

@dataclass
class APIUsageConfig:
    """Configuration for API cost calculation."""
    provider: str = "GPT-4o-mini"
    requests_per_day: int = 1000
    avg_prompt_tokens: int = 200
    avg_completion_tokens: int = 150
    days_per_month: float = 30.0


def calculate_api_cost(config: APIUsageConfig) -> dict:
    """
    Calculate monthly API costs based on token usage.

    Cost = (input_tokens * input_price + output_tokens * output_price) / 1M
    """
    pricing = API_PRICING[config.provider]

    daily_input_tokens = config.requests_per_day * config.avg_prompt_tokens
    daily_output_tokens = config.requests_per_day * config.avg_completion_tokens

    daily_input_cost = (daily_input_tokens / 1_000_000) * pricing["input"]
    daily_output_cost = (daily_output_tokens / 1_000_000) * pricing["output"]
    daily_total = daily_input_cost + daily_output_cost

    monthly_total = daily_total * config.days_per_month
    monthly_tokens = (daily_input_tokens + daily_output_tokens) * config.days_per_month

    cost_per_request = daily_total / config.requests_per_day if config.requests_per_day > 0 else 0

    return {
        "provider": config.provider,
        "requests_per_day": config.requests_per_day,
        "daily_input_tokens": daily_input_tokens,
        "daily_output_tokens": daily_output_tokens,
        "daily_cost": daily_total,
        "monthly_cost": monthly_total,
        "monthly_tokens": monthly_tokens,
        "cost_per_request": cost_per_request,
        "cost_per_1k_tokens": (daily_total / ((daily_input_tokens + daily_output_tokens) / 1000))
        if (daily_input_tokens + daily_output_tokens) > 0 else 0,
    }


# ============================================================
# Section 4: Break-Even Analysis
# ============================================================

def find_breakeven(self_hosting: SelfHostingConfig, api: APIUsageConfig) -> dict:
    """
    Find the request volume where self-hosting becomes cheaper than API.

    Increases request volume until API cost exceeds self-hosting cost.
    """
    hosting_cost = calculate_self_hosting_cost(self_hosting)["total_monthly"]

    # Binary search for break-even point
    low, high = 0, 1_000_000
    while low < high:
        mid = (low + high) // 2
        api_config = APIUsageConfig(
            provider=api.provider,
            requests_per_day=mid,
            avg_prompt_tokens=api.avg_prompt_tokens,
            avg_completion_tokens=api.avg_completion_tokens,
        )
        api_cost = calculate_api_cost(api_config)["monthly_cost"]

        if api_cost < hosting_cost:
            low = mid + 1
        else:
            high = mid

    breakeven_requests = low

    # Calculate costs at break-even
    api_at_breakeven = calculate_api_cost(APIUsageConfig(
        provider=api.provider,
        requests_per_day=breakeven_requests,
        avg_prompt_tokens=api.avg_prompt_tokens,
        avg_completion_tokens=api.avg_completion_tokens,
    ))

    return {
        "breakeven_requests_per_day": breakeven_requests,
        "breakeven_requests_per_month": breakeven_requests * 30,
        "self_hosting_monthly": hosting_cost,
        "api_monthly_at_breakeven": api_at_breakeven["monthly_cost"],
        "recommendation": (
            f"Below {breakeven_requests:,} req/day: use {api.provider} API. "
            f"Above {breakeven_requests:,} req/day: self-host."
        ),
    }


# ============================================================
# Section 5: Response Cache
# ============================================================

class ResponseCache:
    """
    LRU response cache for ML inference.

    Caches responses based on a hash of the request parameters.
    Tracks hit rates and cost savings.

    Key = hash(model + prompt + temperature + max_tokens)
    Value = (response, timestamp)
    """

    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache = OrderedDict()

        # Metrics
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.cost_saved = 0.0  # Estimated cost saved from cache hits

    def _make_key(self, model: str, prompt: str, temperature: float,
                  max_tokens: int) -> str:
        """Create a deterministic cache key from request parameters."""
        key_data = f"{model}|{prompt}|{temperature}|{max_tokens}"
        return hashlib.sha256(key_data.encode()).hexdigest()[:16]

    def get(self, model: str, prompt: str, temperature: float,
            max_tokens: int) -> Optional[str]:
        """
        Look up a cached response.

        Returns the cached response if found and not expired,
        otherwise returns None.
        """
        key = self._make_key(model, prompt, temperature, max_tokens)

        if key in self._cache:
            response, timestamp = self._cache[key]

            # Check TTL
            if time.time() - timestamp < self.ttl_seconds:
                # Move to end (most recently used)
                self._cache.move_to_end(key)
                self.hits += 1
                return response
            else:
                # Expired — remove and count as miss
                del self._cache[key]

        self.misses += 1
        return None

    def put(self, model: str, prompt: str, temperature: float,
            max_tokens: int, response: str, cost: float = 0.0):
        """
        Store a response in the cache.

        If the cache is full, evicts the least recently used entry.
        """
        key = self._make_key(model, prompt, temperature, max_tokens)

        # Evict if at capacity
        if len(self._cache) >= self.max_size and key not in self._cache:
            self._cache.popitem(last=False)  # Remove oldest (LRU)
            self.evictions += 1

        self._cache[key] = (response, time.time())

    def record_cost_saved(self, amount: float):
        """Record cost saved from a cache hit."""
        self.cost_saved += amount

    @property
    def size(self) -> int:
        return len(self._cache)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def stats(self) -> dict:
        return {
            "size": self.size,
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": self.hit_rate,
            "cost_saved": self.cost_saved,
        }


def simulate_cache_workload(cache: ResponseCache, num_requests: int = 1000,
                            unique_ratio: float = 0.7,
                            cost_per_request: float = 0.005) -> dict:
    """
    Simulate a realistic cache workload.

    unique_ratio: fraction of requests that are unique (not repeated).
    Lower unique_ratio = more cache hits = more savings.
    """
    # Generate a pool of prompts
    num_unique = int(num_requests * unique_ratio)
    prompt_pool = [f"Prompt {i}: What is the meaning of {random.choice(['life', 'love', 'science', 'art', 'code', 'data', 'ML', 'AI'])} in the context of {random.choice(['philosophy', 'technology', 'education', 'business'])}?"
                   for i in range(num_unique)]

    total_cost_without_cache = 0
    total_cost_with_cache = 0

    for i in range(num_requests):
        # Pick a prompt (with repetition for non-unique requests)
        if random.random() < unique_ratio:
            prompt = random.choice(prompt_pool)
        else:
            # Repeat a recently used prompt
            prompt = prompt_pool[random.randint(0, min(i, num_unique - 1))]

        model = "llama-3b"
        temperature = 0.7
        max_tokens = 200

        # Cost without cache: always pay
        total_cost_without_cache += cost_per_request

        # Try cache
        cached = cache.get(model, prompt, temperature, max_tokens)
        if cached is not None:
            # Cache hit: no inference cost
            cache.record_cost_saved(cost_per_request)
        else:
            # Cache miss: pay for inference and store result
            response = f"Simulated response to: {prompt[:50]}..."
            cache.put(model, prompt, temperature, max_tokens, response, cost_per_request)
            total_cost_with_cache += cost_per_request

    return {
        "num_requests": num_requests,
        "unique_ratio": unique_ratio,
        "cost_without_cache": total_cost_without_cache,
        "cost_with_cache": total_cost_with_cache,
        "savings": total_cost_without_cache - total_cost_with_cache,
        "savings_percent": (total_cost_without_cache - total_cost_with_cache) / total_cost_without_cache * 100,
        "cache_stats": cache.stats(),
    }


# ============================================================
# Section 6: Model Routing Cost Analysis
# ============================================================

@dataclass
class RoutingConfig:
    """Configuration for model routing cost analysis."""
    small_model_cost: float = 0.001  # Cost per request for small model
    large_model_cost: float = 0.01  # Cost per request for large model
    simple_fraction: float = 0.6  # Fraction of queries that are "simple"
    routing_accuracy: float = 0.9  # How accurately the router classifies
    routing_cost: float = 0.0001  # Cost of running the router itself


def calculate_routing_savings(config: RoutingConfig, requests_per_day: int) -> dict:
    """
    Calculate cost savings from model routing.

    Routes simple queries to a cheap model and complex queries
    to an expensive model. Accounts for routing errors.
    """
    # Without routing: all requests go to large model
    no_routing_daily = requests_per_day * config.large_model_cost

    # With routing
    simple = int(requests_per_day * config.simple_fraction)
    complex_count = requests_per_day - simple

    # Correct classifications
    correct_simple = int(simple * config.routing_accuracy)
    misclassified_simple = simple - correct_simple  # Simple sent to large

    correct_complex = int(complex_count * config.routing_accuracy)
    misclassified_complex = complex_count - correct_complex  # Complex sent to small

    # Costs with routing
    routing_overhead = requests_per_day * config.routing_cost
    small_model_cost = (correct_simple + misclassified_complex) * config.small_model_cost
    large_model_cost = (correct_complex + misclassified_simple) * config.large_model_cost
    with_routing_daily = routing_overhead + small_model_cost + large_model_cost

    # Quality impact: misclassified complex queries get worse answers
    quality_degradation = misclassified_complex / requests_per_day

    return {
        "requests_per_day": requests_per_day,
        "without_routing": {
            "daily_cost": no_routing_daily,
            "monthly_cost": no_routing_daily * 30,
        },
        "with_routing": {
            "daily_cost": with_routing_daily,
            "monthly_cost": with_routing_daily * 30,
            "routing_overhead": routing_overhead,
            "small_model_requests": correct_simple + misclassified_complex,
            "large_model_requests": correct_complex + misclassified_simple,
        },
        "savings": {
            "daily": no_routing_daily - with_routing_daily,
            "monthly": (no_routing_daily - with_routing_daily) * 30,
            "percent": (no_routing_daily - with_routing_daily) / no_routing_daily * 100
            if no_routing_daily > 0 else 0,
        },
        "quality": {
            "misrouted_complex": misclassified_complex,
            "quality_risk_percent": quality_degradation * 100,
        },
    }


# ============================================================
# Section 7: Quantization Cost Impact
# ============================================================

def calculate_quantization_impact(model_name: str) -> dict:
    """
    Calculate the cost impact of different quantization levels.

    Shows how quantization reduces memory requirements and
    potentially allows using a cheaper GPU.
    """
    if model_name not in MODEL_MEMORY:
        return {"error": f"Model {model_name} not found"}

    model = MODEL_MEMORY[model_name]

    # Find cheapest GPU that fits each precision
    precisions = {
        "FP16": model["fp16_gb"],
        "INT8": model["int8_gb"],
        "INT4": model["int4_gb"],
    }

    results = {}
    for precision, memory_gb in precisions.items():
        # Add overhead for KV cache and activations (~20%)
        total_memory = memory_gb * 1.2

        # Find cheapest GPU
        best_gpu = None
        best_cost = float("inf")
        num_gpus = 1

        for gpu_name, gpu_info in GPU_PRICING.items():
            gpus_needed = math.ceil(total_memory / gpu_info["memory_gb"])
            total_cost = gpu_info["hourly"] * gpus_needed
            if total_cost < best_cost:
                best_cost = total_cost
                best_gpu = gpu_name
                num_gpus = gpus_needed

        results[precision] = {
            "model_memory_gb": memory_gb,
            "total_memory_gb": total_memory,
            "best_gpu": best_gpu,
            "num_gpus": num_gpus,
            "hourly_cost": best_cost,
            "monthly_cost": best_cost * 24 * 30,
        }

    # Calculate savings relative to FP16
    fp16_monthly = results["FP16"]["monthly_cost"]
    for precision in results:
        savings = fp16_monthly - results[precision]["monthly_cost"]
        results[precision]["savings_vs_fp16"] = savings
        results[precision]["savings_percent"] = (
            savings / fp16_monthly * 100 if fp16_monthly > 0 else 0
        )

    return {"model": model_name, "params_b": model["params_b"], "precisions": results}


# ============================================================
# Section 8: Comprehensive Report
# ============================================================

def generate_optimization_report(
    requests_per_day: int = 5000,
    avg_prompt_tokens: int = 200,
    avg_completion_tokens: int = 150,
    model_name: str = "Llama 3.1 8B",
):
    """Generate a comprehensive cost optimization report."""

    print("=" * 60)
    print("  COST OPTIMIZATION REPORT")
    print("=" * 60)
    print()
    print(f"  Workload: {requests_per_day:,} requests/day")
    print(f"  Avg prompt: {avg_prompt_tokens} tokens")
    print(f"  Avg completion: {avg_completion_tokens} tokens")
    print(f"  Model: {model_name}")
    print()

    # --- Section A: Self-Hosting vs API ---
    print("  " + "-" * 56)
    print("  A. Self-Hosting vs API Cost Comparison")
    print("  " + "-" * 56)
    print()

    # Self-hosting options
    hosting_configs = [
        SelfHostingConfig(gpu_type="L40S (48GB)", num_gpus=1, use_spot=False),
        SelfHostingConfig(gpu_type="L40S (48GB)", num_gpus=1, use_spot=True),
        SelfHostingConfig(gpu_type="A100 80GB", num_gpus=1, use_spot=False),
        SelfHostingConfig(gpu_type="T4 (16GB)", num_gpus=1, use_spot=True),
    ]

    print(f"  {'Configuration':<35} {'Monthly Cost':>12}")
    print(f"  {'=' * 35} {'=' * 12}")

    for config in hosting_configs:
        cost = calculate_self_hosting_cost(config)
        label = f"{config.gpu_type} ({'spot' if config.use_spot else 'on-demand'})"
        print(f"  {label:<35} ${cost['total_monthly']:>10,.0f}")

    print()

    # API options
    api_configs = [
        APIUsageConfig(provider=p, requests_per_day=requests_per_day,
                       avg_prompt_tokens=avg_prompt_tokens,
                       avg_completion_tokens=avg_completion_tokens)
        for p in ["GPT-4o", "GPT-4o-mini", "Claude 3.5 Sonnet", "Claude 3.5 Haiku",
                   "Gemini 1.5 Pro", "Gemini 1.5 Flash"]
    ]

    print(f"  {'API Provider':<35} {'Monthly Cost':>12}")
    print(f"  {'=' * 35} {'=' * 12}")

    for config in api_configs:
        cost = calculate_api_cost(config)
        print(f"  {config.provider:<35} ${cost['monthly_cost']:>10,.2f}")

    print()

    # --- Section B: Break-Even Analysis ---
    print("  " + "-" * 56)
    print("  B. Break-Even Analysis")
    print("  " + "-" * 56)
    print()

    hosting = SelfHostingConfig(gpu_type="L40S (48GB)", num_gpus=1)
    api_base = APIUsageConfig(
        provider="GPT-4o-mini",
        avg_prompt_tokens=avg_prompt_tokens,
        avg_completion_tokens=avg_completion_tokens,
    )
    breakeven = find_breakeven(hosting, api_base)
    print(f"  Self-hosting (L40S) vs GPT-4o-mini:")
    print(f"    Break-even: {breakeven['breakeven_requests_per_day']:,} requests/day")
    print(f"    Self-hosting monthly: ${breakeven['self_hosting_monthly']:,.0f}")
    print(f"    API at break-even: ${breakeven['api_monthly_at_breakeven']:,.0f}")
    print(f"    {breakeven['recommendation']}")
    print()

    # More break-even comparisons
    for api_provider in ["GPT-4o", "Claude 3.5 Haiku", "Gemini 1.5 Flash"]:
        api_base.provider = api_provider
        be = find_breakeven(hosting, api_base)
        print(f"  vs {api_provider}: break-even at {be['breakeven_requests_per_day']:,} req/day")

    print()

    # --- Section C: Caching Impact ---
    print("  " + "-" * 56)
    print("  C. Response Caching Analysis")
    print("  " + "-" * 56)
    print()

    scenarios = [
        ("Customer support (high repetition)", 0.4),
        ("Code completion (moderate)", 0.7),
        ("Creative writing (low repetition)", 0.9),
        ("Search/RAG (moderate)", 0.6),
    ]

    for name, unique_ratio in scenarios:
        cache = ResponseCache(max_size=500, ttl_seconds=3600)
        result = simulate_cache_workload(
            cache, num_requests=requests_per_day,
            unique_ratio=unique_ratio, cost_per_request=0.005,
        )
        print(f"  {name}:")
        stats = result["cache_stats"]
        print(f"    Hit rate:    {stats['hit_rate']:.1%}")
        print(f"    Savings:     {result['savings_percent']:.1f}%")
        print(f"    Monthly:     ${result['savings'] * 30:,.2f} saved")
        print()

    # --- Section D: Model Routing ---
    print("  " + "-" * 56)
    print("  D. Model Routing Cost Analysis")
    print("  " + "-" * 56)
    print()

    routing_scenarios = [
        ("Conservative (40% simple)", RoutingConfig(simple_fraction=0.4, routing_accuracy=0.95)),
        ("Moderate (60% simple)", RoutingConfig(simple_fraction=0.6, routing_accuracy=0.90)),
        ("Aggressive (80% simple)", RoutingConfig(simple_fraction=0.8, routing_accuracy=0.85)),
    ]

    for name, config in routing_scenarios:
        result = calculate_routing_savings(config, requests_per_day)
        print(f"  {name}:")
        print(f"    Without routing:  ${result['without_routing']['monthly_cost']:,.2f}/month")
        print(f"    With routing:     ${result['with_routing']['monthly_cost']:,.2f}/month")
        print(f"    Savings:          {result['savings']['percent']:.1f}% (${result['savings']['monthly']:,.2f}/month)")
        print(f"    Quality risk:     {result['quality']['quality_risk_percent']:.1f}% of requests")
        print()

    # --- Section E: Quantization Impact ---
    print("  " + "-" * 56)
    print("  E. Quantization Cost Impact")
    print("  " + "-" * 56)
    print()

    for model in ["Llama 3.1 8B", "Llama 3.1 70B", "Mixtral 8x7B"]:
        impact = calculate_quantization_impact(model)
        if "error" in impact:
            continue
        print(f"  {model} ({impact['params_b']}B params):")
        for precision, data in impact["precisions"].items():
            savings_label = "baseline" if data["savings_percent"] == 0 else f"{data['savings_percent']:.0f}% savings"
            print(f"    {precision}: {data['model_memory_gb']:.1f} GB -> "
                  f"{data['best_gpu']} x{data['num_gpus']} "
                  f"(${data['monthly_cost']:,.0f}/month, {savings_label})")
        print()

    # --- Section F: Combined Optimization ---
    print("  " + "-" * 56)
    print("  F. Combined Optimization Impact")
    print("  " + "-" * 56)
    print()

    # Start with baseline: all requests to large model API
    baseline_api = calculate_api_cost(APIUsageConfig(
        provider="GPT-4o",
        requests_per_day=requests_per_day,
        avg_prompt_tokens=avg_prompt_tokens,
        avg_completion_tokens=avg_completion_tokens,
    ))
    baseline = baseline_api["monthly_cost"]
    print(f"  Baseline (all to GPT-4o):       ${baseline:>10,.2f}/month")

    # Optimization 1: Switch to cheaper API
    opt1 = calculate_api_cost(APIUsageConfig(
        provider="GPT-4o-mini",
        requests_per_day=requests_per_day,
        avg_prompt_tokens=avg_prompt_tokens,
        avg_completion_tokens=avg_completion_tokens,
    ))
    after_opt1 = opt1["monthly_cost"]
    print(f"  + Switch to GPT-4o-mini:        ${after_opt1:>10,.2f}/month "
          f"({(1 - after_opt1/baseline)*100:.0f}% saved)")

    # Optimization 2: Add caching (20% hit rate)
    after_opt2 = after_opt1 * 0.80
    print(f"  + Response caching (20% hits):   ${after_opt2:>10,.2f}/month "
          f"({(1 - after_opt2/baseline)*100:.0f}% saved)")

    # Optimization 3: Model routing (60% to small model)
    # 60% of remaining requests go to mini, 40% stay
    small_cost_per_req = opt1["cost_per_request"] * 0.1  # 10x cheaper
    large_cost_per_req = opt1["cost_per_request"]
    routed_daily = (
        requests_per_day * 0.80 * 0.60 * small_cost_per_req +  # After cache, simple
        requests_per_day * 0.80 * 0.40 * large_cost_per_req  # After cache, complex
    )
    after_opt3 = routed_daily * 30
    print(f"  + Model routing (60% simple):    ${after_opt3:>10,.2f}/month "
          f"({(1 - after_opt3/baseline)*100:.0f}% saved)")

    # Optimization 4: Prompt optimization (30% shorter prompts)
    after_opt4 = after_opt3 * 0.85  # Shorter prompts reduce both input and output
    print(f"  + Prompt optimization (-30%):    ${after_opt4:>10,.2f}/month "
          f"({(1 - after_opt4/baseline)*100:.0f}% saved)")

    print()
    print(f"  Total savings: ${baseline - after_opt4:,.2f}/month ({(1 - after_opt4/baseline)*100:.0f}%)")

    # --- Recommendations ---
    print()
    print("  " + "-" * 56)
    print("  G. Recommendations")
    print("  " + "-" * 56)
    print()
    print("  Priority order (effort vs impact):")
    print()
    print("  1. RESPONSE CACHING (low effort, high impact)")
    print("     Add Redis cache with LRU eviction.")
    print("     Expected savings: 15-30% depending on workload.")
    print("     Implementation: 1-2 days.")
    print()
    print("  2. PROMPT OPTIMIZATION (low effort, medium impact)")
    print("     Shorten system prompts, remove redundant instructions.")
    print("     Expected savings: 10-20% on token costs.")
    print("     Implementation: 1 day.")
    print()
    print("  3. MODEL ROUTING (medium effort, high impact)")
    print("     Route simple queries to a cheaper model.")
    print("     Expected savings: 30-50%.")
    print("     Implementation: 3-5 days (includes threshold tuning).")
    print()
    print("  4. QUANTIZATION (medium effort, high impact for self-hosting)")
    print("     Use INT4/INT8 models to reduce GPU requirements.")
    print("     Expected savings: 50-75% on GPU costs.")
    print("     Implementation: 1-2 days (mostly testing quality).")
    print()
    print("  5. SELF-HOSTING (high effort, high impact at scale)")
    print("     Migrate to self-hosted when volume justifies it.")
    print("     Expected savings: variable (see break-even analysis).")
    print("     Implementation: 1-2 weeks.")

    return baseline, after_opt4


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print()
    baseline, optimized = generate_optimization_report(
        requests_per_day=5000,
        avg_prompt_tokens=200,
        avg_completion_tokens=150,
        model_name="Llama 3.1 8B",
    )

    print()
    print("=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(f"""
  Cost optimization is a toolkit, not a single technique:

  1. CACHING: Eliminate redundant computation (15-30% savings)
  2. ROUTING: Match model to query complexity (30-50% savings)
  3. QUANTIZATION: Reduce GPU memory needs (50-75% savings)
  4. PROMPT ENGINEERING: Shorter prompts = fewer tokens (10-20%)
  5. INFRASTRUCTURE: Spot instances, autoscaling, right-sizing

  Combined, these optimizations can reduce costs by 80-90%.

  The key insight: measure first, optimize second.
  Profile your actual workload to find where the money goes.

  Baseline: ${baseline:,.2f}/month -> Optimized: ${optimized:,.2f}/month
  = {(1 - optimized/baseline)*100:.0f}% total reduction
    """)
