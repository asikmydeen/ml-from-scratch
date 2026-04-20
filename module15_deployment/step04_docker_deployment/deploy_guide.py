"""
Docker Deployment Guide for ML Models
=========================================

This script demonstrates:
1. Generating a production-ready Dockerfile with explanations
2. Generating a docker-compose.yml for a full ML stack
3. Generating supporting configs (nginx.conf, prometheus.yml, .dockerignore)
4. Docker build/run commands with GPU support
5. Image size optimization techniques
6. Model weight management strategies

This is an educational script that generates deployment files
and explains each line. It does NOT require Docker to be installed.
"""

import json
import os
import textwrap

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================
# Section 1: Generate requirements.txt
# ============================================================

def generate_requirements():
    """Generate a minimal requirements.txt for an ML API server."""
    requirements = """\
# ML API Server Dependencies
# Pin exact versions for reproducibility

# Web framework
fastapi==0.109.0
uvicorn[standard]==0.27.0
pydantic==2.5.3

# ML framework
torch==2.5.0
transformers==4.57.0

# Utilities
requests==2.31.0
"""
    path = os.path.join(SCRIPT_DIR, "requirements.txt")
    with open(path, "w") as f:
        f.write(requirements)
    print(f"  Generated: {path}")
    return requirements


# ============================================================
# Section 2: Generate .dockerignore
# ============================================================

def generate_dockerignore():
    """
    Generate a .dockerignore file.

    .dockerignore works like .gitignore — it tells Docker which files
    to exclude from the build context. This is critical for ML projects
    because model weights and datasets can be gigabytes.
    """
    dockerignore = """\
# Version control
.git
.gitignore

# Python artifacts
__pycache__
*.pyc
*.pyo
*.egg-info
dist/
build/
*.egg

# Virtual environments
venv/
.venv/
env/

# IDE files
.vscode/
.idea/
*.swp
*.swo

# ML artifacts (large files!)
*.pt
*.pth
*.bin
*.onnx
*.safetensors
*.gguf
model_weights/
checkpoints/

# Data files
data/
datasets/
*.csv
*.parquet
*.jsonl

# Documentation (not needed in image)
*.md
docs/
notebooks/
*.ipynb

# Docker files (avoid recursive context)
Dockerfile
docker-compose*.yml
docker_compose*.yml
.dockerignore

# OS files
.DS_Store
Thumbs.db

# Secrets (never include these!)
.env
.env.*
secrets/
credentials*
*.key
*.pem
"""
    path = os.path.join(SCRIPT_DIR, ".dockerignore")
    with open(path, "w") as f:
        f.write(dockerignore)
    print(f"  Generated: {path}")
    return dockerignore


# ============================================================
# Section 3: Generate Nginx Configuration
# ============================================================

def generate_nginx_conf():
    """
    Generate an Nginx reverse proxy configuration.

    Nginx sits in front of the ML API to provide:
      - Request rate limiting (prevent abuse)
      - Request buffering (handle slow clients)
      - Load balancing (multiple API replicas)
      - SSL/TLS termination (HTTPS)
      - Connection management (keepalive, timeouts)
    """
    nginx_conf = """\
# =============================================================
# Nginx Reverse Proxy for ML API
# =============================================================

# Rate limiting zone: 10 requests per second per IP
# This prevents a single client from overwhelming the GPU
limit_req_zone $binary_remote_addr zone=ml_api:10m rate=10r/s;

# Upstream: the ML API server(s)
# Add more server lines for load balancing across replicas
upstream ml_backend {
    server ml-api:8000;
    # server ml-api-2:8000;  # Add more replicas here
    # server ml-api-3:8000;
    keepalive 32;  # Connection pooling to backend
}

server {
    listen 80;
    server_name _;

    # Logging
    access_log /var/log/nginx/ml_access.log;
    error_log /var/log/nginx/ml_error.log;

    # Request size limit (prevent huge prompts)
    client_max_body_size 10m;

    # Timeouts for ML inference (can be slow)
    proxy_connect_timeout 10s;
    proxy_read_timeout 300s;    # 5 min for long generations
    proxy_send_timeout 60s;

    # Health check endpoint (no rate limiting)
    location /health {
        proxy_pass http://ml_backend/health;
        proxy_set_header Host $host;
    }

    # API endpoints (with rate limiting)
    location /v1/ {
        limit_req zone=ml_api burst=20 nodelay;
        limit_req_status 429;

        proxy_pass http://ml_backend/v1/;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # SSE streaming support
        proxy_buffering off;
        proxy_cache off;
        proxy_set_header Connection '';
        proxy_http_version 1.1;
        chunked_transfer_encoding off;
    }

    # Generate endpoint (with rate limiting)
    location /generate {
        limit_req zone=ml_api burst=20 nodelay;
        limit_req_status 429;

        proxy_pass http://ml_backend/generate;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;

        # SSE streaming support
        proxy_buffering off;
        proxy_cache off;
        proxy_set_header Connection '';
        proxy_http_version 1.1;
    }

    # Swagger docs (no rate limiting)
    location /docs {
        proxy_pass http://ml_backend/docs;
        proxy_set_header Host $host;
    }

    location /openapi.json {
        proxy_pass http://ml_backend/openapi.json;
        proxy_set_header Host $host;
    }

    # Custom 429 error response (OpenAI-compatible format)
    error_page 429 = @rate_limited;
    location @rate_limited {
        default_type application/json;
        return 429 '{"error": {"message": "Rate limit exceeded. Please retry after a moment.", "type": "rate_limit_error", "code": "rate_limit_exceeded"}}';
    }
}
"""
    path = os.path.join(SCRIPT_DIR, "nginx.conf")
    with open(path, "w") as f:
        f.write(nginx_conf)
    print(f"  Generated: {path}")
    return nginx_conf


# ============================================================
# Section 4: Generate Prometheus Configuration
# ============================================================

def generate_prometheus_conf():
    """
    Generate a Prometheus scrape configuration.

    Prometheus pulls metrics from the /metrics endpoint of the ML API
    at regular intervals. These metrics include:
      - Request latency histograms
      - Token throughput counters
      - Error rate counters
      - GPU utilization gauges
    """
    prom_conf = """\
# =============================================================
# Prometheus Configuration for ML Monitoring
# =============================================================

global:
  scrape_interval: 15s          # How often to collect metrics
  evaluation_interval: 15s      # How often to evaluate rules
  scrape_timeout: 10s           # Timeout for each scrape

scrape_configs:
  # ML API server metrics
  - job_name: 'ml-api'
    metrics_path: '/metrics'
    static_configs:
      - targets: ['ml-api:8000']
        labels:
          service: 'ml-api'
          environment: 'production'

  # Nginx metrics (requires nginx-prometheus-exporter)
  # - job_name: 'nginx'
  #   static_configs:
  #     - targets: ['nginx-exporter:9113']

  # Redis metrics (requires redis-exporter)
  # - job_name: 'redis'
  #   static_configs:
  #     - targets: ['redis-exporter:9121']

  # Node metrics (host system: CPU, memory, disk)
  # - job_name: 'node'
  #   static_configs:
  #     - targets: ['node-exporter:9100']
"""
    path = os.path.join(SCRIPT_DIR, "prometheus.yml")
    with open(path, "w") as f:
        f.write(prom_conf)
    print(f"  Generated: {path}")
    return prom_conf


# ============================================================
# Section 5: Docker Commands Reference
# ============================================================

def print_docker_commands():
    """Print a comprehensive reference of Docker commands for ML."""

    print("""
  ====================================================
  DOCKER COMMANDS FOR ML DEPLOYMENT
  ====================================================

  --- Building ---

  # Basic build
  docker build -t ml-api .

  # Build with build arguments (e.g., model name)
  docker build --build-arg MODEL_NAME=gpt2 -t ml-api .

  # Build with no cache (fresh install)
  docker build --no-cache -t ml-api .

  # Build for a specific platform
  docker build --platform linux/amd64 -t ml-api .

  # Multi-platform build (for ARM + x86)
  docker buildx build --platform linux/amd64,linux/arm64 -t ml-api .

  --- Running ---

  # CPU inference
  docker run -p 8000:8000 ml-api

  # GPU inference (requires nvidia-container-toolkit)
  docker run --gpus all -p 8000:8000 ml-api

  # Specific GPU
  docker run --gpus '"device=0"' -p 8000:8000 ml-api

  # With environment variables
  docker run -e MODEL_NAME=gpt2 -e LOG_LEVEL=debug -p 8000:8000 ml-api

  # With volume mount (model weights on host)
  docker run -v /path/to/models:/home/appuser/.cache/huggingface \\
    -p 8000:8000 ml-api

  # Detached mode (background)
  docker run -d --name ml-server -p 8000:8000 ml-api

  # With memory limit (prevent OOM killing other processes)
  docker run --memory=8g --memory-swap=8g -p 8000:8000 ml-api

  # With shared memory (needed for PyTorch DataLoader)
  docker run --shm-size=2g -p 8000:8000 ml-api

  --- Docker Compose ---

  # Start all services
  docker compose up

  # Start in background
  docker compose up -d

  # Rebuild and start
  docker compose up --build

  # Stop all services
  docker compose down

  # View logs
  docker compose logs ml-api
  docker compose logs -f ml-api    # Follow (live)

  # Scale the API to 3 replicas
  docker compose up --scale ml-api=3

  # Check service health
  docker compose ps

  --- Image Management ---

  # List images
  docker images | grep ml-api

  # Check image size
  docker images ml-api --format "{{.Size}}"

  # Inspect image layers (find what's large)
  docker history ml-api

  # Tag for registry
  docker tag ml-api:latest myregistry.com/ml-api:v1.0

  # Push to registry
  docker push myregistry.com/ml-api:v1.0

  # Remove unused images (free disk space)
  docker image prune -f

  --- Debugging ---

  # Shell into running container
  docker exec -it ml-server bash

  # Check GPU inside container
  docker exec -it ml-server nvidia-smi

  # Check Python environment
  docker exec -it ml-server python -c "import torch; print(torch.cuda.is_available())"

  # View container resource usage
  docker stats ml-server

  # Check health status
  docker inspect --format='{{.State.Health.Status}}' ml-server
    """)


# ============================================================
# Section 6: Image Size Analysis
# ============================================================

def print_size_optimization():
    """Print guide for optimizing Docker image sizes for ML."""

    print("""
  ====================================================
  IMAGE SIZE OPTIMIZATION
  ====================================================

  Typical ML image sizes:
    Base python:3.12-slim         ~150 MB
    + pip install torch           ~2.5 GB  (CPU) / ~4 GB (CUDA)
    + pip install transformers    ~500 MB
    + model weights (GPT-2)       ~500 MB
    + model weights (Llama-7B)    ~14 GB
    = Total                       ~3.5 GB (CPU) to ~19 GB (large model)

  --- Optimization Techniques ---

  1. USE SLIM BASE IMAGES
     Bad:  FROM python:3.12          (~1 GB)
     Good: FROM python:3.12-slim     (~150 MB)
     Save: ~850 MB

  2. MULTI-STAGE BUILDS
     Install build tools in builder stage, copy only runtime to final.
     Removes compilers, headers, pip cache.
     Save: ~500 MB - 1 GB

  3. NO CACHE FLAGS
     pip install --no-cache-dir -r requirements.txt
     Removes pip's download cache from the layer.
     Save: ~200-500 MB

  4. INSTALL CPU-ONLY TORCH (if no GPU needed)
     pip install torch --index-url https://download.pytorch.org/whl/cpu
     The CPU version of PyTorch is ~800 MB smaller.
     Save: ~800 MB

  5. DON'T BAKE IN MODEL WEIGHTS
     Mount weights as a volume instead of COPYing them.
     Save: model-dependent (500 MB to 14+ GB)

  6. USE .dockerignore
     Exclude .git, data/, checkpoints/, notebooks/
     Save: variable (can be GBs)

  7. COMBINE RUN COMMANDS
     Bad:  RUN apt-get update
           RUN apt-get install -y curl
           RUN rm -rf /var/lib/apt/lists/*
     Good: RUN apt-get update && \\
               apt-get install -y --no-install-recommends curl && \\
               rm -rf /var/lib/apt/lists/*
     Save: reduces layer count, smaller image

  8. REMOVE UNNECESSARY PACKAGES
     pip install --no-deps package  # Skip transitive deps
     Only install what you actually use.

  --- Size Comparison Table ---

  Configuration                            | Approx Size
  -----------------------------------------|------------
  python:3.12-slim + torch (CPU)           | ~2.7 GB
  python:3.12-slim + torch (CUDA)          | ~4.5 GB
  python:3.12-slim + torch + transformers  | ~5.0 GB
  pytorch/pytorch:2.1.0 (official)         | ~5.5 GB
  nvcr.io/nvidia/pytorch:24.01-py3 (NGC)  | ~8.0 GB
  + GPT-2 weights baked in                 | +500 MB
  + Llama-7B weights baked in              | +14 GB
    """)


# ============================================================
# Section 7: Deployment Checklist
# ============================================================

def print_deployment_checklist():
    """Print a production deployment checklist."""

    print("""
  ====================================================
  PRODUCTION DEPLOYMENT CHECKLIST
  ====================================================

  Pre-Deployment:
    [ ] Dockerfile uses multi-stage build
    [ ] .dockerignore excludes large files (.git, data, weights)
    [ ] All package versions pinned in requirements.txt
    [ ] Non-root user in Dockerfile
    [ ] HEALTHCHECK defined in Dockerfile
    [ ] PYTHONUNBUFFERED=1 set (for real-time logs)
    [ ] No secrets in image (use env vars or secrets manager)

  GPU:
    [ ] nvidia-container-toolkit installed on host
    [ ] nvidia-smi works inside container
    [ ] CUDA version in image matches host driver compatibility
    [ ] --shm-size set if using DataLoader with num_workers > 0

  Networking:
    [ ] Only necessary ports exposed
    [ ] Reverse proxy (Nginx) in front of API
    [ ] Rate limiting configured
    [ ] SSL/TLS for external traffic
    [ ] CORS configured if serving web clients

  Monitoring:
    [ ] Health check endpoint responds correctly
    [ ] Metrics endpoint exposed for Prometheus
    [ ] Log aggregation configured
    [ ] Alerting rules for: high latency, errors, GPU OOM

  Performance:
    [ ] Model weights mounted as volume (not baked in)
    [ ] Response caching (Redis) for repeated queries
    [ ] Connection pooling to backend
    [ ] Appropriate timeout values

  Security:
    [ ] Non-root user
    [ ] No unnecessary packages installed
    [ ] No secrets in image layers
    [ ] Image scanned for vulnerabilities
    [ ] Read-only filesystem where possible

  Operations:
    [ ] docker compose for the full stack
    [ ] Restart policy set (unless-stopped or always)
    [ ] Resource limits set (--memory, --cpus)
    [ ] Backup strategy for any persistent data
    [ ] Rollback plan (keep previous image version)
    """)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  DOCKER DEPLOYMENT GUIDE FOR ML MODELS")
    print("=" * 60)
    print()

    # Step 1: Generate supporting files
    print("  " + "-" * 56)
    print("  Step 1: Generating Deployment Files")
    print("  " + "-" * 56)
    print()

    generate_requirements()
    generate_dockerignore()
    generate_nginx_conf()
    generate_prometheus_conf()
    print()

    # Step 2: Explain the Dockerfile
    print("  " + "-" * 56)
    print("  Step 2: Dockerfile Walkthrough")
    print("  " + "-" * 56)
    print()

    dockerfile_path = os.path.join(SCRIPT_DIR, "Dockerfile")
    if os.path.exists(dockerfile_path):
        with open(dockerfile_path) as f:
            content = f.read()
        # Count stages
        stages = content.count("FROM ")
        print(f"  Dockerfile: {len(content.split(chr(10)))} lines, {stages} stages")
        print()
        print("  Stage 1 (dependencies): Installs Python packages")
        print("    - Cached until requirements.txt changes")
        print("    - Uses --no-cache-dir to keep layer small")
        print("    - Virtual environment for clean isolation")
        print()
        print("  Stage 2 (runtime): Copies application code")
        print("    - Starts from clean python:3.12-slim (no build tools)")
        print("    - Copies only the venv from Stage 1")
        print("    - Non-root user for security")
        print("    - HEALTHCHECK for orchestration")
        print()
        print("  Key insight: Code changes only rebuild Stage 2 (seconds).")
        print("  Dependency changes rebuild Stage 1 (minutes, but rare).")
    else:
        print("  Dockerfile not found. Create it first.")

    print()

    # Step 3: Explain docker-compose
    print("  " + "-" * 56)
    print("  Step 3: Docker Compose Stack")
    print("  " + "-" * 56)
    print()
    print("  Services:")
    print("    ml-api      -> FastAPI model server (port 8000)")
    print("    nginx        -> Reverse proxy (port 80)")
    print("    redis        -> Response cache (port 6379)")
    print("    prometheus   -> Metrics (port 9090)")
    print()
    print("  Request flow:")
    print("    Client -> Nginx:80 -> ML-API:8000 -> GPU -> Response")
    print("                    \\-> Redis (cache hit? return cached)")
    print()
    print("  Volumes:")
    print("    model-cache     -> HuggingFace model weights")
    print("    redis-data      -> Cached responses")
    print("    prometheus-data -> Metrics history (7 days)")
    print()

    # Step 4: Docker commands
    print("  " + "-" * 56)
    print("  Step 4: Docker Commands Reference")
    print("  " + "-" * 56)
    print_docker_commands()

    # Step 5: Size optimization
    print("  " + "-" * 56)
    print("  Step 5: Image Size Optimization")
    print("  " + "-" * 56)
    print_size_optimization()

    # Step 6: Deployment checklist
    print("  " + "-" * 56)
    print("  Step 6: Production Deployment Checklist")
    print("  " + "-" * 56)
    print_deployment_checklist()

    # Summary
    print("=" * 60)
    print("  FILES GENERATED")
    print("=" * 60)
    print()
    generated = [
        "requirements.txt     - Python dependencies (pinned versions)",
        ".dockerignore        - Exclude large files from build context",
        "nginx.conf           - Reverse proxy with rate limiting",
        "prometheus.yml       - Metrics scrape configuration",
    ]
    existing = [
        "Dockerfile           - Multi-stage build for ML API",
        "docker_compose.yml   - Full stack (API + Nginx + Redis + Prometheus)",
    ]
    print("  Generated by this script:")
    for f in generated:
        print(f"    {f}")
    print()
    print("  Pre-existing (see NOTEBOOK.md for walkthrough):")
    for f in existing:
        print(f"    {f}")
    print()
    print("  To build and run:")
    print("    docker build -t ml-api .")
    print("    docker run -p 8000:8000 ml-api          # CPU")
    print("    docker run --gpus all -p 8000:8000 ml-api  # GPU")
    print("    docker compose up                        # Full stack")
    print()
