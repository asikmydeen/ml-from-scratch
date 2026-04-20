# Step 04: Docker Deployment — Containerizing ML Models

## Prerequisites
- Basic Docker knowledge (images, containers, volumes)
- Understanding of model serving (Steps 01-03)
- Familiarity with Linux command line
- Basic understanding of networking (ports, HTTP)

## The Big Idea

Docker solves the "works on my machine" problem that plagues ML deployment. A trained model depends on specific versions of Python, PyTorch, CUDA, transformers, and dozens of other libraries. Without containers, deploying means recreating this exact environment on every target machine — a fragile, error-prone process. Docker packages your model, code, and all dependencies into a single image that runs identically anywhere.

For ML specifically, Docker brings unique challenges. Model weights can be gigabytes in size, GPU access requires special runtime configuration (nvidia-container-toolkit), and build times can be enormous if you reinstall PyTorch on every code change. The solution is multi-stage builds that separate the dependency installation (slow, cached) from the code copying (fast, changes often). This means rebuilding after a code change takes seconds, not minutes.

The production ML Docker stack typically involves three components: (1) the ML API server (your model behind FastAPI), (2) a reverse proxy like Nginx for SSL termination, load balancing, and request buffering, and (3) supporting services like Redis for response caching or Prometheus for metrics collection. Docker Compose orchestrates all of these as a single unit, letting you bring up the entire stack with one command.

GPU access in Docker requires the NVIDIA Container Toolkit (formerly nvidia-docker). Once installed, you pass `--gpus all` to `docker run` or add a `deploy.resources.reservations` section to your compose file. Inside the container, CUDA and GPUs are accessible as if running on bare metal. The base images from NVIDIA (like `nvidia/cuda:12.1.0-runtime-ubuntu22.04`) include the CUDA runtime, and PyTorch images from NVIDIA NGC or the official PyTorch Docker images include everything pre-configured.

Understanding Docker for ML is essential because virtually every production deployment uses containers — whether on Kubernetes, ECS, Cloud Run, or a simple VM with Docker installed.

## Key Concepts

### 1. Multi-Stage Builds

```dockerfile
# Stage 1: Install dependencies (cached unless requirements change)
FROM python:3.12-slim AS builder
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Stage 2: Copy code (rebuilt on every change, but fast)
FROM builder AS runtime
COPY . /app
WORKDIR /app
CMD ["python", "server.py", "--serve"]
```

Why multi-stage matters:
- Docker caches layers. If requirements.txt hasn't changed, pip install is skipped.
- Code changes only rebuild the COPY + CMD layers (seconds).
- Without multi-stage: every code change reinstalls all packages (minutes).

### 2. GPU-Enabled Docker

```
# Required on host:
#   1. NVIDIA drivers (nvidia-smi should work)
#   2. NVIDIA Container Toolkit
#      apt-get install nvidia-container-toolkit
#      systemctl restart docker

# Run with GPU access:
docker run --gpus all my-ml-image

# Specific GPUs:
docker run --gpus '"device=0,1"' my-ml-image

# In docker-compose:
services:
  ml-api:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

### 3. Base Images for ML

```
Image                                    | Size   | Includes
-----------------------------------------|--------|------------------
python:3.12-slim                         | 150MB  | Python only
nvidia/cuda:12.1.0-runtime-ubuntu22.04   | 1.5GB  | CUDA runtime
nvidia/cuda:12.1.0-devel-ubuntu22.04     | 3.5GB  | CUDA + compiler
pytorch/pytorch:2.1.0-cuda12.1-cudnn8    | 5.5GB  | PyTorch + CUDA
nvcr.io/nvidia/pytorch:24.01-py3         | 8GB    | NGC PyTorch (optimized)

Rule of thumb:
  - CPU inference: python:3.12-slim
  - GPU inference: pytorch/pytorch (official)
  - GPU training: nvcr.io/nvidia/pytorch (NGC, most optimized)
  - Smallest possible: python:3.12-slim + pip install torch
```

### 4. Docker Compose for ML Stacks

```yaml
services:
  ml-api:         # Your model server
    build: .
    ports: ["8000:8000"]
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

  nginx:          # Reverse proxy (SSL, load balancing)
    image: nginx:alpine
    ports: ["80:80", "443:443"]
    depends_on: [ml-api]

  redis:          # Response caching
    image: redis:alpine
    ports: ["6379:6379"]

  prometheus:     # Metrics collection
    image: prom/prometheus
    ports: ["9090:9090"]
```

### 5. Dockerfile Best Practices for ML

```
DO:
  - Use multi-stage builds
  - Pin exact package versions
  - Use .dockerignore to exclude model weights, data, .git
  - Download model weights at build time OR mount as volume
  - Set PYTHONUNBUFFERED=1 for real-time logs
  - Use non-root user for security
  - Health check in Dockerfile

DON'T:
  - Copy model weights into the image (makes it 10GB+)
  - Install dev dependencies in production image
  - Use latest tags (non-reproducible)
  - Run as root
  - Forget .dockerignore (accidentally COPY .git, data/, etc.)
```

### 6. Model Weight Strategies

```
Strategy 1: Download at build time
  RUN python -c "from transformers import AutoModel; AutoModel.from_pretrained('gpt2')"
  Pros: Self-contained image, works offline
  Cons: Large image, slow build, hard to update model

Strategy 2: Download at startup
  CMD python download_model.py && python server.py
  Pros: Smaller image, easy to change model
  Cons: Slow cold start, needs internet

Strategy 3: Mount as volume
  docker run -v /models:/app/models my-image
  Pros: Smallest image, shared across containers
  Cons: Requires host setup, not self-contained

Strategy 4: Use model registry (recommended for production)
  Download from S3/GCS/HuggingFace Hub at startup
  Cache on persistent volume
  Pros: Versioned, shared, cached
  Cons: More infrastructure
```

### 7. Health Checks and Readiness

```dockerfile
# In Dockerfile
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# In docker-compose
services:
  ml-api:
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 60s  # Wait for model to load
```

## Code Walkthrough

**Files:**
- `deploy_guide.py` — Generates production-ready Dockerfile and docker-compose.yml with detailed comments explaining each line, builds a complete ML deployment stack, and demonstrates Docker commands for building, running, and managing containerized ML services.
- `Dockerfile` — Multi-stage Dockerfile for containerizing an ML API server with proper caching, non-root user, health checks, and GPU support.
- `docker_compose.yml` — Docker Compose configuration for a complete ML stack: API server, Nginx reverse proxy, Redis cache, and monitoring.

## How to Run

```bash
cd /home/ammydeen/learning/ml-from-scratch/module15_deployment/step04_docker_deployment/

# Run the deployment guide (generates files + explains everything)
python deploy_guide.py

# To actually build and run (requires Docker):
# docker build -t ml-api .
# docker run -p 8000:8000 ml-api
# docker compose up
```

Expected runtime: Script runs in seconds (generates files and prints guide). Docker build takes 5-15 minutes on first run.

## Exercises

1. **Build and Test**: Build the Dockerfile and run the container. Verify the health check endpoint works. Measure cold start time (from container start to model ready).

2. **Size Optimization**: Compare image sizes between python:3.12-slim base and pytorch/pytorch base. Use `docker history` to see which layers are largest. Try to get the image under 3GB.

3. **Volume Mounting**: Modify the setup to download model weights to a host directory and mount them into the container. Compare startup time with and without pre-downloaded weights.

4. **Compose Stack**: Bring up the full docker-compose stack. Configure Nginx to proxy requests to the ML API. Add rate limiting in the Nginx config.

5. **CI/CD Pipeline**: Write a GitHub Actions workflow that builds the Docker image, runs the health check, and pushes to a registry on every push to main.

## Key Takeaway

Docker is the standard packaging format for ML deployment. Multi-stage builds keep images small and rebuilds fast by caching dependency installation separately from code changes. GPU access requires the NVIDIA Container Toolkit but works seamlessly once configured. Docker Compose orchestrates the full production stack (model server + proxy + cache + monitoring) as a single unit. The choice of base image and model weight strategy are the two most impactful decisions for image size and startup time.
