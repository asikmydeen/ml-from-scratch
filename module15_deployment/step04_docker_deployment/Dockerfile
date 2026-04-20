# =============================================================
# Multi-Stage Dockerfile for ML API Server
# =============================================================
#
# This Dockerfile demonstrates production patterns for
# containerizing an ML model serving API.
#
# Key concepts:
#   - Multi-stage build (cache dependencies separately from code)
#   - Non-root user (security)
#   - Health check (orchestration)
#   - PYTHONUNBUFFERED (real-time logging)
#   - .dockerignore awareness (exclude large files)
#
# Build:
#   docker build -t ml-api .
#
# Run (CPU):
#   docker run -p 8000:8000 ml-api
#
# Run (GPU):
#   docker run --gpus all -p 8000:8000 ml-api
#
# =============================================================

# --------------------------------------------------
# Stage 1: Dependencies (cached unless requirements change)
# --------------------------------------------------
# Using python:3.12-slim for small base size (~150MB).
# For GPU: replace with pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime
FROM python:3.12-slim AS dependencies

# Prevent Python from writing .pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies needed for some Python packages
# (build-essential for C extensions, curl for health checks)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        curl \
        build-essential && \
    rm -rf /var/lib/apt/lists/*

# Create a virtual environment (cleaner than global install)
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy ONLY requirements first — this layer is cached until
# requirements.txt changes. This is the key optimization:
# code changes don't trigger a full pip install.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/requirements.txt

# --------------------------------------------------
# Stage 2: Model download (optional, cached separately)
# --------------------------------------------------
# Uncomment this stage to bake model weights into the image.
# This makes the image self-contained but larger (~2-5GB).
#
# FROM dependencies AS model-download
# RUN python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; \
#     AutoTokenizer.from_pretrained('gpt2'); \
#     AutoModelForCausalLM.from_pretrained('gpt2')"

# --------------------------------------------------
# Stage 3: Runtime (final image)
# --------------------------------------------------
FROM python:3.12-slim AS runtime

# Copy the virtual environment from the builder stage
# This avoids installing build tools in the final image
COPY --from=dependencies /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install only runtime system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

# Create a non-root user (security best practice)
# Running as root in a container is a security risk —
# if the container is compromised, the attacker has root access
RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid 1000 --create-home appuser

# Set up application directory
WORKDIR /app

# Copy application code
# .dockerignore should exclude: .git, __pycache__, *.pyc,
# model weights, data files, notebooks, etc.
COPY --chown=appuser:appuser . /app

# Switch to non-root user
USER appuser

# Expose the API port
EXPOSE 8000

# Health check — Docker and orchestrators use this to know
# if the container is healthy. start-period gives the model
# time to load before health checks begin.
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command: run the server
# Using exec form (JSON array) so signals are properly forwarded
# to the Python process (important for graceful shutdown)
CMD ["python", "simple_server.py", "--serve", "--host", "0.0.0.0", "--port", "8000"]
