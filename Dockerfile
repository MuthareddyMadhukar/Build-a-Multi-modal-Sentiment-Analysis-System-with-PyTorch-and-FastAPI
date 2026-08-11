FROM python:3.10-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    WANDB_MODE=offline

WORKDIR /app

# Install system dependencies (e.g., git and libraries)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download pre-trained models to cache during image build phase if desired,
# but it is also handled on first run. Let's copy source code first.
COPY . .

# Expose FastAPI default port
EXPOSE 8000

# Launch uvicorn server on container startup
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
