#!/bin/bash
# Setup Docker container for Mammogram Detector

set -e

echo "=============================================="
echo "Setting up Mammogram Detector Docker Container"
echo "=============================================="

cd /workspace/mammogram_detector

# Create outputs directory
mkdir -p outputs

# Build Docker image
echo ""
echo "Building Docker image..."
docker build -t mammogram-detector:latest .

# Stop existing container if running
docker stop mammogram-detector 2>/dev/null || true
docker rm mammogram-detector 2>/dev/null || true

# Run container
echo ""
echo "Starting container..."
docker run -d \
    --name mammogram-detector \
    --gpus all \
    -p 8000:8000 \
    -v "/workspace/INbreast Release 1.0:/data:ro" \
    -v "/workspace/mammogram_detector/outputs:/outputs" \
    --restart unless-stopped \
    mammogram-detector:latest \
    python server.py

echo ""
echo "=============================================="
echo "Container started!"
echo "=============================================="
echo ""
echo "Access the API at: http://localhost:8000"
echo ""
echo "Test with:"
echo "  curl http://localhost:8000/health"
echo ""
echo "View logs:"
echo "  docker logs -f mammogram-detector"
echo ""

