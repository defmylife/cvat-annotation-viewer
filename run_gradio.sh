#!/bin/bash
# chmod +x run_gradio.sh

# Set script to exit on any error
set -e

# Define names
IMAGE_NAME="gradio-app"
CONTAINER_NAME="cvat-annotation-viewer-service"
HOST_VOLUME_PATH="$(pwd)"         # Current directory
CONTAINER_VOLUME_PATH="/app"      # Mount point inside container

# Optional flag to force rebuild
FORCE_REBUILD=false
if [[ "$1" == "--rebuild" ]]; then
  FORCE_REBUILD=true
fi

# Build image only if missing or forced
if [[ "$(docker images -q $IMAGE_NAME 2> /dev/null)" == "" || "$FORCE_REBUILD" == true ]]; then
  echo "🔨 Building Docker image: $IMAGE_NAME"
  docker build -t $IMAGE_NAME .
else
  echo "✅ Using existing image: $IMAGE_NAME"
fi

# Optional: Remove existing container to avoid conflict
docker rm -f $CONTAINER_NAME 2>/dev/null || true

# Run container with volume mount
echo "🚀 Running container from image: $IMAGE_NAME"
docker run -d \
  --name $CONTAINER_NAME \
  -p 7860:7860 \
  -v "$HOST_VOLUME_PATH:$CONTAINER_VOLUME_PATH" \
  --restart unless-stopped \
  $IMAGE_NAME