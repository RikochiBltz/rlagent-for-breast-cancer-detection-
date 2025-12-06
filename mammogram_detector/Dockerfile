# Mammogram Lesion Detector
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install --no-cache-dir \
    opencv-python-headless==4.8.1.78 \
    numpy==1.24.3 \
    pydicom==2.4.4 \
    Pillow==10.0.0

# Copy application code
COPY pipeline.py /app/
COPY models/ /app/models/

# Create volumes for data and outputs
VOLUME ["/data", "/outputs"]

# Default command
CMD ["python", "-c", "from pipeline import MammogramDetector; print('Detector ready')"]

