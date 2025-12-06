# Mammogram Lesion Detector

## Quick Start

```python
from pipeline import MammogramDetector

# Initialize (loads CNN + RL models)
detector = MammogramDetector()

# Detect lesions
result = detector.detect("mammogram.png")

# Print results
print(f"Found {result.count} lesions")
for d in result.detections:
    print(f"  Position: ({d.x}, {d.y}), Confidence: {d.confidence:.2f}")

# Create visualization
detector.visualize(result, "output.png", "mammogram.png")
```

## Files
- `pipeline.py` - Main detector class
- `models/` - Trained model weights
- `test.py` - Test script
- `requirements.txt` - Python dependencies

## Requirements
- Python 3.10+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

## Install
```bash
pip install -r requirements.txt
```
