# 🩺 RL Agent for Breast Cancer Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A **Reinforcement Learning (RL) agent** combined with a **CNN classifier** for detecting lesions (masses, calcifications) in mammogram images. The system mimics how radiologists scan mammograms by using a foveated vision approach.

![Mammogram Detection Example](mammogram_detector/result.png)

---

## 🎯 Overview

This project implements an intelligent mammogram analysis system that:

1. **RL Agent (Explorer)**: Navigates through high-resolution mammogram images using a 64×64 pixel view window, learning efficient exploration patterns
2. **CNN Classifier**: Analyzes each explored patch and predicts lesion probability with confidence scores
3. **Heatmap Visualization**: Generates smooth, feathered heatmaps showing prediction confidence

### Key Features

- 🔍 **Curiosity-driven exploration** - Agent learns to cover breast tissue efficiently
- 🧠 **CBAM attention mechanism** - CNN focuses on relevant features
- 🔥 **Confidence heatmap** - Visual output showing prediction intensity
- 🐳 **Docker support** - Easy deployment with containerization
- 🌐 **HTTP API** - RESTful server for integration

---

## 📁 Project Structure

```
rlagent/
├── src/                          # Core source code
│   ├── data_loader.py            # INbreast dataset loader (DICOM/XML)
│   ├── mammogram_env_v4.py       # RL environment (curiosity-driven)
│   ├── lesion_detector_v2.py     # CNN classifier with CBAM attention
│   └── __init__.py
│
├── mammogram_detector/           # Deployable detection package
│   ├── pipeline.py               # Main detector class
│   ├── server.py                 # HTTP API server
│   ├── models/                   # Trained model weights
│   │   ├── cnn_model.pth         # CNN classifier
│   │   ├── rl_policy.pth         # RL exploration policy
│   │   └── config.pkl            # Configuration
│   ├── Dockerfile                # Docker containerization
│   ├── docker-compose.yml        # Docker Compose config
│   └── requirements.txt          # Dependencies
│
├── outputs/                      # Trained models & results
│   ├── lesion_cnn_v2/            # Best CNN model
│   └── models/                   # Best RL model
│
├── run_test.py                   # Main test script
├── test_pipeline_v3.py           # Full evaluation pipeline
├── visualize_agent.py            # Agent visualization
├── requirements.txt              # Project dependencies
└── README.md                     # This file
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- CUDA-compatible GPU (recommended)
- INbreast dataset (for training/evaluation)

### Installation

```bash
# Clone the repository
git clone https://github.com/RikochiBltz/rlagent-for-breast-cancer-detection-.git
cd rlagent-for-breast-cancer-detection-

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Quick Test (No Dataset Required)

```bash
python run_test.py
```

This runs detection on the sample mammogram image and outputs `test_result.png`.

---

## 🧪 Testing

### Option 1: Test with Sample Image

```bash
python run_test.py
```

### Option 2: Test with Custom Image

```bash
python run_test.py --image "path/to/your/mammogram.png"
```

### Option 3: Test with INbreast Dataset

```bash
# Update DATA_DIR in run_test.py to your dataset path first
python run_test.py --dataset --n_samples 10
```

### Option 4: Full Evaluation Pipeline

```bash
python test_pipeline_v3.py
```

This runs the complete RL+CNN pipeline on multiple samples and outputs:
- Detection visualizations with heatmaps
- Precision, Recall, F1 metrics
- Coverage statistics

---

## 📖 Usage

### Python API

```python
from mammogram_detector.pipeline import MammogramDetector

# Initialize detector
detector = MammogramDetector()

# Detect lesions
result = detector.detect("mammogram.png")

# Print results
print(f"Found {result.count} lesions")
for d in result.detections:
    print(f"  Position: ({d.x}, {d.y}), Confidence: {d.confidence:.1%}")

# Create visualization with heatmap
detector.visualize(result, "output.png", "mammogram.png")
```

### HTTP API Server

```bash
cd mammogram_detector
python server.py
```

Then access:
- **Web Interface**: http://localhost:8000
- **Health Check**: GET http://localhost:8000/health
- **Detection**: POST http://localhost:8000/detect (multipart/form-data)

```bash
# Example with curl
curl -X POST -F "image=@mammogram.png" http://localhost:8000/detect
```

---

## 🐳 Deployment Options

### Option 1: Docker Container

```bash
cd mammogram_detector

# Build image
docker build -t mammogram-detector .

# Run container
docker run -p 8000:8000 mammogram-detector
```

### Option 2: Docker Compose

```bash
cd mammogram_detector
docker-compose up -d
```

### Option 3: Cloud Deployment

#### AWS EC2 / Azure VM / GCP Compute
1. Launch a GPU instance (e.g., p3.2xlarge, NC6)
2. Install Docker and NVIDIA Container Toolkit
3. Pull and run the container

```bash
# Install NVIDIA Docker
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker

# Run with GPU
docker run --gpus all -p 8000:8000 mammogram-detector
```

#### Kubernetes (K8s)

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: mammogram-detector
spec:
  replicas: 2
  selector:
    matchLabels:
      app: mammogram-detector
  template:
    metadata:
      labels:
        app: mammogram-detector
    spec:
      containers:
      - name: detector
        image: mammogram-detector:latest
        ports:
        - containerPort: 8000
        resources:
          limits:
            nvidia.com/gpu: 1
```

#### Serverless (AWS Lambda / Google Cloud Functions)
- Package the model with AWS Lambda Container Images
- Use smaller model or CPU-only inference for cold start optimization

### Option 4: Local Production Server

```bash
# Using gunicorn (Linux)
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:8000 server:app

# Using waitress (Windows)
pip install waitress
waitress-serve --port=8000 server:app
```

---

## 🏗️ Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    MAMMOGRAM IMAGE (512×512)                │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│  RL AGENT (PPO - Curiosity V4)                              │
│  • 64×64 view window                                        │
│  • 8 directional actions                                    │
│  • Curiosity-driven exploration                             │
│  • Targets 85%+ breast tissue coverage                      │
└─────────────────────────┬───────────────────────────────────┘
                          │ For each position visited
                          ▼
┌─────────────────────────────────────────────────────────────┐
│  CNN CLASSIFIER (CBAM Attention)                            │
│  • 64×64 patch input                                        │
│  • 4 conv blocks with attention                             │
│  • Binary classification: lesion / no-lesion                │
│  • Outputs confidence score (0-1)                           │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│  OUTPUT                                                     │
│  • Detections list (x, y, confidence)                       │
│  • Feathered heatmap visualization                          │
│  • Agent exploration trajectory                             │
└─────────────────────────────────────────────────────────────┘
```

### Model Specifications

| Component | Architecture | Parameters |
|-----------|--------------|------------|
| RL Policy | PPO + CNN | ~1.7M |
| CNN Classifier | VGG-style + CBAM | ~4.9M |
| Input Size | 64×64 grayscale | - |
| Confidence Threshold | >60% | - |

---

## 📊 Output Visualization

The system generates heatmap visualizations:

- **🔥 Hot regions**: High confidence predictions (>60%)
  - Brighter/denser = higher confidence
  - Feathered edges for smooth gradients
- **○ Green circles**: Ground truth lesions (30% opacity)
- **Trajectory line**: RL agent exploration path

---

## 📈 Performance

Tested on INbreast dataset:

| Metric | Value |
|--------|-------|
| Average Coverage | ~85% |
| Precision | ~0.7 |
| Recall | ~0.6 |
| F1 Score | ~0.65 |

*Note: Performance varies based on lesion type (Mass vs Calcification)*

---

## 🔧 Configuration

Edit paths in `run_test.py`:

```python
# Dataset path
DATA_DIR = r"D:\RL inbreast\INbreast Release 1.0"

# Model paths
CNN_MODEL = "outputs/lesion_cnn_v2/best_lesion_cnn_v2.pth"
RL_MODEL = "outputs/models/curiosity_v4_20251205_183931/best_model.zip"
```

---

## 📦 Dependencies

```
torch>=2.0.0
torchvision>=0.15.0
stable-baselines3>=2.0.0
gymnasium>=0.29.0
opencv-python>=4.8.0
numpy>=1.24.0
pydicom>=2.4.0
```

See `requirements.txt` for full list.

---

## 📚 Dataset

This project uses the **INbreast Database** (2012):
- 410 mammogram images (DICOM format)
- 343 annotated lesions
- Types: Mass, Calcification, Asymmetry, Distortion
- BIRADS classifications provided

**Note**: The INbreast dataset must be obtained separately from the original source.

---

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- [ ] Multi-scale feature extraction
- [ ] Ensemble models
- [ ] Real-time inference optimization
- [ ] Support for other mammogram datasets
- [ ] Web-based demo interface

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- INbreast Database creators
- Stable-Baselines3 team
- PyTorch community

---

## 📧 Contact

For questions or issues, please open a GitHub issue or contact the repository owner.

---

**⚠️ Disclaimer**: This is a research project and should not be used for clinical diagnosis. Always consult qualified medical professionals for health-related decisions.
