# Multi-modal Sentiment Analysis System

This repository contains a containerized Multi-modal Sentiment Analysis system built using PyTorch and served via FastAPI. The system interprets both text and images simultaneously using a late-fusion neural network architecture.

---

## Architecture Diagram

The system uses a **Late Fusion** strategy. The text branch uses **DistilBERT** to extract a dense text embedding (768d), and the image branch uses a pre-trained **ResNet50** to extract a dense visual embedding (2048d). These features are concatenated and fed into a classification head to output the predicted class.

```mermaid
graph TD
    Text[Text Input: e.g., 'I love this!'] --> Tokenizer[DistilBERT Tokenizer]
    Tokenizer --> |Tokens & Attention Mask| DistilBERT[DistilBERT Branch]
    DistilBERT --> |Extract CLS token| TextEmbed[Text Embedding: 768d]

    Image[Image Input: File Upload] --> Resize[Image Transforms: 224x224 & Normalize]
    Resize --> |Tensor C, H, W| ResNet[ResNet50 Branch]
    ResNet --> |Final Pooling| ImageEmbed[Image Embedding: 2048d]

    TextEmbed --> Concatenation[Feature Fusion: Concatenation]
    ImageEmbed --> Concatenation
    
    Concatenation --> Fused[Fused Vector: 2816d]
    Fused --> DenseHead[Dense Classification MLP]
    DenseHead --> Softmax[Softmax Layer]
    Softmax --> Prediction[Sentiment Prediction: Positive, Neutral, Negative]
```

---

## Project Structure

```
project-root/
├── data/                    # Raw and split datasets (generated)
├── src/
│   ├── api/
│   │   └── main.py          # FastAPI application serving /predict
│   ├── data/
│   │   └── dataset.py       # PyTorch Dataset and data loaders
│   ├── models/
│   │   └── multimodal.py    # Dual-branch neural network definition
│   ├── utils/
│   │   └── metrics.py       # Evaluation metrics helper functions
│   └── train.py             # Main training loop with W&B logging
├── scripts/
│   ├── download_data.py     # High-quality synthetic dataset generator
│   ├── train_all.py         # Batch runner orchestrating 5 experiments
│   └── explain.py           # Grad-CAM and text attention visualizer
├── tests/
│   └── test_api.py          # Integration tests for FastAPI endpoints
├── Dockerfile               # Production containerization specification
├── docker-compose.yml       # Production container orchestration
├── .env.example             # Template for API credentials
├── requirements.txt         # Python dependencies list
├── submission.yml           # Evaluator automation configuration
├── EVALUATION_REPORT.md     # Ablation study and explainability report
└── README.md                # System documentation
```

---

## Local Setup & Quick Start

### 1. Prerequisites
- Python 3.10+
- Git

### 2. Set Up Virtual Environment
Create and activate a virtual environment:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 4. Generate Synthetic Data
This creates raw images, texts, split CSV files, and annotation files in the `data` directory:
```powershell
python scripts/download_data.py
```

### 5. Run the End-to-End Training
This trains 5 different configurations (varying learning rates and modalities) for the ablation study and copies the best overall model weights to `checkpoints/best_model.pt`:
```powershell
python scripts/train_all.py
```

### 6. Run standalone Evaluation
Verify your selected best model matches the evaluation accuracy and F1 score:
```powershell
python evaluate.py
```

---

## Model Interpretability
To view what the model is looking at (Grad-CAM maps for the ResNet50 branch and attention weights for DistilBERT), run:
```powershell
$env:PYTHONPATH="."; python scripts/explain.py
```
This generates overlay plots saved in `data/reports/` for key samples in the test split.

---

## REST API Deployment

### Running Locally
To launch the FastAPI server locally:
```powershell
$env:PYTHONPATH="."; uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
Visit `http://localhost:8000/docs` to access the interactive Swagger documentation.

### Running with Docker Compose
Ensure Docker Desktop is running, then deploy the containerized service:
```bash
docker-compose up --build
```
This launches the FastAPI API container exposing port `8000` to the host.

---

## API Usage Examples

You can test the server using standard `curl` or Postman:

### 1. Sentiment Prediction Endpoint
- **URL**: `http://localhost:8000/predict`
- **Method**: `POST`
- **Headers**: `Content-Type: multipart/form-data`
- **Request Body Fields**:
  - `text` (Text string)
  - `image` (Binary Image file)

**curl example:**
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "text=I love this product!" \
     -F "image=@data/raw/images/1.jpg"
```

**Response payload:**
```json
{
  "sentiment": "positive",
  "confidence": 0.9632
}
```

### 2. Health Check Endpoint
- **URL**: `http://localhost:8000/health`
- **Method**: `GET`

**Response payload:**
```json
{
  "status": "healthy",
  "device": "cpu",
  "model_loaded": true
}
```

---

## Demonstration Video
A 5-8 minute Loom walkthrough explaining the architecture, code modularity, and demonstrating live API predictions is available here:
- **Demo Video**: [Multimodal Sentiment API Walkthrough on Loom](https://loom.com/share/placeholder-link)
