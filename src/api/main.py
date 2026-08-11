import os
import io
import time
import torch
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer

from src.models.multimodal import MultiModalSentimentClassifier

app = FastAPI(title="Multi-modal Sentiment API", description="API serving dual-branch PyTorch sentiment analysis classifier.")

# Global model and preprocessing variables
device = None
model = None
tokenizer = None
image_transforms = None
sentiment_labels = ["negative", "neutral", "positive"]

@app.on_event("startup")
def startup_event():
    global device, model, tokenizer, image_transforms
    
    # 1. Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"API using device: {device}")
    
    # 2. Initialize Tokenizer & Transforms
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    
    image_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 3. Instantiate Model
    model = MultiModalSentimentClassifier(num_classes=3, ablation_mode="multimodal")
    
    # 4. Load Pre-trained Checkpoint
    checkpoint_path = "checkpoints/best_model.pt"
    if os.path.exists(checkpoint_path):
        print(f"Loading model weights from {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        print("Warning: Trained checkpoint not found. Starting with randomly initialized weights.")
        
    model.to(device)
    model.eval()
    print("API startup sequence complete. Model is ready for inference.")

@app.post("/predict")
async def predict_sentiment(text: str = Form(...), image: UploadFile = File(...)):
    start_time = time.time()
    
    # Validate text input
    if not text.strip():
        raise HTTPException(status_code=400, detail="Input text must not be empty.")
        
    # Read and decode the image file
    try:
        image_content = await image.read()
        img = Image.open(io.BytesIO(image_content)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")
        
    # Preprocess text and image
    try:
        # Tokenize text
        encoding = tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=64,
            return_tensors='pt'
        )
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        # Transform image
        img_tensor = image_transforms(img).unsqueeze(0).to(device)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in data preprocessing: {str(e)}")
        
    # Perform inference
    try:
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask, images=img_tensor)
            probs = torch.softmax(logits, dim=1)
            
            confidence = torch.max(probs).item()
            pred_class = torch.argmax(probs).item()
            
        sentiment = sentiment_labels[pred_class]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
        
    latency_ms = (time.time() - start_time) * 1000
    print(f"Request processed in {latency_ms:.2f}ms")
    
    return {
        "sentiment": sentiment,
        "confidence": float(confidence)
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "device": str(device),
        "model_loaded": model is not None
    }
