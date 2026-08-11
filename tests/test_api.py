import os
import time
import pytest
from fastapi.testclient import TestClient

from src.api.main import app

@pytest.fixture(scope="module")
def client():
    # Force loading of model weights on cpu if needed
    with TestClient(app) as c:
        yield c

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict_success(client):
    # Verify that predict works with a test image and text
    test_image_path = "data/raw/images/1.jpg"
    
    # If the image doesn't exist yet, we will skip or run download_data first
    if not os.path.exists(test_image_path):
        from scripts.download_data import generate_synthetic_data
        generate_synthetic_data(num_samples=10)
        
    assert os.path.exists(test_image_path), "Test image was not found/generated."
    
    with open(test_image_path, "rb") as img_file:
        files = {"image": ("1.jpg", img_file, "image/jpeg")}
        data = {"text": "I love this amazing product!"}
        
        start_time = time.time()
        response = client.post("/predict", data=data, files=files)
        latency = (time.time() - start_time) * 1000
        
        print(f"Test Latency: {latency:.2f}ms")
        
        # Check response
        assert response.status_code == 200
        json_data = response.json()
        assert "sentiment" in json_data
        assert "confidence" in json_data
        assert json_data["sentiment"] in ["positive", "neutral", "negative"]
        assert isinstance(json_data["confidence"], float)
        assert json_data["confidence"] >= 0.0 and json_data["confidence"] <= 1.0
        
        # Latency check: must be < 2000ms
        assert latency < 2000.0, f"Latency was {latency}ms, which is above 2000ms threshold."

def test_predict_empty_text(client):
    test_image_path = "data/raw/images/1.jpg"
    with open(test_image_path, "rb") as img_file:
        files = {"image": ("1.jpg", img_file, "image/jpeg")}
        data = {"text": "   "}
        response = client.post("/predict", data=data, files=files)
        # Should raise HTTP 400 Bad Request
        assert response.status_code == 400
