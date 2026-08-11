import os
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import AutoTokenizer

from src.data.dataset import MultiModalDataset
from src.models.multimodal import MultiModalSentimentClassifier
from src.utils.metrics import compute_metrics

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Multi-modal Sentiment Classifier")
    parser.add_argument("--model_path", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--data_csv", type=str, default="data/test.csv")
    parser.add_argument("--text_model", type=str, default="distilbert-base-uncased")
    parser.add_argument("--image_model", type=str, default="resnet50")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--ablation_mode", type=str, default="multimodal")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load test split
    if not os.path.exists(args.data_csv):
        # Fallback to look inside data/test/ if directory is passed
        # This handles cases where data_dir argument might be passed instead of csv
        # By searching for a csv in the folder
        parent_dir = os.path.dirname(args.data_csv)
        if os.path.exists(os.path.join(parent_dir, "test.csv")):
            args.data_csv = os.path.join(parent_dir, "test.csv")
        elif os.path.exists("data/test.csv"):
            args.data_csv = "data/test.csv"
        else:
            raise FileNotFoundError(f"Could not locate evaluation dataset CSV. Checked: {args.data_csv}")
            
    test_df = pd.read_csv(args.data_csv)
    
    # Tokenizer & Transforms
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_dataset = MultiModalDataset(test_df, tokenizer, test_transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Initialize Model
    model = MultiModalSentimentClassifier(
        num_classes=3,
        text_model_name=args.text_model,
        image_model_name=args.image_model,
        ablation_mode=args.ablation_mode
    )
    
    # Load weights
    if os.path.exists(args.model_path):
        # Map location cpu/cuda
        state_dict = torch.load(args.model_path, map_location=device)
        model.load_state_dict(state_dict)
    else:
        print(f"Warning: Model checkpoint {args.model_path} not found. Running with random initialization.")
        
    model.to(device)
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(input_ids=input_ids, attention_mask=attention_mask, images=images)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
    metrics = compute_metrics(all_labels, all_preds)
    
    # Print formatted output for automatic grading parser
    acc_percent = metrics['accuracy'] * 100
    f1_percent = metrics['f1_score'] * 100
    
    print(f"Test Accuracy: {acc_percent:.2f}%")
    print(f"Test F1-Score: {f1_percent:.2f}%")

if __name__ == "__main__":
    main()
