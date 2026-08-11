import os
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.utils.class_weight import compute_class_weight

import wandb
from src.data.dataset import MultiModalDataset
from src.models.multimodal import MultiModalSentimentClassifier
from src.utils.metrics import compute_metrics

def parse_args():
    parser = argparse.ArgumentParser(description="Train Multi-modal Sentiment Classifier")
    parser.add_argument("--train_csv", type=str, default="data/train.csv")
    parser.add_argument("--val_csv", type=str, default="data/val.csv")
    parser.add_argument("--text_model", type=str, default="distilbert-base-uncased")
    parser.add_argument("--image_model", type=str, default="resnet50")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--ablation_mode", type=str, default="multimodal", choices=["multimodal", "text_only", "image_only"])
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--project_name", type=str, default="multimodal-sentiment")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Setup Device & Directory
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # 2. Configure Wandb Offline Mode if API key is missing to prevent blockages
    if not os.environ.get("WANDB_API_KEY"):
        os.environ["WANDB_MODE"] = "offline"
        print("WANDB_API_KEY not found. Running wandb in OFFLINE mode.")
    
    wandb.init(
        project=args.project_name,
        name=f"{args.ablation_mode}_{args.text_model}_{args.image_model}",
        config=vars(args)
    )
    
    # 3. Load DataFrames
    print(f"Loading data from {args.train_csv} and {args.val_csv}")
    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv)
    
    # 4. Tokenizer & Transforms
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)
    
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 5. Datasets & Dataloaders
    train_dataset = MultiModalDataset(train_df, tokenizer, train_transform)
    val_dataset = MultiModalDataset(val_df, tokenizer, val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 6. Initialize Model
    model = MultiModalSentimentClassifier(
        num_classes=3,
        text_model_name=args.text_model,
        image_model_name=args.image_model,
        ablation_mode=args.ablation_mode
    )
    model.to(device)
    
    # 7. Compute Class Weights for Imbalance
    classes = np.unique(train_df['label'].values)
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=train_df['label'].values
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float, device=device)
    print(f"Calculated class weights: {class_weights}")
    
    # Loss function with imbalance handling
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    
    # 8. Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    # 9. Training Loop
    best_val_f1 = 0.0
    checkpoint_name = f"best_model_{args.ablation_mode}_lr{args.lr}.pt"
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_train_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            
            logits = model(input_ids=input_ids, attention_mask=attention_mask, images=images)
            loss = criterion(logits, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            total_train_loss += loss.item()
            
        avg_train_loss = total_train_loss / len(train_loader)
        
        # Validation evaluation
        model.eval()
        total_val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                images = batch['image'].to(device)
                labels = batch['label'].to(device)
                
                logits = model(input_ids=input_ids, attention_mask=attention_mask, images=images)
                loss = criterion(logits, labels)
                
                total_val_loss += loss.item()
                
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
                
        avg_val_loss = total_val_loss / len(val_loader)
        metrics = compute_metrics(all_labels, all_preds)
        
        print(f"Epoch {epoch}/{args.epochs} - "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | "
              f"Val Acc: {metrics['accuracy']:.4f} | "
              f"Val F1: {metrics['f1_score']:.4f}")
        
        # Log to WandB
        wandb.log({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "val_accuracy": metrics['accuracy'],
            "val_precision": metrics['precision'],
            "val_recall": metrics['recall'],
            "val_f1_score": metrics['f1_score']
        })
        
        # Checkpoint based on F1-Score
        if metrics['f1_score'] > best_val_f1:
            best_val_f1 = metrics['f1_score']
            checkpoint_path = os.path.join(args.checkpoint_dir, checkpoint_name)
            torch.save(model.state_dict(), checkpoint_path)
            print(f"New best validation F1-Score: {best_val_f1:.4f}. Saved model weights to {checkpoint_path}")
            
            # Save standard generic model checkpoint for API use if multimodal
            if args.ablation_mode == "multimodal":
                torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, "best_model.pt"))
                
    # Write best F1 score to a file for model selection
    f1_file = os.path.join(args.checkpoint_dir, f"f1_{args.ablation_mode}_lr{args.lr}.txt")
    with open(f1_file, "w") as f:
        f.write(str(best_val_f1))

    wandb.finish()
    print("Training process finished.")

if __name__ == "__main__":
    main()
