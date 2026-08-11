import os
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer

from src.models.multimodal import MultiModalSentimentClassifier

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_backward_hook(self._backward_hook)
        
    def _forward_hook(self, module, input, output):
        self.activations = output
        
    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
        
    def generate(self, input_ids, attention_mask, image, target_class):
        self.model.zero_grad()
        logits = self.model(input_ids, attention_mask, image)
        
        # Calculate gradients for target class score
        score = logits[0, target_class]
        score.backward()
        
        # Extract gradients and activations
        gradients = self.gradients[0].cpu().data.numpy() # (C, H, W)
        activations = self.activations[0].cpu().data.numpy() # (C, H, W)
        
        # Global average pool the gradients
        weights = np.mean(gradients, axis=(1, 2)) # (C,)
        
        # Weighted sum of activations
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
            
        cam = np.maximum(cam, 0) # Apply ReLU
        
        # Normalize
        if np.max(cam) > 0:
            cam = cam / np.max(cam)
            
        return cam

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("data/reports", exist_ok=True)
    
    # Load test dataset to pick 3 distinct examples
    test_df = pd.read_csv("data/test.csv")
    
    # Let's find one positive, one neutral, and one negative example
    pos_idx = test_df[test_df['label'] == 2].index[0]
    neu_idx = test_df[test_df['label'] == 1].index[0]
    neg_idx = test_df[test_df['label'] == 0].index[0]
    
    target_indices = [pos_idx, neu_idx, neg_idx]
    sentiment_names = ["Negative", "Neutral", "Positive"] # 0: Neg, 1: Neu, 2: Pos
    
    # Tokenizer & Transforms
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Initialize Model & Load Checkpoint
    model = MultiModalSentimentClassifier(num_classes=3)
    model.load_state_dict(torch.load("checkpoints/best_model.pt", map_location=device))
    model.to(device)
    model.eval()
    
    # Temporarily enable requires_grad for hooks to receive gradients in explainability backward pass
    for param in model.parameters():
        param.requires_grad = True
    
    # Access last conv layer of ResNet50
    # resnet50 structure: image_extractor contains the resnet. The last layer is layer4, and its last block is layer4[-1]
    target_layer = model.image_extractor.layer4[-1]
    grad_cam = GradCAM(model, target_layer)
    
    for rank, idx in enumerate(target_indices):
        row = test_df.iloc[idx]
        text = str(row['text'])
        img_path = row['image_path']
        true_label = int(row['label'])
        
        # Tokenize text with attentions enabled
        inputs = tokenizer(text, return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        
        # Preprocess Image
        raw_image = Image.open(img_path).convert("RGB")
        image_tensor = transform(raw_image).unsqueeze(0).to(device)
        
        # Forward pass to get attention and logits
        # Enable output_attentions for transformer
        with torch.set_grad_enabled(True):
            outputs = model.text_extractor(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True)
            text_attentions = outputs.attentions
            
            # Forward pass for Grad-CAM
            logits = model(input_ids, attention_mask, image_tensor)
            pred_class = torch.argmax(logits, dim=1).item()
            
            # Generate heatmap
            cam = grad_cam.generate(input_ids, attention_mask, image_tensor, pred_class)
            
        # Parse Text Attention
        # Average attentions across heads in the last layer
        last_layer_attn = text_attentions[-1][0].cpu().detach().numpy() # (num_heads, seq_len, seq_len)
        avg_attn = np.mean(last_layer_attn, axis=0) # (seq_len, seq_len)
        cls_attn = avg_attn[0, :] # Attention from CLS token to other tokens
        
        # Map tokens back to string
        tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().numpy())
        
        # Filter special tokens for bar chart readability (optional, but let's keep them or label them)
        clean_tokens = []
        clean_attn = []
        for t, a in zip(tokens, cls_attn):
            if t not in ["[CLS]", "[SEP]", "[PAD]"]:
                clean_tokens.append(t)
                clean_attn.append(a)
                
        # Normalize clean attentions
        if sum(clean_attn) > 0:
            clean_attn = [a / sum(clean_attn) for a in clean_attn]
            
        # Prepare Plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Plot 1: Raw Image
        axes[0].imshow(raw_image)
        axes[0].set_title(f"Raw Image (ID: {row['id']})")
        axes[0].axis('off')
        
        # Plot 2: Grad-CAM Overlay
        # Resize CAM to match raw image size
        cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize(raw_image.size, Image.BILINEAR)) / 255.0
        
        axes[1].imshow(raw_image)
        # Overlay heatmap using jet colormap
        heatmap = plt.cm.jet(cam_resized)[:, :, :3]
        axes[1].imshow(heatmap, alpha=0.4)
        axes[1].set_title(f"Grad-CAM (Pred: {sentiment_names[pred_class]})")
        axes[1].axis('off')
        
        # Plot 3: Text Attention
        if clean_tokens:
            axes[2].barh(clean_tokens, clean_attn, color='skyblue')
            axes[2].set_xlabel('CLS Token Attention Weight')
            axes[2].set_title('Word Importance')
            axes[2].invert_yaxis()
        else:
            axes[2].text(0.5, 0.5, 'No valid tokens', ha='center', va='center')
            
        plt.suptitle(f"Sample {rank+1}: Input Text: \"{text}\"\nTrue Label: {sentiment_names[true_label]} | Predicted: {sentiment_names[pred_class]}", y=0.98)
        plt.tight_layout()
        
        # Save output figure
        fig_save_path = f"data/reports/interpretability_sample_{rank+1}.png"
        plt.savefig(fig_save_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        print(f"Saved explanation plot for sample {rank+1} to {fig_save_path}")

if __name__ == "__main__":
    main()
