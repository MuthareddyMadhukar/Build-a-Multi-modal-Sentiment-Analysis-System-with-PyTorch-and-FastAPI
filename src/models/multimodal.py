import torch
import torch.nn as nn
from transformers import AutoModel
import torchvision.models as models

class MultiModalSentimentClassifier(nn.Module):
    """
    Dual-branch neural network integrating a pre-trained Transformer (DistilBERT)
    and a pre-trained CNN (ResNet50) for multi-modal sentiment classification.
    """
    def __init__(self, num_classes=3, text_model_name="distilbert-base-uncased", image_model_name="resnet50", ablation_mode="multimodal", freeze_backbones=True):
        """
        Initializes the dual-branch network.
        
        Args:
            num_classes (int): Number of sentiment classes (default 3: negative, neutral, positive).
            text_model_name (str): HuggingFace pre-trained model name.
            image_model_name (str): Torchvision pre-trained CNN model name.
            ablation_mode (str): One of 'multimodal', 'text_only', or 'image_only'.
            freeze_backbones (bool): Whether to freeze parameter weights of text and image extractors.
        """
        super().__init__()
        self.ablation_mode = ablation_mode
        
        # 1. Text Feature Extractor
        print(f"Initializing text extractor: {text_model_name}")
        self.text_extractor = AutoModel.from_pretrained(text_model_name, attn_implementation="eager")
        text_hidden_dim = self.text_extractor.config.hidden_size # Usually 768 for DistilBERT
        
        # 2. Image Feature Extractor
        print(f"Initializing image extractor: {image_model_name}")
        if image_model_name == "resnet50":
            # Using weights=ResNet50_Weights.DEFAULT in newer torchvision, falling back if not available
            try:
                self.image_extractor = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            except AttributeError:
                self.image_extractor = models.resnet50(pretrained=True)
                
            image_hidden_dim = self.image_extractor.fc.in_features # 2048 for ResNet50
            # Replace classification head with Identity to extract pooled features
            self.image_extractor.fc = nn.Identity()
        else:
            raise ValueError(f"Unsupported image model: {image_model_name}")
            
        # Freeze backbones
        if freeze_backbones:
            print("Freezing text and image extractor backbones.")
            for param in self.text_extractor.parameters():
                param.requires_grad = False
            for param in self.image_extractor.parameters():
                param.requires_grad = False
            
        # 3. Fusion & Classification Head
        fused_dim = text_hidden_dim + image_hidden_dim # 768 + 2048 = 2816
        
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, input_ids, attention_mask, images):
        """
        Defines the forward pass.
        
        Args:
            input_ids (Tensor): Token input IDs of shape (batch_size, sequence_length)
            attention_mask (Tensor): Attention mask of shape (batch_size, sequence_length)
            images (Tensor): Image tensor of shape (batch_size, C, H, W)
            
        Returns:
            Tensor: Raw logits of shape (batch_size, num_classes)
        """
        batch_size = input_ids.size(0)
        
        # Extract text embeddings
        if self.ablation_mode == "image_only":
            # Zero out text embeddings
            text_embeds = torch.zeros(batch_size, self.text_extractor.config.hidden_size, device=input_ids.device)
        else:
            text_outputs = self.text_extractor(input_ids=input_ids, attention_mask=attention_mask)
            # CLS token representation is the first token of the last hidden state
            text_embeds = text_outputs.last_hidden_state[:, 0, :]
            
        # Extract image embeddings
        if self.ablation_mode == "text_only":
            # Zero out image embeddings (2048 dimensions for ResNet50)
            text_hidden_dim = self.text_extractor.config.hidden_size
            image_embeds = torch.zeros(batch_size, 2048, device=images.device)
        else:
            image_embeds = self.image_extractor(images)
            
        # Fusion via concatenation
        fused_features = torch.cat((text_embeds, image_embeds), dim=1)
        
        # Classification
        logits = self.classifier(fused_features)
        
        return logits
