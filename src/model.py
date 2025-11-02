import torch
import torch.nn as nn
import timm
from src.config import Config

class PlantDiseaseModel(nn.Module):
    """EfficientNet-based model for plant disease classification"""
    
    def __init__(self, num_classes=38, pretrained=True):
        super(PlantDiseaseModel, self).__init__()
        
        # Load pretrained EfficientNet-B0
        self.backbone = timm.create_model(
            Config.MODEL_NAME,
            pretrained=pretrained,
            num_classes=0  # Remove the classifier head
        )
        
        # Get the number of features from the backbone
        num_features = self.backbone.num_features
        
        # Custom classifier with dropout for regularization
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        # Extract features
        features = self.backbone(x)
        
        # Classify
        output = self.classifier(features)
        
        return output
    
    def freeze_backbone(self):
        """Freeze backbone for transfer learning"""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone for fine-tuning"""
        for param in self.backbone.parameters():
            param.requires_grad = True


def create_model(num_classes=38, pretrained=True, device='cuda'):
    """
    Create and initialize the model
    Args:
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        device: Device to load model on
    Returns:
        model: Initialized model
    """
    model = PlantDiseaseModel(num_classes=num_classes, pretrained=pretrained)
    model = model.to(device)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel: {Config.MODEL_NAME}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Device: {device}\n")
    
    return model


def load_checkpoint(model, checkpoint_path, device='cuda'):
    """Load model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"Loaded checkpoint from {checkpoint_path}")
    print(f"Epoch: {checkpoint['epoch']}, Best Val Acc: {checkpoint['best_val_acc']:.4f}")
    
    return model, checkpoint['epoch'], checkpoint['best_val_acc']