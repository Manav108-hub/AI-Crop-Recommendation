import torch
import json
from PIL import Image
import numpy as np
from pathlib import Path
import argparse

from src.config import Config
from src.model import create_model, load_checkpoint
from src.dataset import PlantDiseaseDataset


def predict_image(image_path, model, transform, class_names, device, top_k=3):
    """
    Predict disease from a single image
    
    Args:
        image_path: Path to image
        model: Trained model
        transform: Image preprocessing transform
        class_names: List of class names
        device: Device to run on
        top_k: Number of top predictions to return
    
    Returns:
        predictions: List of (class_name, probability) tuples
    """
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Predict
    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
    
    # Get top-k predictions
    top_probs, top_indices = probabilities.topk(top_k, dim=1)
    top_probs = top_probs.squeeze().cpu().numpy()
    top_indices = top_indices.squeeze().cpu().numpy()
    
    # Format results
    predictions = []
    for prob, idx in zip(top_probs, top_indices):
        predictions.append({
            'class': class_names[idx],
            'probability': float(prob * 100)
        })
    
    return predictions


def main():
    parser = argparse.ArgumentParser(description='Predict plant disease from image')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--checkpoint', type=str, default='models/best_model.pth', 
                        help='Path to model checkpoint')
    parser.add_argument('--top-k', type=int, default=3, 
                        help='Number of top predictions to show')
    args = parser.parse_args()
    
    config = Config()
    
    # Load class names
    class_names_path = config.MODEL_DIR / 'class_names.json'
    with open(class_names_path, 'r') as f:
        class_names = json.load(f)
    
    print(f"Loaded {len(class_names)} classes")
    
    # Create model and load checkpoint
    print("Loading model...")
    model = create_model(
        num_classes=config.NUM_CLASSES,
        pretrained=False,
        device=config.DEVICE
    )
    
    model, _, _ = load_checkpoint(model, args.checkpoint, config.DEVICE)
    
    # Get preprocessing transform
    dataset_loader = PlantDiseaseDataset()
    transform = dataset_loader.get_transforms('val')
    
    # Predict
    print(f"\nPredicting for: {args.image}")
    predictions = predict_image(
        args.image, model, transform, class_names, 
        config.DEVICE, args.top_k
    )
    
    # Display results
    print("\n" + "="*60)
    print(f"Top-{args.top_k} Predictions:")
    print("="*60)
    
    for i, pred in enumerate(predictions, 1):
        print(f"{i}. {pred['class']:<40} {pred['probability']:>6.2f}%")
    
    print("="*60)


if __name__ == "__main__":
    main()