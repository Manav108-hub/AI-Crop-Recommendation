import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, roc_curve
)
from tqdm import tqdm
import json
import pandas as pd

from src.config import Config
from src.dataset import PlantDiseaseDataset
from src.model import create_model, load_checkpoint


def evaluate_model(model, loader, device, class_names):
    """
    Comprehensive model evaluation with all metrics
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    print("Evaluating model...")
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Evaluation'):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    return all_preds, all_labels, all_probs


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(20, 18))
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Plot
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Normalized Count'},
        square=True
    )
    
    plt.title('Confusion Matrix (Normalized)', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Confusion matrix saved to {save_path}")


def plot_per_class_metrics(precision, recall, f1, class_names, save_path):
    """Plot per-class metrics"""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    x = np.arange(len(class_names))
    
    # Precision
    axes[0].bar(x, precision, color='skyblue', alpha=0.8)
    axes[0].set_xlabel('Class', fontsize=12)
    axes[0].set_ylabel('Precision', fontsize=12)
    axes[0].set_title('Precision per Class', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(class_names, rotation=45, ha='right')
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].set_ylim([0, 1])
    
    # Recall
    axes[1].bar(x, recall, color='lightcoral', alpha=0.8)
    axes[1].set_xlabel('Class', fontsize=12)
    axes[1].set_ylabel('Recall', fontsize=12)
    axes[1].set_title('Recall per Class', fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(class_names, rotation=45, ha='right')
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].set_ylim([0, 1])
    
    # F1-Score
    axes[2].bar(x, f1, color='lightgreen', alpha=0.8)
    axes[2].set_xlabel('Class', fontsize=12)
    axes[2].set_ylabel('F1-Score', fontsize=12)
    axes[2].set_title('F1-Score per Class', fontsize=14, fontweight='bold')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(class_names, rotation=45, ha='right')
    axes[2].grid(axis='y', alpha=0.3)
    axes[2].set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Per-class metrics saved to {save_path}")


def plot_top_k_accuracy(y_true, y_probs, class_names, save_path, k_values=[1, 3, 5]):
    """Calculate and plot top-k accuracy"""
    top_k_accs = []
    
    for k in k_values:
        # Get top-k predictions
        top_k_preds = np.argsort(y_probs, axis=1)[:, -k:]
        
        # Check if true label is in top-k
        correct = 0
        for i, true_label in enumerate(y_true):
            if true_label in top_k_preds[i]:
                correct += 1
        
        accuracy = correct / len(y_true) * 100
        top_k_accs.append(accuracy)
    
    # Plot
    plt.figure(figsize=(8, 6))
    plt.bar(range(len(k_values)), top_k_accs, color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.8)
    plt.xlabel('Top-K', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Top-K Accuracy', fontsize=14, fontweight='bold')
    plt.xticks(range(len(k_values)), [f'Top-{k}' for k in k_values])
    plt.ylim([0, 100])
    
    # Add values on bars
    for i, acc in enumerate(top_k_accs):
        plt.text(i, acc + 1, f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Top-K accuracy plot saved to {save_path}")
    
    return {f'top_{k}': acc for k, acc in zip(k_values, top_k_accs)}


def save_metrics_report(y_true, y_pred, y_probs, class_names, save_path):
    """Generate and save comprehensive metrics report"""
    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred) * 100
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average='weighted'
    )
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support_per_class = \
        precision_recall_fscore_support(y_true, y_pred, average=None)
    
    # Create report
    report = {
        'overall_metrics': {
            'accuracy': float(accuracy),
            'precision': float(precision * 100),
            'recall': float(recall * 100),
            'f1_score': float(f1 * 100),
            'total_samples': int(len(y_true))
        },
        'per_class_metrics': {}
    }
    
    for i, class_name in enumerate(class_names):
        report['per_class_metrics'][class_name] = {
            'precision': float(precision_per_class[i] * 100),
            'recall': float(recall_per_class[i] * 100),
            'f1_score': float(f1_per_class[i] * 100),
            'support': int(support_per_class[i])
        }
    
    # Save to JSON
    with open(save_path, 'w') as f:
        json.dump(report, f, indent=4)
    
    print(f"Metrics report saved to {save_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Overall Accuracy: {accuracy:.2f}%")
    print(f"Weighted Precision: {precision*100:.2f}%")
    print(f"Weighted Recall: {recall*100:.2f}%")
    print(f"Weighted F1-Score: {f1*100:.2f}%")
    print("="*60)
    
    return report


def main():
    config = Config()
    config.create_dirs()
    
    print("="*60)
    print("Model Evaluation")
    print("="*60)
    
    # Load data
    print("\nLoading test dataset...")
    dataset_loader = PlantDiseaseDataset()
    _, _, test_loader, class_names = dataset_loader.get_loaders()
    
    # Create model
    print("\nLoading model...")
    model = create_model(
        num_classes=config.NUM_CLASSES,
        pretrained=False,
        device=config.DEVICE
    )
    
    # Load best checkpoint
    checkpoint_path = config.MODEL_DIR / 'best_model.pth'
    model, epoch, best_val_acc = load_checkpoint(model, checkpoint_path, config.DEVICE)
    
    # Evaluate
    y_pred, y_true, y_probs = evaluate_model(model, test_loader, config.DEVICE, class_names)
    
    # Generate all metrics and visualizations
    print("\nGenerating evaluation metrics and visualizations...")
    
    # 1. Confusion Matrix
    plot_confusion_matrix(
        y_true, y_pred, class_names,
        config.PLOT_DIR / 'confusion_matrix.png'
    )
    
    # 2. Per-class metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None
    )
    plot_per_class_metrics(
        precision, recall, f1, class_names,
        config.PLOT_DIR / 'per_class_metrics.png'
    )
    
    # 3. Top-K accuracy
    top_k_metrics = plot_top_k_accuracy(
        y_true, y_probs, class_names,
        config.PLOT_DIR / 'top_k_accuracy.png'
    )
    
    # 4. Comprehensive metrics report
    report = save_metrics_report(
        y_true, y_pred, y_probs, class_names,
        config.LOG_DIR / 'evaluation_metrics.json'
    )
    
    # 5. Classification report (sklearn)
    print("\nDetailed Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    
    print("\n" + "="*60)
    print("Evaluation Complete!")
    print(f"All outputs saved to: {config.OUTPUT_DIR}")
    print("="*60)


if __name__ == "__main__":
    main()