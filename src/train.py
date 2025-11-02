import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import time

from src.config import Config
from src.dataset import PlantDiseaseDataset
from src.model import create_model
from src.utils import (
    set_seed, EarlyStopping, MetricTracker, 
    save_checkpoint, AverageMeter
)


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None, use_amp=False):
    """Train for one epoch"""
    model.train()
    
    loss_meter = AverageMeter()
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Training', leave=False)
    
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)
        
        # Mixed precision training
        if use_amp:
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        # Calculate accuracy
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Update meters
        loss_meter.update(loss.item(), images.size(0))
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'acc': f'{100. * correct / total:.2f}%'
        })
    
    accuracy = 100. * correct / total
    return loss_meter.avg, accuracy


def validate(model, loader, criterion, device):
    """Validate the model"""
    model.eval()
    
    loss_meter = AverageMeter()
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(loader, desc='Validation', leave=False)
        
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Calculate accuracy
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update meters
            loss_meter.update(loss.item(), images.size(0))
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss_meter.avg:.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })
    
    accuracy = 100. * correct / total
    return loss_meter.avg, accuracy


def main():
    # Initialize
    config = Config()
    config.create_dirs()
    set_seed(config.SEED)
    
    print("="*60)
    print("Plant Disease Classification Training")
    print("="*60)
    print(f"Device: {config.DEVICE}")
    print(f"Mixed Precision: {config.USE_AMP}")
    print(f"Batch Size: {config.BATCH_SIZE}")
    print(f"Learning Rate: {config.LEARNING_RATE}")
    print(f"Epochs: {config.NUM_EPOCHS}")
    print("="*60)
    
    # Load data
    print("\nLoading datasets...")
    dataset_loader = PlantDiseaseDataset()
    train_loader, val_loader, test_loader, class_names = dataset_loader.get_loaders()
    
    # Save class names
    import json
    with open(config.MODEL_DIR / 'class_names.json', 'w') as f:
        json.dump(class_names, f, indent=4)
    
    # Create model
    print("\nCreating model...")
    model = create_model(
        num_classes=config.NUM_CLASSES,
        pretrained=config.PRETRAINED,
        device=config.DEVICE
    )
    
    # Loss function with class weights (optional)
    # class_weights = dataset_loader.get_class_weights()
    # criterion = nn.CrossEntropyLoss(weight=class_weights)
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Learning rate scheduler
    if config.LR_SCHEDULER == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.NUM_EPOCHS
        )
    elif config.LR_SCHEDULER == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=config.LR_STEP_SIZE, gamma=config.LR_GAMMA
        )
    else:  # plateau
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=3, verbose=True
        )
    
    # Mixed precision scaler
    scaler = GradScaler() if config.USE_AMP else None
    
    # Early stopping and metric tracking
    early_stopping = EarlyStopping(
        patience=config.PATIENCE,
        min_delta=config.MIN_DELTA,
        mode='max'
    )
    metric_tracker = MetricTracker()
    
    # Training loop
    best_val_acc = 0.0
    start_time = time.time()
    
    print("\nStarting training...")
    print("="*60)
    
    for epoch in range(1, config.NUM_EPOCHS + 1):
        epoch_start = time.time()
        
        print(f"\nEpoch {epoch}/{config.NUM_EPOCHS}")
        print("-" * 60)
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, 
            config.DEVICE, scaler, config.USE_AMP
        )
        
        # Validate
        val_loss, val_acc = validate(
            model, val_loader, criterion, config.DEVICE
        )
        
        # Update learning rate
        if config.LR_SCHEDULER == "plateau":
            scheduler.step(val_acc)
        else:
            scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        # Track metrics
        metric_tracker.update(train_loss, train_acc, val_loss, val_acc, current_lr)
        
        # Print epoch summary
        epoch_time = time.time() - epoch_start
        print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        print(f"LR: {current_lr:.6f} | Time: {epoch_time:.2f}s")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model, optimizer, epoch, best_val_acc,
                config.MODEL_DIR / 'best_model.pth'
            )
            print(f"✓ New best model saved! Val Acc: {best_val_acc:.2f}%")
        
        # Save periodic checkpoint
        if epoch % config.SAVE_FREQUENCY == 0:
            save_checkpoint(
                model, optimizer, epoch, best_val_acc,
                config.MODEL_DIR / f'checkpoint_epoch_{epoch}.pth'
            )
        
        # Early stopping
        if early_stopping(val_acc):
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break
        
        print("-" * 60)
    
    # Training complete
    total_time = time.time() - start_time
    print("\n" + "="*60)
    print("Training Complete!")
    print(f"Total Time: {total_time/60:.2f} minutes")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print("="*60)
    
    # Save training curves
    metric_tracker.plot_metrics(config.PLOT_DIR / 'training_curves.png')
    metric_tracker.save_history(config.LOG_DIR / 'training_history.json')
    
    print(f"\nOutputs saved to: {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()