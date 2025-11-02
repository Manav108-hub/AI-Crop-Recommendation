import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets
from pathlib import Path
from PIL import Image
from src.config import Config

class PlantDiseaseDataset:
    """Dataset loader with preprocessing and augmentation"""
    
    def __init__(self):
        self.config = Config()
        
    def get_transforms(self, mode='train'):
        """
        Get image transformations
        Args:
            mode: 'train' or 'val'
        """
        if mode == 'train':
            transform = transforms.Compose([
                transforms.Resize((self.config.IMG_SIZE + 32, self.config.IMG_SIZE + 32)),
                transforms.RandomCrop(self.config.IMG_SIZE),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.RandomRotation(self.config.ROTATION_DEGREES),
                transforms.ColorJitter(
                    brightness=self.config.BRIGHTNESS,
                    contrast=self.config.CONTRAST,
                    saturation=0.2,
                    hue=0.1
                ),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.config.MEAN, std=self.config.STD),
                transforms.RandomErasing(p=0.2, scale=(0.02, 0.15))
            ])
        else:
            transform = transforms.Compose([
                transforms.Resize((self.config.IMG_SIZE, self.config.IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.config.MEAN, std=self.config.STD)
            ])
        
        return transform
    
    def get_loaders(self):
        """
        Create train, validation, and test data loaders
        Returns:
            train_loader, val_loader, test_loader, class_names
        """
        # Training dataset with augmentation
        train_dataset = datasets.ImageFolder(
            root=self.config.TRAIN_DIR,
            transform=self.get_transforms('train')
        )
        
        # Validation dataset without augmentation
        val_dataset = datasets.ImageFolder(
            root=self.config.VALID_DIR,
            transform=self.get_transforms('val')
        )
        
        # Test dataset
        test_dataset = datasets.ImageFolder(
            root=self.config.TEST_DIR,
            transform=self.get_transforms('val')
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=True,
            num_workers=self.config.NUM_WORKERS,
            pin_memory=self.config.PIN_MEMORY,
            persistent_workers=True if self.config.NUM_WORKERS > 0 else False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False,
            num_workers=self.config.NUM_WORKERS,
            pin_memory=self.config.PIN_MEMORY,
            persistent_workers=True if self.config.NUM_WORKERS > 0 else False
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False,
            num_workers=self.config.NUM_WORKERS,
            pin_memory=self.config.PIN_MEMORY
        )
        
        # Get class names
        class_names = train_dataset.classes
        
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        print(f"Test samples: {len(test_dataset)}")
        print(f"Number of classes: {len(class_names)}")
        
        return train_loader, val_loader, test_loader, class_names
    
    def get_class_weights(self):
        """Calculate class weights for imbalanced datasets"""
        from collections import Counter
        
        train_dataset = datasets.ImageFolder(root=self.config.TRAIN_DIR)
        class_counts = Counter(train_dataset.targets)
        
        total_samples = len(train_dataset)
        num_classes = len(class_counts)
        
        # Calculate weights (inverse frequency)
        weights = torch.zeros(num_classes)
        for cls_idx, count in class_counts.items():
            weights[cls_idx] = total_samples / (num_classes * count)
        
        return weights.to(self.config.DEVICE)