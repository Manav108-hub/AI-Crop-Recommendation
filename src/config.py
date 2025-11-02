import torch
from pathlib import Path

class Config:
    # Paths
    DATA_DIR = Path("data")
    TRAIN_DIR = DATA_DIR / "train"
    VALID_DIR = DATA_DIR / "valid"
    TEST_DIR = DATA_DIR / "test"
    
    MODEL_DIR = Path("models")
    OUTPUT_DIR = Path("outputs")
    PLOT_DIR = OUTPUT_DIR / "plots"
    LOG_DIR = OUTPUT_DIR / "logs"
    
    # Model hyperparameters
    MODEL_NAME = "efficientnet_b0"  # Using EfficientNet-B0 for speed
    NUM_CLASSES = 38  # Plant disease classes
    PRETRAINED = True
    
    # Training hyperparameters
    BATCH_SIZE = 32
    NUM_EPOCHS = 30
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    
    # Learning rate scheduler
    LR_SCHEDULER = "cosine"  # Options: "step", "cosine", "plateau"
    LR_STEP_SIZE = 10
    LR_GAMMA = 0.1
    
    # Image preprocessing
    IMG_SIZE = 224
    MEAN = [0.485, 0.456, 0.406]  # ImageNet mean
    STD = [0.229, 0.224, 0.225]   # ImageNet std
    
    # Data augmentation
    ROTATION_DEGREES = 20
    BRIGHTNESS = 0.2
    CONTRAST = 0.2
    
    # Training settings
    NUM_WORKERS = 4
    PIN_MEMORY = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Early stopping
    PATIENCE = 7
    MIN_DELTA = 0.001
    
    # Checkpointing
    SAVE_BEST_ONLY = True
    SAVE_FREQUENCY = 5  # Save every N epochs
    
    # Mixed precision training
    USE_AMP = True  # Automatic Mixed Precision for faster training
    
    # Seed for reproducibility
    SEED = 42
    
    @classmethod
    def create_dirs(cls):
        """Create necessary directories"""
        cls.MODEL_DIR.mkdir(exist_ok=True, parents=True)
        cls.PLOT_DIR.mkdir(exist_ok=True, parents=True)
        cls.LOG_DIR.mkdir(exist_ok=True, parents=True)