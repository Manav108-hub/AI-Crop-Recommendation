# 🌱 Plant Disease Classification with EfficientNet

A production-ready PyTorch implementation for classifying plant diseases using EfficientNet-B0 with transfer learning.

## 📊 Dataset

This project uses the **New Plant Diseases Dataset** from Kaggle:
- 87,900 images of healthy and diseased plant leaves
- 38 classes across 14 crop species
- Dataset Link: https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset

## 🚀 Features

- ✅ **EfficientNet-B0** with transfer learning
- ✅ **Mixed Precision Training** (AMP) for faster training
- ✅ **Advanced Data Augmentation** (rotation, flip, color jitter, etc.)
- ✅ **Comprehensive Metrics** (accuracy, precision, recall, F1, top-k)
- ✅ **Beautiful Visualizations** (training curves, confusion matrix, per-class metrics)
- ✅ **Early Stopping** and learning rate scheduling
- ✅ **GPU Support** with automatic device detection
- ✅ **Clean Code** structure with modular design

## 📦 Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd crop-classification

# Install dependencies
pip install -r requirements.txt
```

## 📁 Data Setup

1. Download the dataset from Kaggle:
```bash
kaggle datasets download -d vipoooool/new-plant-diseases-dataset
unzip new-plant-diseases-dataset.zip
```

2. Organize the data in this structure:
```
data/
├── train/
│   ├── class_1/
│   ├── class_2/
│   └── ...
├── valid/
│   ├── class_1/
│   ├── class_2/
│   └── ...
└── test/
    ├── class_1/
    ├── class_2/
    └── ...
```

## 🎯 Training

Train the model with default hyperparameters:

```bash
python -m src.train
```

### Training Features:
- **Automatic GPU detection**
- **Mixed precision training** (faster on modern GPUs)
- **Early stopping** to prevent overfitting
- **Learning rate scheduling** (cosine annealing)
- **Automatic checkpointing** of best model
- **Progress bars** with real-time metrics

### Hyperparameters (in `src/config.py`):

```python
BATCH_SIZE = 32
NUM_EPOCHS = 30
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
IMG_SIZE = 224
```

## 📈 Evaluation

Evaluate the trained model on the test set:

```bash
python -m src.evaluate
```

This generates:
- ✅ Confusion matrix (normalized)
- ✅ Per-class precision, recall, F1-score
- ✅ Top-1, Top-3, Top-5 accuracy
- ✅ Comprehensive JSON metrics report
- ✅ Detailed classification report

## 🔮 Prediction

Predict disease from a single image:

```bash
python predict.py --image path/to/image.jpg --top-k 3
```

Example output:
```
Top-3 Predictions:
==================================================
1. Tomato___Late_blight                    95.67%
2. Tomato___Early_blight                    3.21%
3. Tomato___healthy                         0.89%
==================================================
```

## 📊 Expected Performance

With the default configuration, you should expect:

- **Training Accuracy**: ~98-99%
- **Validation Accuracy**: ~96-97%
- **Test Accuracy**: ~95-96%
- **Training Time**: ~2-3 hours on a modern GPU (RTX 3080)

## 🎨 Visualizations

After training, check the `outputs/plots/` directory for:

1. **Training Curves**: Loss and accuracy over epochs
2. **Confusion Matrix**: Per-class prediction performance
3. **Per-Class Metrics**: Precision, recall, F1-score bar charts
4. **Top-K Accuracy**: Performance at different prediction depths

## 🛠️ Project Structure

```
crop-classification/
│
├── src/
│   ├── config.py          # All hyperparameters
│   ├── dataset.py         # Data loading & augmentation
│   ├── model.py           # EfficientNet model
│   ├── train.py           # Training script
│   ├── evaluate.py        # Evaluation & metrics
│   └── utils.py           # Helper functions
│
├── predict.py             # Single image prediction
├── requirements.txt       # Dependencies
└── README.md             # This file
```

## 💡 Tips for Better Performance

1. **Increase batch size** if you have more GPU memory
2. **Train longer** (50-100 epochs) for better convergence
3. **Use class weights** if you have imbalanced classes
4. **Try different models**: EfficientNet-B1, B2, or B3
5. **Tune learning rate**: Try 0.0001 or 0.0005

## 🔧 Customization

### Change Model Architecture

In `src/config.py`, modify:
```python
MODEL_NAME = "efficientnet_b1"  # or b2, b3, etc.
```

### Adjust Training Settings

In `src/config.py`, modify any hyperparameters:
```python
BATCH_SIZE = 64
LEARNING_RATE = 0.0005
NUM_EPOCHS = 50
```

### Add More Augmentation

In `src/dataset.py`, add transforms:
```python
transforms.RandomPerspective(distortion_scale=0.2),
transforms.RandomGrayscale(p=0.1),
```

## 📝 License

MIT License

## 🙏 Acknowledgments

- Dataset: [New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
- Model: EfficientNet by Google Research
- Framework: PyTorch & timm library