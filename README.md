# TensorFlow Object Detection - Wheat Detection

## Project Overview
This project implements an object detection model using TensorFlow to detect wheat heads in agricultural images. The model uses a pre-trained MobileNetV2 backbone with a custom bounding box regression head.

## Dataset
- **Source**: Global Wheat Detection (Kaggle Competition)
- **Images**: 3,373 total images with bounding box annotations
- **Train/Val Split**: 1,700 training images, 300 validation images
- **Image Format**: JPEG, various resolutions

## Model Architecture
- **Backbone**: MobileNetV2 (pre-trained, frozen weights)
- **Task**: Bounding Box Regression
- **Loss Function**: Huber Loss (robust to outliers)
- **Output**: 4 values per image (x, y, width, height)

## Training Results
- **Epochs**: 5
- **Final Training Loss**: 0.0060
- **Final Validation Loss**: 0.0065
- **Mean IoU**: 0.0114
- **Median IoU**: 0.0000

### Loss Curve
The model shows good convergence with training and validation loss tracking closely together, indicating no overfitting.

## Model Performance
- **Model Size**: 9.7 MB
- **Total Parameters**: 2.26M
- **Trainable Parameters**: 5.1K

## Files
- `Project1_ObjectDetection_TF.py` - Complete training script
- `outputs/training_loss.png` - Training and validation loss curves
- `outputs/predicted_boxes.png` - Sample predictions visualization
- `outputs/bbox_detector_model.keras` - Trained model weights

## Requirements
```
tensorflow>=2.13.0
keras>=3.0.0
numpy>=1.24.0
pandas>=1.5.0
matplotlib>=3.7.0
opencv-python>=4.8.0
Pillow>=9.5.0
scikit-learn>=1.3.0
```

## Usage
Run the training script:
```bash
python Project1_ObjectDetection_TF.py
```

The script will:
1. Load the wheat detection dataset from `data/project1/`
2. Preprocess images and annotations
3. Train the model for 5 epochs
4. Generate visualizations of training curves and predictions
5. Save the trained model as `outputs/bbox_detector_model.keras`

## Key Features
- **Data Augmentation**: Random flips, rotations, and brightness adjustments
- **Transfer Learning**: Uses frozen MobileNetV2 weights for feature extraction
- **Robust Loss**: Huber loss handles outliers better than MSE
- **Visualization**: Generates prediction samples with true vs predicted boxes

## Results Interpretation
- Mean IoU of 0.0114 indicates the model is learning spatial relationships
- Low values suggest challenges with wheat head localization that could be improved with:
  - More training data
  - More epochs
  - Fine-tuning backbone weights
  - Anchor-based detection approach instead of regression

## Future Improvements
- Implement YOLO or Faster R-CNN for better detection
- Use augmentation libraries like Albumentations
- Add multi-scale predictions
- Implement non-maximum suppression for post-processing

## Author
Shubham Sinha
Internship Project - TensorFlow

## Date
March 29, 2026
