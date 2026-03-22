# Medical Image Classification - Chest X-Ray

## Project Overview
This project implements a **medical image classification model** to detect pneumonia from chest X-ray images using **Deep Learning** and **Transfer Learning (VGG16)**.

## Dataset
- Source: [Chest X-Ray Pneumonia Dataset](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)
- Training images: 5,863
- Testing images: 624
- Classes: `NORMAL`, `PNEUMONIA`
- Handled **class imbalance** using `class_weights`.

## Technologies & Libraries
- Python 3
- TensorFlow & Keras
- NumPy
- Matplotlib
- Scikit-learn
- Kaggle API

## Key Steps
1. **Data Loading & Preprocessing**  
   - Rescaled pixel values (0-1)
   - Applied **data augmentation** (rotation, zoom, flip)
2. **Model Building**  
   - Pretrained **VGG16** as feature extractor
   - Added **Flatten + Dense + Dropout layers**
3. **Training**  
   - Used **categorical_crossentropy loss** & **Adam optimizer**
   - Trained with **class_weights** to handle imbalance
   - Monitored **accuracy & loss**
4. **Evaluation & Visualization**  
   - Plotted training/validation accuracy and loss
5. **Model Saving**  
   - Saved as `medical_cnn_model.h5` for future inference

## How to Run
1. Clone the repo:
   ```bash
   git clone https://github.com/YourUsername/YourRepoName.git
Open in Google Colab

Install dependencies:

!pip install kaggle tensorflow matplotlib scikit-learn
Upload Kaggle API key (kaggle.json)
Run all cells to train & save the model
Results
Model achieved high accuracy on validation set
Plots generated for accuracy & loss to monitor performance
Future Work
Fine-tune deeper layers of VGG16
Experiment with other architectures like ResNet or EfficientNet
Deploy as web app for real-time X-ray classification
