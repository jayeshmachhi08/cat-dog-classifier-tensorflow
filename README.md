# Cat vs Dog Image Classifier (TensorFlow)

This is a deep learning project that classifies images of **cats** and **dogs** using **TensorFlow** and **MobileNetV2**.  
This project uses **transfer learning** and is trained on the popular *Dogs vs Cats* dataset.

---

## Features

- Binary image classification (Cat/Dog)  
- Transfer Learning with MobileNetV2  
- Data augmentation for better generalization  
- Train / Validation / Test dataset split  
- Model fine-tuning  
- Prediction on custom images  
- Clean & beginner-friendly project structure  

---

## Project Structure

cat-dog-classifier-tensorflow/
│
├── move_dataset.py # Separates cat & dog images
├── split_dataset.py # Train / Val / Test split
├── train.py # Model training & evaluation
├── predict.py # Predict custom images
├── requirements.txt # Project dependencies
├── .gitignore
└── README.md

---

## Ignored Directories

The following directories are generated during runtime and are intentionally excluded from version control:

- `data/`    → Dataset files  
- `models/`  → Trained model files  
- `plots/`   → Training accuracy & loss plots  

---

## Installation

Follow these steps to set up the project locally:

1. **Clone the repository**
```bash
git clone https://github.com/jayeshmachhi08/cat-dog-classifier-tensorflow.git
cd cat-dog-classifier-tensorflow
```

2. **Install project dependencies**

pip install -r requirements.txt


## Usage
```bash
# Train the model
python train.py

# Predict on a custom image
python predict.py
```
## Results
Test Accuracy: 97%
Test Loss: 0.0606
Accuracy & Loss plots are saved in the plots/ folder



