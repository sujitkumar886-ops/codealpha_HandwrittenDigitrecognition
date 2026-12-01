# Handwritten Digit Recognition (MNIST + CNN)

A Convolutional Neural Network (CNN) built with TensorFlow/Keras that recognizes handwritten digits (0-9) from the MNIST dataset.

## Features
- Loads and normalizes the MNIST dataset (60,000 train / 10,000 test images)
- CNN model with two convolution + max-pooling blocks, dropout and a softmax output layer
- Evaluation with a classification report and confusion matrix
- Saves training curves, confusion matrix and sample predictions as images
- Saves the trained model as `mnist_cnn_model.keras`

## Model Architecture
| Layer | Details |
|-------|---------|
| Input | 28 x 28 x 1 grayscale image |
| Conv2D | 32 filters, 3x3, ReLU |
| MaxPooling2D | 2x2 |
| Conv2D | 64 filters, 3x3, ReLU |
| MaxPooling2D | 2x2 |
| Flatten | - |
| Dropout | 0.5 |
| Dense | 128 units, ReLU |
| Dense (output) | 10 units, Softmax |

Optimizer: Adam

## Project Structure
```
Handwritten_digit_recognition/
├── digit_recognition.py     # Training + evaluation script
├── mnist_cnn_model.keras    # Saved trained model
├── accuracy_curve.png       # Training vs validation accuracy
├── confusion_matrix.png     # Confusion matrix on test data
├── sample_predictions.png   # Sample test predictions
├── requirements.txt         # Dependencies
└── README.md
```

## Installation
```bash
# 1. Create and activate a virtual environment (Windows)
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install numpy matplotlib seaborn scikit-learn tensorflow
```

## Usage
```bash
python digit_recognition.py
```
The script trains the model, prints the classification report, and saves the model and result images in the project folder.

## Results
- Test accuracy: **XX.XX%** (replace with your result after training)

Add your `accuracy_curve.png`, `confusion_matrix.png` and `sample_predictions.png` here:

![Accuracy Curve](accuracy_curve.png)
![Confusion Matrix](confusion_matrix.png)
![Sample Predictions](sample_predictions.png)

## Tech Stack
Python, TensorFlow/Keras, NumPy, Matplotlib, Seaborn, scikit-learn

## Future Improvements
- Add a small GUI/web app to draw and predict digits
- Try data augmentation and deeper architectures
- Deploy with Streamlit or Flask

## Author
sujitkumar - [GitHub](https://github.com/your-username)
