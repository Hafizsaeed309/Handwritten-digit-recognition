
# Handwritten Digit Recognition System

## 1. Project Overview
This project uses Deep Learning and Convolutional Neural Networks (CNN) to recognize handwritten digits from 0 to 9.

Users can upload an image through a Streamlit web application, and the trained model predicts the digit.

## 2. Technologies Used
- Python
- TensorFlow and Keras
- CNN (Convolutional Neural Network)
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Pillow

## 3. Dataset
The project uses the MNIST dataset:
- 60,000 training images
- 10,000 testing images
- 10 classes (digits 0–9)
- Image size: 28 × 28 pixels

## 4. Model Architecture
- Convolutional Layer (32 filters)
- Max Pooling Layer
- Convolutional Layer (64 filters)
- Max Pooling Layer
- Flatten Layer
- Dense Layer (128 neurons)
- Dropout Layer (0.5)
- Output Layer (10 neurons, Softmax)

## 5. Model Performance
- Test Accuracy: 98.99%
- Test Loss: 0.0253
- Training Epochs: 5

## 6. Project Features
- Handwritten digit image upload
- Image preprocessing
- CNN-based digit prediction
- Prediction confidence score
- Probability scores for all ten digits
- Confusion matrix
- Classification report
- Training accuracy and loss graphs
- Streamlit web interface

## 7. How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run main.py
```

## 8. Project Structure

- dataset/: Sample handwritten images
- models/: Trained CNN model
- outputs/: Evaluation and training graphs
- src/: Source code
- main.py: Streamlit application
- requirements.txt: Project dependencies

## 9. Conclusion
The project demonstrates how CNN-based deep learning can recognize handwritten digits with high accuracy through an interactive web application.
