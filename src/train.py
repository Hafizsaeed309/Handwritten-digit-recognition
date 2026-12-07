
import os
import tensorflow as tf
import matplotlib.pyplot as plt

from data_loader import load_mnist_data
from preprocessing import preprocess_data
from model import build_cnn_model


def train_model():

    # Load dataset
    x_train, y_train, x_test, y_test = load_mnist_data()

    # Preprocess images
    x_train, x_test = preprocess_data(x_train, x_test)

    # Build CNN model
    model = build_cnn_model()

    # Train model
    history = model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=64,
        validation_split=0.1
    )

    # Create outputs folder
    os.makedirs("outputs", exist_ok=True)

    # Plot training accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig("outputs/accuracy.png")
    plt.close()

    # Plot training loss
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig("outputs/loss.png")
    plt.close()

    print("Training graphs saved successfully!")

    # Save trained model
    os.makedirs("models", exist_ok=True)
    model.save("models/handwritten_digit_cnn.keras")

    print("Model trained and saved successfully!")

    return history


if __name__ == "__main__":
    train_model()
