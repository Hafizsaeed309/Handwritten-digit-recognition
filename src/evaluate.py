
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

from data_loader import load_mnist_data
from preprocessing import preprocess_data
from tensorflow.keras.models import load_model


def evaluate_model():

    # Load dataset
    x_train, y_train, x_test, y_test = load_mnist_data()

    # Preprocess images
    x_train, x_test = preprocess_data(x_train, x_test)

    # Load trained model
    model = load_model("models/handwritten_digit_cnn.keras")

    # Evaluate model
    test_loss, test_accuracy = model.evaluate(
        x_test, y_test, verbose=1
    )

    print("\nTest Accuracy:", round(test_accuracy * 100, 2), "%")
    print("Test Loss:", round(test_loss, 4))

    # Generate predictions
    predictions = model.predict(x_test, verbose=1)

    predicted_labels = predictions.argmax(axis=1)

    # Classification report
    print("\nClassification Report:\n")

    print(classification_report(
        y_test,
        predicted_labels,
        digits=4
    ))

    # Confusion matrix
    cm = confusion_matrix(y_test, predicted_labels)

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("MNIST Confusion Matrix")
    plt.xlabel("Predicted Digit")
    plt.ylabel("Actual Digit")

    plt.tight_layout()

# Save confusion matrix
import os
os.makedirs("outputs", exist_ok=True)

plt.savefig("outputs/confusion_matrix.png")

print("Confusion Matrix saved successfully!")

plt.show()


if __name__ == "__main__":
    evaluate_model()
