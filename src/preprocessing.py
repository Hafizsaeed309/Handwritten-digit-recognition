
import numpy as np


def preprocess_data(x_train, x_test):

    # Normalize pixel values between 0 and 1
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Add channel dimension (28, 28) -> (28, 28, 1)
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    print("Preprocessing completed!")

    print("Training shape:", x_train.shape)
    print("Testing shape:", x_test.shape)

    print("Minimum pixel value:", x_train.min())
    print("Maximum pixel value:", x_train.max())

    return x_train, x_test


if __name__ == "__main__":

    from data_loader import load_mnist_data

    x_train, y_train, x_test, y_test = load_mnist_data()

    x_train, x_test = preprocess_data(x_train, x_test)
