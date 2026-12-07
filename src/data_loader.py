
import tensorflow as tf
import matplotlib.pyplot as plt


def load_mnist_data():
    """
    Load MNIST handwritten digit dataset.
    """

    # Load training and testing data
    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.mnist.load_data()
    )

    print("Dataset loaded successfully!")

    print("Training images:", x_train.shape)
    print("Training labels:", y_train.shape)
    print("Testing images:", x_test.shape)
    print("Testing labels:", y_test.shape)

    return x_train, y_train, x_test, y_test


def display_samples(images, labels):
    """
    Display sample handwritten digit images.
    """

    plt.figure(figsize=(10, 5))

    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(images[i], cmap="gray")
        plt.title(f"Label: {labels[i]}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    x_train, y_train, x_test, y_test = load_mnist_data()

    display_samples(x_train, y_train)
