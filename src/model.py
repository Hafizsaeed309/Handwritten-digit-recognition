
import tensorflow as tf
from tensorflow.keras import layers, models


def build_cnn_model():

    model = models.Sequential([

        # Input layer
        layers.Input(shape=(28, 28, 1)),

        # First Convolutional Block
        layers.Conv2D(
            32,
            kernel_size=(3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D(pool_size=(2, 2)),

        # Second Convolutional Block
        layers.Conv2D(
            64,
            kernel_size=(3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D(pool_size=(2, 2)),

        # Convert feature maps into a vector
        layers.Flatten(),

        # Fully Connected Layer
        layers.Dense(128, activation="relu"),

        # Prevent overfitting
        layers.Dropout(0.5),

        # Output layer: 10 digits (0-9)
        layers.Dense(10, activation="softmax")
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    cnn_model = build_cnn_model()

    cnn_model.summary()
