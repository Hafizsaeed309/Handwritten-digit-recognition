
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from tensorflow.keras.models import load_model


def preprocess_custom_image(image_path):

    # Open image in grayscale
    image = Image.open(image_path).convert("L")

    # Remove tiny isolated noise
    image = image.filter(ImageFilter.MedianFilter(3))

    # Convert black writing into white digits
    image = ImageOps.invert(image)

    # Make the digit stand out
    image = image.point(lambda p: 255 if p > 100 else 0)

    # Slightly thicken thin handwriting
    image = image.filter(ImageFilter.MaxFilter(7))

    # Find digit boundaries
    bbox = image.getbbox()

    if bbox is None:
        raise ValueError("No digit found in image!")

    # Crop around the digit
    image = image.crop(bbox)

    # Resize while preserving proportions
    image.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # Create 28x28 black background
    canvas = Image.new("L", (28, 28), 0)

    # Center the digit
    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    canvas.paste(image, (x, y))

    # Normalize and reshape
    image_array = np.array(canvas).astype("float32") / 255.0

    return image_array.reshape(1, 28, 28, 1)


def predict_digit(image_path):

    model = load_model("models/handwritten_digit_cnn.keras")

    image_array = preprocess_custom_image(image_path)

    predictions = model.predict(image_array, verbose=0)

    predicted_digit = np.argmax(predictions)
    confidence = np.max(predictions) * 100

    print("Predicted Digit:", predicted_digit)
    print("Confidence:", round(confidence, 2), "%")


if __name__ == "__main__":
    predict_digit("dataset/ex_picture.png")
