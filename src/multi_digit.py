import numpy as np
from PIL import Image, ImageFilter


def preprocess_multiple_digits(image_path):
    # 1. Open image and convert to grayscale
    image = Image.open(image_path).convert("L")

    # 2. Remove small noise
    image = image.filter(ImageFilter.MedianFilter(size=3))

    # 3. Convert black handwriting into white pixels
    image = image.point(lambda pixel: 255 if pixel < 150 else 0)

    # 4. Convert image to NumPy array
    image_array = np.array(image) > 0

    # 5. Find columns containing digit pixels
    columns = np.where(image_array.any(axis=0))[0]

    if len(columns) == 0:
        raise ValueError("No digits found in the image.")

    # 6. Split digits using empty spaces between them
    groups = []
    start = previous = columns[0]

    for column in columns[1:]:
        if column - previous > 1:
            groups.append((start, previous + 1))
            start = column
        previous = column

    groups.append((start, previous + 1))

    digit_images = []

    # 7. Prepare each digit for the CNN
    for start, end in groups:
        digit = image_array[:, start:end]

        rows = np.where(digit.any(axis=1))[0]

        if len(rows) == 0:
            continue

        top = rows[0]
        bottom = rows[-1] + 1

        digit = digit[top:bottom, :]

        # Convert to image
        digit_image = Image.fromarray(
            (digit * 255).astype(np.uint8)
        )

        # Resize while preserving proportions
        digit_image.thumbnail((20, 20))

        # Place digit in the center of a 28x28 image
        canvas = Image.new("L", (28, 28), 0)

        x = (28 - digit_image.width) // 2
        y = (28 - digit_image.height) // 2

        canvas.paste(digit_image, (x, y))

        digit_images.append(np.array(canvas))

    if not digit_images:
        raise ValueError("Could not segment any digits.")

    # 8. Prepare batch for CNN
    digit_array = np.array(digit_images)
    digit_array = digit_array.astype("float32") / 255.0

    return digit_array.reshape(-1, 28, 28, 1)