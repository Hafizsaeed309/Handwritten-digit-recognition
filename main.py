
import os
import tempfile
import streamlit as st
import numpy as np

from PIL import Image
from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas
from src.multi_digit import preprocess_multiple_digits


# Page configuration
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)


# Load trained model
@st.cache_resource
def load_trained_model():
    return load_model("models/handwritten_digit_cnn.keras")


model = load_trained_model()


# Application title
st.title("🔢 Handwritten Digit Recognition")
st.write(
    "Draw handwritten numbers below and let AI recognize them!"
)

st.divider()


# Drawing Canvas
st.subheader("✍️ Draw Your Number")

st.write("Use your mouse to draw multiple digits below.")

canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 0)",
    stroke_width=15,
    stroke_color="#000000",
    background_color="#FFFFFF",
    height=250,
    width=500,
    drawing_mode="freedraw",
    key="digit_canvas",
    update_streamlit=True,
    return_image_data=True
)


# Clear Canvas
if st.button("Clear Canvas"):
    st.session_state["digit_canvas"] = None
    st.rerun()


# Predict Number
if st.button("Predict Number"):

    if canvas_result.image_data is not None:

        canvas_image = canvas_result.image_data

        if np.any(canvas_image[:, :, 3] > 0):

            temp_path = None

            try:
                # Convert canvas image
                image = Image.fromarray(
                    canvas_image.astype("uint8")
                ).convert("RGB")

                # Save temporary image
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".png"
                ) as temp_file:

                    temp_path = temp_file.name
                    image.save(temp_path)

                # Preprocess multiple digits
                processed_images = preprocess_multiple_digits(
                    temp_path
                )

                # CNN prediction
                predictions = model.predict(
                    processed_images,
                    verbose=0
                )

                predicted_digits = np.argmax(
                    predictions,
                    axis=1
                )

                confidences = np.max(
                    predictions,
                    axis=1
                ) * 100

                # Combine digits
                result = "".join(
                    str(digit) for digit in predicted_digits
                )

                # Display final result
                st.success(
                    f"Predicted Number: {result}"
                )

                # Individual digit results
                st.subheader("Individual Digit Results")

                for i, confidence in enumerate(confidences):

                    st.write(
                        f"Digit {i + 1}: "
                        f"{predicted_digits[i]} "
                        f"({confidence:.2f}% confidence)"
                    )

            except ValueError as error:
                st.error(str(error))

            except Exception as error:
                st.error(f"Prediction error: {error}")

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

        else:
            st.warning("Please draw a number first.")

    else:
        st.warning("Please draw a number first.")


# Confusion Matrix
st.subheader("📈 Confusion Matrix")

st.image(
    "outputs/confusion_matrix.png",
    caption="CNN Model Confusion Matrix",
    use_container_width=True
)


# Model Training Performance
st.subheader("📊 Model Training Performance")

col1, col2 = st.columns(2)

with col1:
    st.image(
        "outputs/accuracy.png",
        caption="Training and Validation Accuracy",
        use_container_width=True
    )

with col2:
    st.image(
        "outputs/loss.png",
        caption="Training and Validation Loss",
        use_container_width=True
    )


# Footer
st.divider()
st.caption("Powered by TensorFlow, CNN and Streamlit")
