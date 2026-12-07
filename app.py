
import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf

from explainability.gradcam import (
    create_gradcam_overlay,
    generate_gradcam
)

# Class mapping from class_names.json
class_names = ["Abnormal", "Normal"]


# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model/model.keras")


# Image preprocessing
def preprocess_image(image):
    image = image.resize((224, 224))
    image_array = np.array(image).astype("float32")
    image_array = np.expand_dims(image_array, axis=0)
    return image_array


# Page configuration
st.set_page_config(
    page_title="Orthopaedic Image Analysis",
    page_icon="🦴",
    layout="wide"
)

# Application title
st.title("🦴 Orthopaedic Image Analysis")

st.write(
    "AI-assisted X-ray image classification "
    "with Grad-CAM explainability."
)

st.info(
    "This application is an academic project prototype "
    "and is not intended for clinical diagnosis."
)

# Load model
try:
    model = load_model()
    st.success("Trained MobileNetV2 model loaded successfully!")

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# Upload X-ray image
uploaded_file = st.file_uploader(
    "Upload an X-ray image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Uploaded X-ray")
        st.image(image, caption="Original X-ray", width="stretch")

        if st.button("Process Image"):

            # Preprocessing
            processed_image = preprocess_image(image)

            st.success("Image preprocessing successful!")

            # Prediction
            predictions = model.predict(
                processed_image,
                verbose=0
            )

            predicted_class = int(np.argmax(predictions[0]))

            confidence = (
                float(predictions[0][predicted_class]) * 100
            )

            st.subheader("Prediction")

            st.write(
                "**Predicted Class:**",
                class_names[predicted_class]
            )

            st.write(
                f"**Confidence:** {confidence:.2f}%"
            )

            st.write("**Class Probabilities:**")

            st.write({
                class_names[i]: f"{float(predictions[0][i]) * 100:.2f}%"
                for i in range(2)
            })

            # Grad-CAM
            st.subheader("Grad-CAM Explainability")

            heatmap = generate_gradcam(
                model,
                processed_image,
                pred_index=predicted_class
            )

            overlay = create_gradcam_overlay(
                image,
                heatmap
            )

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    image,
                    caption="Original X-ray",
                    width="stretch"
                )

            with col2:
                st.image(
                    overlay,
                    caption="Grad-CAM Heatmap Overlay",
                    width="stretch"
                )

            st.success(
                "Prediction and Grad-CAM generated successfully!"
            )

    except Exception as e:
        st.error(f"Processing error: {e}")
