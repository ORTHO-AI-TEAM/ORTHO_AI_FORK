import tensorflow as tf
import numpy as np

MODEL_PATH = "orthopedic_mobilenetv2_final.keras"

def load_trained_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

def predict_image(model, image_array):
    predictions = model.predict(image_array)
    predicted_class = np.argmax(predictions[0])
    confidence = float(np.max(predictions[0]))

    return predicted_class, confidence, predictions