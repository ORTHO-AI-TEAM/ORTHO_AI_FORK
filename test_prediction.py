import tensorflow as tf
import numpy as np
import json
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("model.keras")

# Load class names
with open("class_names.json", "r") as f:
    classes = json.load(f)

# Select test X-ray
image_path = "sample_images/test.jpg"

img = Image.open(image_path).convert("RGB")
img = img.resize((224, 224))

# MobileNetV2 preprocessing
img_array = np.array(img, dtype=np.float32)
img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)

predicted_index = np.argmax(prediction[0])
predicted_class = classes[predicted_index]
confidence = prediction[0][predicted_index] * 100

print("Prediction:", predicted_class)
print("Confidence:", round(float(confidence), 2), "%")

print("\nAll class probabilities:")
for name, score in zip(classes, prediction[0]):
    print(name, ":", round(float(score) * 100, 2), "%")