
import tensorflow as tf
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load trained model
model = tf.keras.models.load_model("model/model.keras")

# Test dataset
test_dir = Path("my_dataset/processed_dataset/test")

# Correct class mapping from class_names.json
# Class 0 = Abnormal
# Class 1 = Normal
class_names = ["Abnormal", "Normal"]

y_true = []
y_pred = []

print("Model loaded successfully!")
print("Starting evaluation...")

# Process test images
for class_index, class_name in enumerate(class_names):

    folder = test_dir / class_name

    for image_path in folder.glob("*.jpg"):

        image = tf.keras.utils.load_img(
            image_path,
            target_size=(224, 224)
        )

        image_array = tf.keras.utils.img_to_array(image)
        image_array = np.expand_dims(image_array, axis=0)

        prediction = model.predict(image_array, verbose=0)

        predicted_class = int(np.argmax(prediction[0]))

        y_true.append(class_index)
        y_pred.append(predicted_class)

# Evaluation results
print("\nTOTAL TEST IMAGES:", len(y_true))

print("\nACCURACY:")
print(f"{accuracy_score(y_true, y_pred) * 100:.2f}%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=class_names,
    zero_division=0
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
))

print("\nMODEL EVALUATION COMPLETED!")
