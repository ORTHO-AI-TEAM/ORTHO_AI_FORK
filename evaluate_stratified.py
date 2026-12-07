import tensorflow as tf
import numpy as np
import pandas as pd
import json

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# Load stratified model
model = tf.keras.models.load_model(
    "model_stratified.keras"
)

# Load class names
with open("class_names.json", "r") as f:
    class_names = json.load(f)

# Load validation CSV
df = pd.read_csv("validation.csv")

class_to_index = {
    name: i for i, name in enumerate(class_names)
}

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image, label

labels = np.array([
    class_to_index[x] for x in df["label"]
])

dataset = tf.data.Dataset.from_tensor_slices(
    (df["filepath"].values, labels)
)

dataset = (
    dataset
    .map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# Evaluate
y_true = []
y_pred = []

for images, actual in dataset:
    predictions = model.predict(images, verbose=0)

    y_true.extend(actual.numpy())
    y_pred.extend(np.argmax(predictions, axis=1))

print("\nVALIDATION IMAGES:", len(y_true))

print("\nACCURACY:")
print(accuracy_score(y_true, y_pred))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(
    y_true,
    y_pred,
    labels=range(len(class_names))
))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_true,
    y_pred,
    labels=range(len(class_names)),
    target_names=class_names,
    zero_division=0
))

print("\nSTRATIFIED EVALUATION COMPLETED!")