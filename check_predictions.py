import json
import numpy as np
import pandas as pd
import tensorflow as tf

IMG_SIZE = (224, 224)

# Load model and class names
model = tf.keras.models.load_model("model_stratified.keras")

with open("class_names.json", "r") as f:
    class_names = json.load(f)

# Read validation data
df = pd.read_csv("validation.csv")

print("\nCLASS NAMES:", class_names)
print("\nVALIDATION LABEL COUNTS:")
print(df["label"].value_counts())

print("\nPREDICTION PROBABILITIES:")
for _, row in df.groupby("label").head(2).iterrows():
    image = tf.io.read_file(row["filepath"])
    image = tf.image.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.expand_dims(image, axis=0)

    probabilities = model.predict(image, verbose=0)[0]
    predicted_index = np.argmax(probabilities)

    print("\nActual:", row["label"])
    print("Predicted:", class_names[predicted_index])
    print("Probabilities:")
    for name, probability in zip(class_names, probabilities):
        print(f"  {name}: {probability:.4f}")