import tensorflow as tf
import numpy as np
import pandas as pd
import json

from sklearn.utils.class_weight import compute_class_weight

# 1. SETTINGS
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 20

# 2. LOAD SAVED DATASET SPLITS
train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("validation.csv")

class_names = sorted(train_df["label"].unique())

class_to_index = {
    name: index for index, name in enumerate(class_names)
}

train_labels = np.array([
    class_to_index[label] for label in train_df["label"]
])

val_labels = np.array([
    class_to_index[label] for label in val_df["label"]
])

print("CLASSES:", class_names)
print("TRAINING IMAGES:", len(train_df))
print("VALIDATION IMAGES:", len(val_df))

# 3. CLASS WEIGHTS
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(class_names)),
    y=train_labels
)

class_weights = {
    i: float(weight) for i, weight in enumerate(weights)
}

print("CLASS WEIGHTS:", class_weights)

# 4. IMAGE LOADING
def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMG_SIZE)

    image = tf.keras.applications.mobilenet_v2.preprocess_input(
        image
    )

    return image, label

# 5. CREATE TRAINING DATASET
train_ds = tf.data.Dataset.from_tensor_slices(
    (train_df["filepath"].values, train_labels)
)

train_ds = (
    train_ds
    .shuffle(len(train_df), seed=42)
    .map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# 6. CREATE VALIDATION DATASET
val_ds = tf.data.Dataset.from_tensor_slices(
    (val_df["filepath"].values, val_labels)
)

val_ds = (
    val_ds
    .map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# 7. LOAD MOBILENETV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# 8. BUILD MODEL
inputs = tf.keras.Input(shape=(224, 224, 3))

x = base_model(inputs, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.4)(x)

outputs = tf.keras.layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

# 9. COMPILE MODEL
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 10. CALLBACKS
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )
]

# 11. TRAIN MODEL
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)
print("\nTRAINING HISTORY")

for i in range(len(history.history["loss"])):
    print(
        f"Epoch {i+1}: "
        f"Training Accuracy = {history.history['accuracy'][i]:.4f}, "
        f"Validation Accuracy = {history.history['val_accuracy'][i]:.4f}, "
        f"Training Loss = {history.history['loss'][i]:.4f}, "
        f"Validation Loss = {history.history['val_loss'][i]:.4f}"
    )

# 12. SAVE MODEL
model.save("model_stratified.keras")

with open("class_names.json", "w") as f:
    json.dump(class_names, f)

print("\nSTRATIFIED TRAINING COMPLETED!")
print("Saved: model_stratified.keras")
print("Saved: class_names.json")