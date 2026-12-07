import tensorflow as tf

model = tf.keras.models.load_model("model.keras")

print("\nMODEL SUMMARY:")
model.summary()

print("\nMODEL LAYERS:")
for layer in model.layers:
    print(layer.name, type(layer).__name__)

print("\nMODEL CHECK COMPLETED!")