from PIL import Image
import numpy as np

def preprocess_image(image, target_size=(224, 224)):
    # Resize image
    image = image.resize(target_size)

    # Convert to RGB
    image = image.convert("RGB")

    # Convert to numpy array
    image_array = np.array(image)

    # Normalize pixel values
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    return image_array