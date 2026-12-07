import numpy as np
from PIL import Image
from explainability.gradcam import create_gradcam_overlay

image = Image.open("sample_images/test.jpg").convert("RGB")

# Temporary random heatmap for testing only
heatmap = np.random.rand(224, 224)

overlay = create_gradcam_overlay(image, heatmap)

Image.fromarray(overlay).save("outputs/test_gradcam.jpg")

print("Grad-CAM overlay saved successfully!")