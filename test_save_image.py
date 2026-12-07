import numpy as np
from PIL import Image

from explainability.gradcam import create_gradcam_overlay
from explainability.explainability import save_gradcam_image

# Load sample image
image = Image.open(
    "sample_images/test.jpg"
).convert("RGB")

# Create a temporary heatmap for testing
heatmap = np.random.rand(224, 224).astype(np.float32)

# Generate overlay
overlay = create_gradcam_overlay(
    image,
    heatmap
)

# Save the overlay
save_gradcam_image(
    overlay,
    "outputs/test_gradcam.jpg"
)

print("Testing completed successfully!")