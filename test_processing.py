from PIL import Image
from image_processing import preprocess_image

image = Image.open("sample_images/test.jpg")

processed_image = preprocess_image(image)

print("Image preprocessing successful!")
print("Image shape:", processed_image.shape)