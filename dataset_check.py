import os

dataset_path = r"D:\orthopaedic_project\my_dataset\ortho"

extensions = (".jpg", ".jpeg", ".png")

print("DATASET CHECK STARTED")

total_images = 0

for root, dirs, files in os.walk(dataset_path):
    images = [
        f for f in files
        if f.lower().endswith(extensions)
    ]

    if images:
        print("\nFolder:", root)
        print("Images:", len(images))
        total_images += len(images)

print("\n----------------------")
print("TOTAL IMAGES:", total_images)
print("DATASET CHECK COMPLETED")