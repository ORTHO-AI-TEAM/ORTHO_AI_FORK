import os

dataset_path = os.path.join(
    "my_dataset",
    "ortho",
    "ImagesOriginalSize"
)

classes = ["NormalFinal", "ScolFinal", "SpondFinal"]

print("\nORTHOPAEDIC DATASET IMAGE COUNTS\n")

total = 0

for class_name in classes:

    folder = os.path.join(dataset_path, class_name)

    if os.path.exists(folder):

        images = [
            f for f in os.listdir(folder)
            if f.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp")
            )
        ]

        count = len(images)
        total += count

        print(f"{class_name}: {count} images")

    else:
        print(f"{class_name}: FOLDER NOT FOUND")

print("\nTOTAL IMAGES:", total)