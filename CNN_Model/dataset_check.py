
import os

dataset_path = r"C:\Users\Shreya\Downloads\miniproject\dataset_ortho_extracted\224\224"

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)

    if os.path.isdir(folder_path):
        images = [
            f for f in os.listdir(folder_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(folder, ":", len(images), "images")
