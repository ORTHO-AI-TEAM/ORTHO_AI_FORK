
import os
import random
import shutil

source_path = r"C:\Users\Shreya\Downloads\miniproject\dataset_ortho_extracted\224\224"

output_path = r"C:\Users\Shreya\Downloads\miniproject\CNN_Model\processed_dataset"

random.seed(42)

# Remove previous output if it exists
if os.path.exists(output_path):
    shutil.rmtree(output_path)

classes = {
    "Normal": ["Normal"],
    "Abnormal": ["Scol", "Spond"]
}

for split in ["train", "validation", "test"]:
    for label in classes:
        os.makedirs(os.path.join(output_path, split, label), exist_ok=True)

for label, folders in classes.items():

    images = []

    for folder in folders:
        folder_path = os.path.join(source_path, folder)

        for filename in os.listdir(folder_path):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                images.append(os.path.join(folder_path, filename))

    random.shuffle(images)

    total = len(images)
    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)

    splits = {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, files in splits.items():
        for index, file in enumerate(files):
            extension = os.path.splitext(file)[1]
            new_name = f"{label}_{index}{extension}"

            destination = os.path.join(
                output_path, split, label, new_name
            )

            shutil.copy2(file, destination)

    print(f"{label}: {total} images processed")

print("\nDataset splitting completed!")

for split in ["train", "validation", "test"]:
    print(f"\n{split.upper()}")

    for label in classes:
        folder = os.path.join(output_path, split, label)
        print(label, ":", len(os.listdir(folder)))
