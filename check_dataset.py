import os

dataset_path = "my_dataset"

print("DATASET LOCATION:", os.path.abspath(dataset_path))

if not os.path.exists(dataset_path):
    print("Dataset folder not found!")
else:
    print("\nDATASET FOLDERS:")

    for root, dirs, files in os.walk(dataset_path):
        level = root.replace(dataset_path, "").count(os.sep)

        if level <= 3:
            indent = "    " * level
            print(indent + os.path.basename(root) + "/")

    print("\nDATASET STRUCTURE CHECK COMPLETED!")
    import os

DATASET_PATH = "my_dataset/ortho/ImagesOriginalSize"

for class_name in sorted(os.listdir(DATASET_PATH)):
    folder = os.path.join(DATASET_PATH, class_name)

    if os.path.isdir(folder):
        images = [
            f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(class_name, ":", len(images))

print("\nDATASET CHECK COMPLETED!")