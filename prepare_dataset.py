import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_PATH = "my_dataset/ortho/ImagesOriginalSize"

classes = ["NormalFinal", "ScolFinal", "SpondFinal"]

train_records = []
val_records = []

for class_name in classes:

    folder = os.path.join(DATASET_PATH, class_name)

    images = [
        os.path.abspath(os.path.join(folder, f))
        for f in os.listdir(folder)
        if f.lower().endswith(
            (".jpg", ".jpeg", ".png")
        )
    ]

    train, val = train_test_split(
        images,
        test_size=0.2,
        random_state=42
    )

    train_records.extend(
        [{"filepath": path, "label": class_name}
         for path in train]
    )

    val_records.extend(
        [{"filepath": path, "label": class_name}
         for path in val]
    )

# Save both splits
pd.DataFrame(train_records).to_csv(
    "train.csv", index=False
)

pd.DataFrame(val_records).to_csv(
    "validation.csv", index=False
)

print("DATASET SPLIT SAVED SUCCESSFULLY!")

print("Training images:", len(train_records))
print("Validation images:", len(val_records))

print("\nCreated files:")
print("train.csv")
print("validation.csv")