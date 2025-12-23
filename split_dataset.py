import os
import shutil
from sklearn.model_selection import train_test_split

BASE_DIR = r"data/cats_and_dogs/all"
OUTPUT_DIR = r"data/cats_and_dogs"
CATEGORIES = ["cats", "dogs"]

for split in ["train", "val", "test"]:
    for cat in CATEGORIES:
        os.makedirs(os.path.join(OUTPUT_DIR, split, cat), exist_ok=True)

def move(images, category, split):
    for img in images:
        shutil.copy(
            os.path.join(BASE_DIR, category, img),
            os.path.join(OUTPUT_DIR, split, category, img)
        )

for category in CATEGORIES:
    images = os.listdir(os.path.join(BASE_DIR, category))

    train, temp = train_test_split(images, test_size=0.3, random_state=42)
    val, test   = train_test_split(temp, test_size=0.5, random_state=42)

    move(train, category, "train")
    move(val, category, "val")
    move(test, category, "test")

    print(f"{category.upper()} → Train:{len(train)}  Val:{len(val)}  Test:{len(test)}")

print("\n Dataset split completed (70/15/15)")
