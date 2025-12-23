import os, shutil

src = r"C:/Users/Jayesh Machhi/Downloads/dogs-vs-cats/train/train"

cat_dst = r"C:\Users\Jayesh Machhi\OneDrive\Desktop\cat_dog_classifier_tf\data\cats_and_dogs\all\cats"
dog_dst = r"C:\Users\Jayesh Machhi\OneDrive\Desktop\cat_dog_classifier_tf\data\cats_and_dogs\all\dogs"

os.makedirs(cat_dst, exist_ok=True)
os.makedirs(dog_dst, exist_ok=True)

for file in os.listdir(src):
    if file.startswith("cat"):
        shutil.copy(os.path.join(src, file), cat_dst)
    elif file.startswith("dog"):
        shutil.copy(os.path.join(src, file), dog_dst)

print("Done moving images!")

cats = os.listdir(r"data/cats_and_dogs/all/cats")
dogs = os.listdir(r"data/cats_and_dogs/all/dogs")

print("Cats:", len(cats))
print("Dogs:", len(dogs))