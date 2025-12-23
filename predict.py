import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import os

MODEL_PATH = "models/cat_dog_final_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

IMG_PATH = r"C:/Users/Jayesh Machhi/Downloads/kitu.jpg"
print("Image path:", os.path.abspath(IMG_PATH))

img = image.load_img(IMG_PATH, target_size=(160,160))
img = image.img_to_array(img)
img = np.expand_dims(img, axis=0)

prediction = model.predict(img)[0][0]
print("Raw output:", prediction)

if prediction > 0.5:
    print("Prediction: DOG")
else:
    print("Prediction: CAT")
