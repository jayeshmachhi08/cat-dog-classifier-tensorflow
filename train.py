# Import Libraries
import os
import tensorflow as tf
import matplotlib.pyplot as plt

# Dataset Paths
BASE_DIR = "data/cats_and_dogs"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR   = os.path.join(BASE_DIR, "val")
TEST_DIR  = os.path.join(BASE_DIR, "test")

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# Hyperparameters
IMG_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 6
FINE_TUNE_EPOCHS = 2

TRAIN_LIMIT = 20
VAL_LIMIT = 10
TEST_LIMIT = 10

# Data Augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])

# Dataset Loader
def load_dataset(path, augment=False, limit = None):
    ds = tf.keras.preprocessing.image_dataset_from_directory(
        path,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=True
    )

    if limit is not None:
        ds = ds.take(limit)

    if augment:
        ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y))

    return ds.prefetch(tf.data.AUTOTUNE)

train_ds = load_dataset(TRAIN_DIR, augment=True,  limit=TRAIN_LIMIT)
val_ds   = load_dataset(VAL_DIR,   limit=VAL_LIMIT)
test_ds  = load_dataset(TEST_DIR,  limit=TEST_LIMIT)

print(" Dataset loaded")

# Base Model
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160,160,3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

# Final Model
model = tf.keras.Sequential([
    tf.keras.Input(shape=(160, 160, 3)),
    tf.keras.layers.Rescaling(1./255),
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(
        "models/best_cats_dogs_model.keras",
        save_best_only=True
    )
]

# Train Top Layers
print("\n🚀 Training classifier...")
history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Fine-Tuning
print("\n Fine-tuning...")
base_model.trainable = True

for layer in base_model.layers[:120]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=callbacks
)

# Save Model
model.save("models/cat_dog_final_model.keras")
print("\n Final model saved")

# Evaluate
loss, acc = model.evaluate(test_ds)
print(f"\n Test Accuracy: {acc:.2f}")


# Plot Training & Validation Accuracy and Loss
acc = history1.history["accuracy"] + history2.history["accuracy"]
val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]
loss = history1.history["loss"] + history2.history["loss"]
val_loss = history1.history["val_loss"] + history2.history["val_loss"]

plt.figure()
plt.plot(acc, label="Train Accuracy")
plt.plot(val_acc, label="Val Accuracy")
plt.legend()
plt.title("Accuracy")
plt.savefig("plots/accuracy.png")
plt.close()

print("\n Training complete, plots saved")

plt.figure()
plt.plot(loss, label="Train Loss")
plt.plot(val_loss, label="Val Loss")
plt.legend()
plt.title("Model Loss")
plt.savefig("plots/loss.png")
plt.close()

print("\nPlots saved in 'plots/' folder")
