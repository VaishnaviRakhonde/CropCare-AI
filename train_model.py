
"""Train CropCare AI using MobileNetV2 and PlantVillage dataset."""

import os
import tensorflow as tf

# 1. Configuration
DATA_DIR = "dataset"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "crop_disease_model.keras")

IMG_SIZE = (224, 224)
BATCH = 16
SEED = 123
EPOCHS = 12

os.makedirs(MODEL_DIR, exist_ok=True)

# 2. Load dataset
print("Loading PlantVillage dataset...")

if not os.path.isdir(DATA_DIR):
    raise FileNotFoundError(
        f"Dataset folder not found: {DATA_DIR}"
    )

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH,
    label_mode="int"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH,
    label_mode="int",
    shuffle=False
)

class_names = train_ds.class_names

print("Total classes:", len(class_names))

if len(class_names) != 38:
    raise ValueError(
        f"Expected 38 classes, found {len(class_names)}"
    )

with open(
    os.path.join(MODEL_DIR, "class_names.txt"),
    "w",
    encoding="utf-8"
) as f:
    f.write("\n".join(class_names))

# 3. Optimize dataset
train_ds = train_ds.shuffle(
    500,
    seed=SEED
).prefetch(1)

val_ds = val_ds.prefetch(1)

# 4. Data augmentation
augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.1)
])

# 5. Load MobileNetV2
print("Loading MobileNetV2...")

base = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet"
)

base.trainable = False

# 6. Build model
inputs = tf.keras.Input(shape=IMG_SIZE + (3,))

x = augment(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.25)(x)

outputs = tf.keras.layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

# 7. Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 8. Callbacks
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=0.00001,
        verbose=1
    )
]

# 9. Train
print("\nStarting CropCare AI training...\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# 10. Save best model
if not os.path.exists(MODEL_PATH):
    raise RuntimeError("Training did not save a model.")

print("\nTraining completed!")
print("Model saved at:", MODEL_PATH)
print("Total classes:", len(class_names))
print("CropCare AI model is ready!")
