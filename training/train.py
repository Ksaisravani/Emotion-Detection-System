import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import os
import json

# Paths
train_dir = 'dataset/train'
val_dir = 'dataset/val'

model_save_path = '../backend/model/emotion_model.h5'
labels_json_path = '../backend/model/class_labels.json'

# Parameters
img_size = 48
batch_size = 64
num_classes = 6
epochs = 30

# Data generators
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_size, img_size),
    color_mode='grayscale',
    batch_size=batch_size,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(img_size, img_size),
    color_mode='grayscale',
    batch_size=batch_size,
    class_mode='categorical'
)
# Build class index mapping
class_indices = train_generator.class_indices

# Invert dictionary
idx_to_class = {v: k for k, v in class_indices.items()}
emotion_labels = [idx_to_class[i] for i in range(len(class_indices))]

# Save labels
os.makedirs(os.path.dirname(labels_json_path), exist_ok=True)

with open(labels_json_path, 'w') as f:
    json.dump(emotion_labels, f)

print("Class labels saved:", emotion_labels)

# CNN Model
model = Sequential([
    Conv2D(64, (3,3), activation='relu',
           input_shape=(img_size, img_size, 1)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),

    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),

    Conv2D(256, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),

    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),

    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
# Ensure model folder exists
os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

# Callbacks
callbacks = [
    EarlyStopping(
        patience=10,
        restore_best_weights=True
    ),

    ModelCheckpoint(
        model_save_path,
        save_best_only=True
    ),

    ReduceLROnPlateau(
        factor=0.5,
        patience=5
    )
]

# Train model
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=epochs,
    callbacks=callbacks,
    verbose=1
)

# Save final model
model.save("backend/model/emotion_model.h5")
print("Model saved successfully!")