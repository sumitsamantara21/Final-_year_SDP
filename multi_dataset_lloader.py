import os
import cv2
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from imgaug import augmenters as iaa

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout

UDACITY_PATH = "dataset/udacity/self_driving_car_dataset_jungle"

KITTI_PATH = "dataset/KITTI/data_object_image_2/training/image_2"

BDD_PATH = "dataset/BDD100k/bdd100k/bdd100k/images/100k/train"

augmentor = iaa.Sequential([

    iaa.Fliplr(0.5),

    iaa.Affine(
        rotate=(-10, 10),
        shear=(-5, 5),
        scale=(0.9, 1.1)
    ),

    iaa.Multiply((0.7, 1.3)),

    iaa.LinearContrast((0.8, 1.2)),

    iaa.GaussianBlur(sigma=(0, 1.0))

])

def preprocess_image(image):

    image = image[60:135, :, :]

    image = cv2.resize(
        image,
        (200, 66)
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = image.astype(np.float32) / 255.0

    return image

def augment_image(image):

    image_uint8 = (image * 255).astype(np.uint8)

    augmented = augmentor(image=image_uint8)

    augmented = augmented.astype(np.float32) / 255.0

    return augmented

images = []

steering_angles = []

visualization_data = []

print("Loading Udacity Dataset...")

csv_path = os.path.join(
    UDACITY_PATH,
    "driving_log.csv"
)

data = pd.read_csv(
    csv_path,
    names=[
        'center',
        'left',
        'right',
        'steering',
        'throttle',
        'brake',
        'speed'
    ]
)

for i in range(1000):

    image_path = data.iloc[i]['center']

    image_path = image_path.strip()

    filename = os.path.basename(
        image_path
    )

    full_path = os.path.join(
        UDACITY_PATH,
        "IMG",
        filename
    )

    image = cv2.imread(full_path)

    if image is not None:

        original_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        processed_image = preprocess_image(
            image
        )

        augmented_image = augment_image(
            processed_image
        )

        images.append(processed_image)

        steering_angles.append(
            float(data.iloc[i]['steering'])
        )

        images.append(augmented_image)

        steering_angles.append(
            float(data.iloc[i]['steering'])
        )

        visualization_data.append({

            "original": original_image,

            "preprocessed_before_aug":
                processed_image,

            "augmented":
                augmented_image
        })

print("Udacity Samples Loaded")

print("Loading KITTI Dataset...")

kitti_images = os.listdir(
    KITTI_PATH
)

random.shuffle(kitti_images)

for file in kitti_images[:500]:

    full_path = os.path.join(
        KITTI_PATH,
        file
    )

    image = cv2.imread(full_path)

    if image is not None:

        original_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        processed_image = preprocess_image(
            image
        )

        augmented_image = augment_image(
            processed_image
        )

        images.append(processed_image)

        steering_angles.append(0.0)

        images.append(augmented_image)

        steering_angles.append(0.0)

        visualization_data.append({

            "original": original_image,

            "preprocessed_before_aug":
                processed_image,

            "augmented":
                augmented_image
        })

print("KITTI Samples Loaded")

print("Loading BDD100K Dataset...")

bdd_images = os.listdir(
    BDD_PATH
)

random.shuffle(bdd_images)

for file in bdd_images[:500]:

    full_path = os.path.join(
        BDD_PATH,
        file
    )

    image = cv2.imread(full_path)

    if image is not None:

        original_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        processed_image = preprocess_image(
            image
        )

        augmented_image = augment_image(
            processed_image
        )

        images.append(processed_image)

        steering_angles.append(0.0)

        images.append(augmented_image)

        steering_angles.append(0.0)

        visualization_data.append({

            "original": original_image,

            "preprocessed_before_aug":
                processed_image,

            "augmented":
                augmented_image
        })

print("BDD100K Samples Loaded")

X = np.array(images)

y = np.array(steering_angles)

print("Final Dataset Shape:",
      X.shape)

print("Final Steering Shape:",
      y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Samples:",
      len(X_train))

print("Testing Samples:",
      len(X_test))

model = Sequential()

model.add(
    Conv2D(
        24,
        (5,5),
        strides=(2,2),
        activation='relu',
        input_shape=(66,200,3)
    )
)

model.add(
    Conv2D(
        36,
        (5,5),
        strides=(2,2),
        activation='relu'
    )
)

model.add(
    Conv2D(
        48,
        (5,5),
        strides=(2,2),
        activation='relu'
    )
)

model.add(
    Conv2D(
        64,
        (3,3),
        activation='relu'
    )
)

model.add(
    Conv2D(
        64,
        (3,3),
        activation='relu'
    )
)

model.add(Flatten())

model.add(Dense(100, activation='relu'))

model.add(Dropout(0.5))

model.add(Dense(50, activation='relu'))

model.add(Dense(10, activation='relu'))

model.add(Dense(1))

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

print(model.summary())

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=5,
    batch_size=32,
    verbose=1
)

model.save(
    "outputs/saved_models/cnn_model.h5"
)

print("Model Saved Successfully")

if len(visualization_data) > 0:

    index = random.randint(
        0,
        len(visualization_data) - 1
    )

    sample = visualization_data[index]

    original = sample["original"]

    processed = sample["preprocessed_before_aug"]

    augmented = sample["augmented"]

    processed_display = (
        processed * 255
    ).astype(np.uint8)

    augmented_display = (
        augmented * 255
    ).astype(np.uint8)

    plt.figure(figsize=(18,6))

    plt.subplot(1,4,1)

    plt.imshow(original)

    plt.title(
        "Before Preprocessing"
    )

    plt.axis('off')

    plt.subplot(1,4,2)

    plt.imshow(processed_display)

    plt.title(
        "After Preprocessing"
    )

    plt.axis('off')

    plt.subplot(1,4,3)

    plt.imshow(processed_display)

    plt.title(
        "Before Augmentation"
    )

    plt.axis('off')

    plt.subplot(1,4,4)

    plt.imshow(augmented_display)

    plt.title(
        "After Augmentation"
    )

    plt.axis('off')

    plt.tight_layout()

    plt.show()

plt.figure(figsize=(10,5))

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.title(
    "Training and Validation Loss Graph"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plt.show()