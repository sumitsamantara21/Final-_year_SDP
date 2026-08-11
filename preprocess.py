import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout

# Dataset path
DATA_PATH = "dataset/udacity/self_driving_car_dataset_jungle"

# CSV path
csv_path = os.path.join(DATA_PATH, "driving_log.csv")

# Load CSV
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

print("Dataset Loaded Successfully")
print("Total Samples:", len(data))


# PREPROCESSING FUNCTION
def preprocess_image(image):

    # Crop image
    image = image[60:135, :, :]

    # Resize image
    image = cv2.resize(image, (200, 66))

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Normalize pixels
    image = image / 255.0

    return image


# ARRAYS
images = []
steering_angles = []


# LOAD 500 IMAGES
for i in range(500):

    image_path = data.iloc[i]['center']

    image_path = image_path.strip()

    filename = os.path.basename(image_path)

    full_path = os.path.join(DATA_PATH, "IMG", filename)

    image = cv2.imread(full_path)

    if image is not None:

        image = preprocess_image(image)

        images.append(image)

        steering_angles.append(
            float(data.iloc[i]['steering'])
        )


# NUMPY ARRAYS
X = np.array(images)

y = np.array(steering_angles)

print("Images Shape:", X.shape)
print("Steering Shape:", y.shape)


# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# CNN MODEL
model = Sequential()

# Convolution Layers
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

# Flatten
model.add(Flatten())

# Dense Layers
model.add(Dense(100, activation='relu'))

model.add(Dropout(0.5))

model.add(Dense(50, activation='relu'))

model.add(Dense(10, activation='relu'))

# Output Layer
model.add(Dense(1))


# COMPILE MODEL
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

print(model.summary())


# TRAIN MODEL
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=5,
    batch_size=32,
    verbose=1
)


# SAVE MODEL
model.save("outputs/saved_models/cnn_model.h5")

print("Model Saved Successfully")


# PLOT LOSS GRAPH
plt.plot(history.history['loss'])

plt.plot(history.history['val_loss'])

plt.title("Training and Validation Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend(['Training Loss', 'Validation Loss'])

plt.show()