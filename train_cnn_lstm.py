import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import TimeDistributed
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Dropout

DATA_PATH = "dataset/udacity/self_driving_car_dataset_jungle"

csv_path = os.path.join(
    DATA_PATH,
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

print("Dataset Loaded Successfully")

def preprocess_image(image):

    image = image[60:135, :, :]

    image = cv2.resize(image, (200, 66))

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = image / 255.0

    return image

SEQUENCE_LENGTH = 5

X_sequences = []

y_sequences = []

for i in range(SEQUENCE_LENGTH, 500):

    sequence = []

    for j in range(i-SEQUENCE_LENGTH, i):

        image_path = data.iloc[j]['center']

        image_path = image_path.strip()

        filename = os.path.basename(
            image_path
        )

        full_path = os.path.join(
            DATA_PATH,
            "IMG",
            filename
        )

        image = cv2.imread(full_path)

        if image is not None:

            image = preprocess_image(image)

            sequence.append(image)

    if len(sequence) == SEQUENCE_LENGTH:

        X_sequences.append(sequence)

        steering_angle = float(
            data.iloc[i]['steering']
        )

        y_sequences.append(
            steering_angle
        )

X_sequences = np.array(X_sequences)

y_sequences = np.array(y_sequences)

print("Sequence Shape:",
      X_sequences.shape)

print("Steering Shape:",
      y_sequences.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X_sequences,
    y_sequences,
    test_size=0.2,
    random_state=42
)

print("Training Samples:",
      len(X_train))

print("Testing Samples:",
      len(X_test))

model = Sequential()

model.add(
    TimeDistributed(
        Conv2D(
            24,
            (5,5),
            strides=(2,2),
            activation='relu'
        ),
        input_shape=(5,66,200,3)
    )
)

model.add(
    TimeDistributed(
        Conv2D(
            36,
            (5,5),
            strides=(2,2),
            activation='relu'
        )
    )
)

model.add(
    TimeDistributed(
        Conv2D(
            48,
            (5,5),
            strides=(2,2),
            activation='relu'
        )
    )
)

model.add(
    TimeDistributed(
        Flatten()
    )
)

model.add(
    LSTM(
        100,
        return_sequences=False
    )
)

model.add(Dense(50, activation='relu'))

model.add(Dropout(0.5))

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
    batch_size=16,
    verbose=1
)

model.save(
    "outputs/saved_models/cnn_lstm_model.h5"
)

print("CNN-LSTM Model Saved Successfully")

plt.plot(history.history['loss'])

plt.plot(history.history['val_loss'])

plt.title(
    "CNN-LSTM Training Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend([
    'Training Loss',
    'Validation Loss'
])

plt.show()