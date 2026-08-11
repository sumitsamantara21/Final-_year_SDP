import os
import cv2
import numpy as np
import pandas as pd

# Dataset path
DATA_PATH = "dataset/udacity/self_driving_car_dataset_jungle"

# CSV path
csv_path = os.path.join(
    DATA_PATH,
    "driving_log.csv"
)

# Load dataset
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


# PREPROCESSING FUNCTION
def preprocess_image(image):

    # Crop image
    image = image[60:135, :, :]

    # Resize image
    image = cv2.resize(image, (200, 66))

    # Convert BGR to RGB
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # Normalize pixels
    image = image / 255.0

    return image


# PARAMETERS
SEQUENCE_LENGTH = 5

# ARRAYS
X_sequences = []

y_sequences = []


# GENERATE SEQUENCES
for i in range(SEQUENCE_LENGTH, 500):

    sequence = []

    # Create sequence of frames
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

    # Ensure sequence length correct
    if len(sequence) == SEQUENCE_LENGTH:

        X_sequences.append(sequence)

        steering_angle = float(
            data.iloc[i]['steering']
        )

        y_sequences.append(
            steering_angle
        )


# NUMPY ARRAYS
X_sequences = np.array(X_sequences)

y_sequences = np.array(y_sequences)

print("Sequence Shape:",
      X_sequences.shape)

print("Steering Shape:",
      y_sequences.shape)