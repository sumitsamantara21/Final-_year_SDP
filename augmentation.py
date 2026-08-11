import os
import cv2
import random
import pandas as pd
import matplotlib.pyplot as plt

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


# Select random image
index = random.randint(0, len(data)-1)

image_path = data.iloc[index]['center']

image_path = image_path.strip()

filename = os.path.basename(image_path)

full_path = os.path.join(
    DATA_PATH,
    "IMG",
    filename
)

# Read image
image = cv2.imread(full_path)

# Convert BGR to RGB
image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)


# AUGMENTATION FUNCTIONS

# Horizontal flip
flipped_image = cv2.flip(image, 1)

# Brightness adjustment
hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

hsv[:,:,2] = hsv[:,:,2] * 0.5

brightness_image = cv2.cvtColor(
    hsv,
    cv2.COLOR_HSV2RGB
)

# Display images
fig, axes = plt.subplots(1,3, figsize=(15,5))

axes[0].imshow(image)
axes[0].set_title("Original")

axes[1].imshow(flipped_image)
axes[1].set_title("Flipped")

axes[2].imshow(brightness_image)
axes[2].set_title("Brightness Adjusted")

for ax in axes:
    ax.axis('off')

plt.show()