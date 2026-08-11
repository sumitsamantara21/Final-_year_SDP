import cv2
import numpy as np

from tensorflow.keras.models import load_model

model = load_model(
    "outputs/saved_models/cnn_model.h5",
    compile=False
)

print("Model Loaded Successfully")

def preprocess_image(image):

    image = image[60:135, :, :]

    image = cv2.resize(
        image,
        (200,66)
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = image / 255.0

    return image

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Error: Webcam not detected")

    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(
        frame,
        (640,480)
    )

    display_frame = frame.copy()

    processed = preprocess_image(frame)

    processed = np.expand_dims(
        processed,
        axis=0
    )

    prediction = model.predict(
        processed,
        verbose=0
    )

    steering_angle = float(
        prediction[0][0]
    )

    cv2.putText(
        display_frame,
        f"Steering: {steering_angle:.4f}",
        (20,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    center_x = 320
    center_y = 380

    radius = 100

    end_x = int(
        center_x + radius * np.sin(steering_angle * 3)
    )

    end_y = int(
        center_y - radius * np.cos(steering_angle * 3)
    )

    cv2.circle(
        display_frame,
        (center_x, center_y),
        radius,
        (255,255,255),
        3
    )

    cv2.line(
        display_frame,
        (center_x, center_y),
        (end_x, end_y),
        (0,0,255),
        5
    )

    cv2.putText(
        display_frame,
        "AI Steering Control",
        (20,100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,0,0),
        2
    )

    cv2.imshow(
        "Steering Visualization",
        display_frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()

cv2.destroyAllWindows()