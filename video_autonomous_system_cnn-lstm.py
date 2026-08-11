import cv2
import numpy as np

from tensorflow.keras.models import load_model

model = load_model(
    "outputs/saved_models/best_cnn_lstm_model.h5",
    compile=False
)

print("CNN-LSTM Model Loaded Successfully")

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

cap = cv2.VideoCapture(
    "videos/test_drive_2.mp4"
)

if not cap.isOpened():

    print("Error: Video not found")

    exit()

sequence_length = 5

frame_sequence = []

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(
        frame,
        (640,480)
    )

    display_frame = frame.copy()

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    blur = cv2.GaussianBlur(
        gray,
        (5,5),
        0
    )

    edges = cv2.Canny(
        blur,
        50,
        150
    )

    height = edges.shape[0]

    polygons = np.array([
        [
            (0,height),
            (640,height),
            (400,250),
            (240,250)
        ]
    ])

    mask = np.zeros_like(edges)

    cv2.fillPoly(
        mask,
        polygons,
        255
    )

    cropped_edges = cv2.bitwise_and(
        edges,
        mask
    )

    lines = cv2.HoughLinesP(
        cropped_edges,
        2,
        np.pi/180,
        100,
        np.array([]),
        minLineLength=40,
        maxLineGap=5
    )

    if lines is not None:

        for line in lines:

            x1,y1,x2,y2 = line[0]

            cv2.line(
                display_frame,
                (x1,y1),
                (x2,y2),
                (0,255,0),
                5
            )

    processed = preprocess_image(frame)

    frame_sequence.append(processed)

    if len(frame_sequence) > sequence_length:

        frame_sequence.pop(0)

    if len(frame_sequence) < sequence_length:

        cv2.imshow(
            "CNN-LSTM Autonomous Video System",
            display_frame
        )

        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

        continue

    sequence_input = np.expand_dims(
        frame_sequence,
        axis=0
    )

    prediction = model.predict(
        sequence_input,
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

    cv2.putText(
        display_frame,
        "CNN-LSTM Autonomous Driving Active",
        (20,100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,0,0),
        2
    )

    cv2.imshow(
        "CNN-LSTM Autonomous Video System",
        display_frame
    )

    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()

cv2.destroyAllWindows()