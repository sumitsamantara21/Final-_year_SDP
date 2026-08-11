import socketio
import eventlet
import eventlet.wsgi
import numpy as np
from flask import Flask
from tensorflow.keras.models import load_model
import base64
from io import BytesIO
from PIL import Image
import cv2
from collections import deque

sio = socketio.Server()

app = Flask(__name__)

model = load_model(
    r"C:\Users\79869\OneDrive\Desktop\final year SDP\AutonomousVehicleControlSystem\outputs\saved_models\best_cnn_lstm_model.h5",
    compile=False
)

model.compile(
    optimizer='adam',
    loss='mse'
)

print("Best CNN-LSTM Model Loaded Successfully")

speed_limit = 25

SEQUENCE_LENGTH = 5

image_sequence = deque(maxlen=SEQUENCE_LENGTH)

def preprocess_image(image):

    image = image[60:135, :, :]

    image = cv2.resize(
        image,
        (200, 66)
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2YUV
    )

    image = cv2.GaussianBlur(
        image,
        (3, 3),
        0
    )

    image = image / 255.0

    return image

def send_control(
    steering_angle,
    throttle
):

    sio.emit(
        'steer',
        data={
            'steering_angle': str(steering_angle),
            'throttle': str(throttle)
        }
    )

@sio.on('connect')
def connect(sid, environ):

    print("Connected To Udacity Simulator")

    send_control(
        0,
        0.3
    )

@sio.on('telemetry')
def telemetry(sid, data):

    if data:

        speed = float(data['speed'])

        image = Image.open(
            BytesIO(
                base64.b64decode(
                    data['image']
                )
            )
        )

        image = np.asarray(image)

        processed_image = preprocess_image(image)

        image_sequence.append(processed_image)

        if len(image_sequence) < SEQUENCE_LENGTH:

            send_control(
                0,
                0.3
            )

            return

        sequence_array = np.array(image_sequence)

        sequence_array = np.expand_dims(
            sequence_array,
            axis=0
        )

        steering_angle = float(
            model.predict(
                sequence_array,
                verbose=0
            )[0][0]
        )

        steering_angle = max(
            -0.35,
            min(0.35, steering_angle)
        )

        steering_angle = steering_angle * 0.35

        if abs(steering_angle) > 0.15:

            throttle = 0.12

        else:

            throttle = 0.10

        print(
            f"Steering: {steering_angle:.4f} | "
            f"Throttle: {throttle:.4f} | "
            f"Speed: {speed:.2f}"
        )

        send_control(
            steering_angle,
            throttle
        )

    else:

        sio.emit(
            'manual',
            data={}
        )

if __name__ == '__main__':

    app = socketio.WSGIApp(
        sio,
        app
    )

    eventlet.wsgi.server(
        eventlet.listen(('', 4567)),
        app
    )