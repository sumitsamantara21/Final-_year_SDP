from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import TimeDistributed
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Dropout

# CNN-LSTM MODEL
model = Sequential()

# CNN feature extraction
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

# LSTM layer
model.add(
    LSTM(
        100,
        return_sequences=False
    )
)

# Dense layers
model.add(Dense(50, activation='relu'))

model.add(Dropout(0.5))

model.add(Dense(10, activation='relu'))

# Output layer
model.add(Dense(1))

# Compile model
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# Show summary
print(model.summary())