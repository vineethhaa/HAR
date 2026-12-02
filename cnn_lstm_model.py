import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, TimeDistributed, 
                                    LSTM, Dense, Flatten, Dropout, 
                                    BatchNormalization)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import (ModelCheckpoint, EarlyStopping, 
                                       ReduceLROnPlateau)

# Load the preprocessed data
video_data = np.load('video_data.npy')
labels = np.load('labels.npy')

# Parameters
SEQUENCE_LENGTH = 20  # Number of frames per video sequence
FRAME_HEIGHT = 64
FRAME_WIDTH = 64
CHANNELS = 1

# Reshape data into sequences
num_frames = video_data.shape[0]
num_sequences = num_frames // SEQUENCE_LENGTH

# Truncate to make complete sequences
truncated_length = num_sequences * SEQUENCE_LENGTH
X = video_data[:truncated_length]
y = labels[:truncated_length]

# Reshape into sequences (samples, timesteps, height, width, channels)
X_sequences = X.reshape(num_sequences, SEQUENCE_LENGTH, FRAME_HEIGHT, FRAME_WIDTH, CHANNELS)
y_sequences = y[::SEQUENCE_LENGTH]  # Take one label per sequence

# Convert labels to categorical
y_categorical = to_categorical(y_sequences)

# Split data
X_train, X_temp, y_train, y_temp = train_test_split(
    X_sequences, y_categorical, test_size=0.3, stratify=y_sequences, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

# CNN-LSTM Model Architecture
def create_cnn_lstm_model(input_shape, num_classes):
    model = Sequential([
        # First Conv Block
        TimeDistributed(Conv2D(32, (3, 3), activation='relu', padding='same'), 
                       input_shape=input_shape),
        TimeDistributed(BatchNormalization()),
        TimeDistributed(Conv2D(32, (3, 3), activation='relu', padding='same')),
        TimeDistributed(BatchNormalization()),
        TimeDistributed(MaxPooling2D((2, 2))),
        TimeDistributed(Dropout(0.25)),
        
        # Second Conv Block
        TimeDistributed(Conv2D(64, (3, 3), activation='relu', padding='same')),
        TimeDistributed(BatchNormalization()),
        TimeDistributed(Conv2D(64, (3, 3), activation='relu', padding='same')),
        TimeDistributed(BatchNormalization()),
        TimeDistributed(MaxPooling2D((2, 2))),
        TimeDistributed(Dropout(0.25)),
        
        # Third Conv Block
        TimeDistributed(Conv2D(128, (3, 3), activation='relu', padding='same')),
        TimeDistributed(BatchNormalization()),
        TimeDistributed(Conv2D(128, (3, 3), activation='relu', padding='same')),
        TimeDistributed(BatchNormalization()),
        TimeDistributed(MaxPooling2D((2, 2))),
        TimeDistributed(Dropout(0.25)),
        
        # Flatten before LSTM
        TimeDistributed(Flatten()),
        
        # LSTM layers
        LSTM(128, return_sequences=True),
        Dropout(0.5),
        LSTM(64),
        Dropout(0.5),
        
        # Output layer
        Dense(num_classes, activation='softmax')
    ])
    return model

# Create and compile model
num_classes = y_categorical.shape[1]
input_shape = (SEQUENCE_LENGTH, FRAME_HEIGHT, FRAME_WIDTH, CHANNELS)
model = create_cnn_lstm_model(input_shape, num_classes)

optimizer = Adam(learning_rate=0.0001)
model.compile(optimizer=optimizer,
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# Callbacks - Using .keras extension for newer Keras versions
callbacks = [
    ModelCheckpoint('best_cnn_lstm_model.keras',
                  monitor='val_accuracy',
                  save_best_only=True,
                  mode='max',
                  verbose=1),
    EarlyStopping(monitor='val_accuracy',
                 patience=10,
                 restore_best_weights=True,
                 verbose=1),
    ReduceLROnPlateau(monitor='val_loss',
                     factor=0.2,
                     patience=5,
                     min_lr=1e-6,
                     verbose=1)
]

# Train the model
history = model.fit(X_train, y_train,
                   batch_size=8,
                   epochs=50,
                   validation_data=(X_val, y_val),
                   callbacks=callbacks,
                   verbose=1)

# Evaluate
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f'\nTest accuracy: {test_acc:.4f}')

# Save model using .keras extension
model.save('human_action_recognition_cnn_lstm.keras')
print("Model saved successfully.")