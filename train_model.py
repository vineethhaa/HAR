import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from data_preprocessing import load_and_preprocess_videos
from cnn_lstm_model import build_cnn_lstm_model

if __name__ == "__main__":
    data_path = "data"  # Path to your dataset
    video_data, labels = load_and_preprocess_videos(data_path)

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(video_data, labels, test_size=0.2, random_state=42)

    y_train = to_categorical(y_train, num_classes=51)  # Update to match number of classes
    y_test = to_categorical(y_test, num_classes=51)

    input_shape = (32, 64, 64, 1)
    model = build_cnn_lstm_model(input_shape)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=20, batch_size=8)
    model.evaluate(X_test, y_test)
    model.save('cnn_lstm_model.h5')  # Save the trained model
