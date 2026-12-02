import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

# Load the trained model
model = tf.keras.models.load_model('cnn_lstm_model.h5')

# Initialize MediaPipe
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

def process_frame(frame):
    # Use MediaPipe for pose detection and preprocessing frame for CNN-LSTM
    results = pose.process(frame)
    # Process results as needed (e.g., extract key points)

    return processed_frame  # Return the processed frame for prediction

if __name__ == "__main__":
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        processed_frame = process_frame(frame)
        # Prepare the frame for prediction (reshape and scale as needed)

        prediction = model.predict(np.expand_dims(processed_frame, axis=0))  # Add batch dimension
        action_class = np.argmax(prediction)

        cv2.putText(frame, f'Action: {action_class}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Action Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
s