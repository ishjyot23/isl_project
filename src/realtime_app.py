import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

# ==========================
# SETTINGS
# ==========================

MODEL_PATH = r"D:\capstone\isl_project\isl_model.h5"
CLASSES_PATH = r"D:\capstone\isl_project\src\gesture_classes.npy"

SEQUENCE_LENGTH = 30
PRED_THRESHOLD = 0.7   # confidence threshold

# ==========================
# LOAD MODEL
# ==========================

model = tf.keras.models.load_model(MODEL_PATH)
classes = np.load(CLASSES_PATH)

# ==========================
# MEDIAPIPE HANDS
# ==========================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5
)

# ==========================
# KEYPOINT EXTRACTION
# ==========================

def extract_keypoints(results):

    keypoints = np.zeros(126)

    if results.multi_hand_landmarks:

        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):

            if i >= 2:
                break

            landmarks = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]
            )

            # wrist = landmark 0
            wrist = landmarks[0]

            # convert to relative coordinates
            landmarks = landmarks - wrist

            # normalize scale (optional but helpful)
            max_val = np.max(np.abs(landmarks))
            if max_val > 0:
                landmarks = landmarks / max_val

            hand_array = landmarks.flatten()

            keypoints[i*63:(i+1)*63] = hand_array

    return keypoints



# ==========================
# REALTIME LOOP
# ==========================

sequence = []
prediction = "..."

cap = cv2.VideoCapture(0)

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(image)

    keypoints = extract_keypoints(results)

    sequence.append(keypoints)

    sequence = sequence[-SEQUENCE_LENGTH:]

    # Draw hand landmarks
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # Predict when sequence is ready
    if len(sequence) == SEQUENCE_LENGTH:

        input_data = np.expand_dims(sequence, axis=0)

        res = model.predict(input_data, verbose=0)[0]

        confidence = np.max(res)
        class_index = np.argmax(res)

        if confidence > PRED_THRESHOLD:
            prediction = classes[class_index]

    # Display prediction
    cv2.rectangle(frame, (0,0), (640,60), (0,0,0), -1)

    cv2.putText(
        frame,
        f"{prediction}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0,255,0),
        2,
        cv2.LINE_AA
    )

    cv2.imshow("ISL Gesture Recognition", frame)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

