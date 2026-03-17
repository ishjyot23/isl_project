import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import json

# Load model
model = tf.keras.models.load_model("alphabet_model.h5")

# Load labels
with open("labels.json") as f:
    labels = json.load(f)

# MediaPipe hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            h, w, c = frame.shape

            x_list = []
            y_list = []

            for lm in hand_landmarks.landmark:
                x_list.append(int(lm.x * w))
                y_list.append(int(lm.y * h))

            x_min, x_max = min(x_list), max(x_list)
            y_min, y_max = min(y_list), max(y_list)

            # add padding
            pad = 20
            x_min = max(0, x_min-pad)
            y_min = max(0, y_min-pad)
            x_max = min(w, x_max+pad)
            y_max = min(h, y_max+pad)

            hand_img = frame[y_min:y_max, x_min:x_max]

            if hand_img.size != 0:

                img = cv2.resize(hand_img,(160, 160))
                img = img/255.0
                img = np.expand_dims(img,axis=0)

                pred = model.predict(img,verbose=0)

                index = np.argmax(pred)
                label = labels[index]
                conf = pred[0][index]

                text = f"{label} {conf*100:.1f}%"

                cv2.rectangle(frame,(x_min,y_min),(x_max,y_max),(0,255,0),2)
                cv2.putText(frame,text,(x_min,y_min-10),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("ISL Alphabet Detection",frame)

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()