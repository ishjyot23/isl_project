import cv2
import numpy as np
import tensorflow as tf
import json

# Load model
model = tf.keras.models.load_model("alphabet_model.h5")

# Load labels
with open("labels.json","r") as f:
    labels = json.load(f)

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    # Draw box where hand should be placed
    cv2.rectangle(frame,(200,100),(450,350),(0,255,0),2)

    roi = frame[100:350,200:450]

    img = cv2.resize(roi,(224,224))
    img = img/255.0
    img = np.expand_dims(img,axis=0)

    pred = model.predict(img, verbose=0)

    class_index = np.argmax(pred)
    label = labels[class_index]
    confidence = pred[0][class_index]

    text = f"{label} ({confidence*100:.1f}%)"

    cv2.putText(frame,text,(200,80),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    cv2.imshow("ISL Alphabet Recognition",frame)

    if cv2.waitKey(1)==27:  # press ESC
        break

cap.release()
cv2.destroyAllWindows()