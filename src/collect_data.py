import os
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

# =============================
# SETTINGS
# =============================

DATASET_PATH = r"D:\capstone\isl_project\isl_videos_short"
OUTPUT_PATH = r"D:\capstone\isl_project\processed_data"

SEQUENCE_LENGTH = 30
STRIDE = 10   # overlap window to generate more samples

os.makedirs(OUTPUT_PATH, exist_ok=True)

# =============================
# MEDIAPIPE SETUP
# =============================

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5
)

# =============================
# KEYPOINT EXTRACTION
# =============================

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



# =============================
# VIDEO PROCESSING
# =============================

def process_video(video_path):

    cap = cv2.VideoCapture(video_path)

    frames = []

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(frame_rgb)

        keypoints = extract_keypoints(results)

        frames.append(keypoints)

    cap.release()

    frames = np.array(frames)

    sequences = []

    if len(frames) < SEQUENCE_LENGTH:
        return sequences

    for start in range(0, len(frames) - SEQUENCE_LENGTH, STRIDE):

        seq = frames[start:start + SEQUENCE_LENGTH]

        sequences.append(seq)

    return sequences


# =============================
# MAIN LOOP
# =============================

print("Processing videos...\n")

for gesture in os.listdir(DATASET_PATH):

    gesture_path = os.path.join(DATASET_PATH, gesture)

    if not os.path.isdir(gesture_path):
        continue

    save_path = os.path.join(OUTPUT_PATH, gesture)
    os.makedirs(save_path, exist_ok=True)

    video_files = [
        f for f in os.listdir(gesture_path)
        if f.lower().endswith((".mp4", ".mov", ".avi"))
    ]

    sample_count = 0

    for video_file in tqdm(video_files):

        video_path = os.path.join(gesture_path, video_file)

        sequences = process_video(video_path)

        for seq in sequences:

            np.save(
                os.path.join(save_path, f"{sample_count}.npy"),
                seq
            )

            sample_count += 1


print("\n✅ All videos processed successfully.")
