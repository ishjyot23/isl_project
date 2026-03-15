import os
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

# SETTINGS
DATASET_PATH = "D:\capstone\isl_project\isl_videos"
OUTPUT_PATH = "D:\capstone\isl_project\processed_data"
SEQUENCE_LENGTH = 30

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5
)

os.makedirs(OUTPUT_PATH, exist_ok=True)

def extract_keypoints(results):
    keypoints = np.zeros(126)  # 21*3*2 hands

    if results.multi_hand_landmarks:
        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
            if i >= 2:
                break
            hand_array = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]
            ).flatten()
            keypoints[i*63:(i+1)*63] = hand_array

    return keypoints


def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames < SEQUENCE_LENGTH:
        cap.release()
        return None

    frame_indices = np.linspace(
        0, total_frames - 1, SEQUENCE_LENGTH, dtype=int
    )

    sequence = []
    frame_count = 0
    current_index = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count == frame_indices[current_index]:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            current_index += 1

            if current_index >= len(frame_indices):
                break

        frame_count += 1

    cap.release()

    if len(sequence) == SEQUENCE_LENGTH:
        return np.array(sequence)

    return None


print("Processing videos...")

for category in os.listdir(DATASET_PATH):
    category_path = os.path.join(DATASET_PATH, category)

    if not os.path.isdir(category_path):
        continue

    for word in os.listdir(category_path):
        word_path = os.path.join(category_path, word)

        if not os.path.isdir(word_path):
            continue

        save_word_path = os.path.join(OUTPUT_PATH, word)
        os.makedirs(save_word_path, exist_ok=True)

        video_files = [
            f for f in os.listdir(word_path)
            if f.endswith(".mp4")
        ]

        for idx, video_file in enumerate(tqdm(video_files)):
            video_path = os.path.join(word_path, video_file)

            sequence = process_video(video_path)

            if sequence is not None:
                np.save(
                    os.path.join(save_word_path, f"{idx}.npy"),
                    sequence
                )

print("✅ All videos processed.")