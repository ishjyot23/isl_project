from datasets import load_dataset
import os
from tqdm import tqdm
import shutil

# Load without decoding video feature
dataset = load_dataset(
    "sunilsarolkar/isl-test-data",
    split="test"
)

# Disable video decoding
dataset = dataset.cast_column("video", dataset.features["video"])

SAVE_DIR = "isl_videos"
os.makedirs(SAVE_DIR, exist_ok=True)

print("Saving to:", os.path.abspath(SAVE_DIR))
print("Copying videos...")

for sample in tqdm(dataset):
    label = sample["label"]
    
    # Get original cached file path
    video_path = sample["video"]["path"]

    class_dir = os.path.join(SAVE_DIR, label)
    os.makedirs(class_dir, exist_ok=True)

    file_count = len(os.listdir(class_dir))
    new_path = os.path.join(class_dir, f"{file_count}.mp4")

    shutil.copy(video_path, new_path)

print("✅ Done.")