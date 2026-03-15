from datasets import load_dataset
import os
import cv2
import numpy as np

save_path = "dataset"
os.makedirs(save_path, exist_ok=True)

print("Loading dataset...")
dataset = load_dataset("Hemg/Indian_sign_language_dataset")

print("Saving images...")

for i, item in enumerate(dataset["train"]):

    label = item["label"]
    img = item["image"]  # PIL image

    # Convert PIL → RGB
    img = img.convert("RGB")

    # Convert to numpy
    img = np.array(img)

    # Convert RGB → BGR for OpenCV
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    label_folder = os.path.join(save_path, str(label))
    os.makedirs(label_folder, exist_ok=True)

    cv2.imwrite(os.path.join(label_folder, f"{i}.jpg"), img)

    if i % 2000 == 0:
        print(f"{i} images processed")

print("✅ Dataset prepared successfully.")