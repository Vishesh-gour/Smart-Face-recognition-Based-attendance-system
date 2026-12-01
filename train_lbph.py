\
import cv2
import os
from pathlib import Path
import numpy as np
import pickle

DATASET_DIR = Path("dataset")
MODEL_FILE = "model.yml"
LABELS_FILE = "labels.pickle"

def load_images_and_labels():
    images = []
    labels = []
    label_map = {}   # name -> id
    current_id = 0

    if not DATASET_DIR.exists():
        raise RuntimeError("dataset/ not found. Run collect_faces.py first.")

    for name in sorted(os.listdir(DATASET_DIR)):
        person_dir = DATASET_DIR / name
        if not person_dir.is_dir():
            continue
        if name not in label_map:
            label_map[name] = current_id
            current_id += 1

        for fname in sorted(os.listdir(person_dir)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            img_path = person_dir / fname
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            # Images are already face crops (200x200). Ensure size.
            img = cv2.resize(img, (200, 200))
            images.append(img)
            labels.append(label_map[name])

    return images, np.array(labels), label_map

def main():
    images, labels, label_map = load_images_and_labels()
    if len(images) == 0:
        raise RuntimeError("No training images found in dataset/.")

    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    recognizer.train(images, labels)
    recognizer.save(MODEL_FILE)

    with open(LABELS_FILE, "wb") as f:
        pickle.dump(label_map, f)

    print(f"Trained on {len(images)} images.")
    print(f"Saved model to {MODEL_FILE} and labels to {LABELS_FILE}.")

if __name__ == "__main__":
    main()
