\
import cv2
import numpy as np
import pickle
from datetime import datetime
import pandas as pd
import os

MODEL_FILE = "model.yml"
LABELS_FILE = "labels.pickle"
ATTENDANCE_FILE = "attendance.csv"

def load_model_and_labels():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    if not os.path.exists(MODEL_FILE):
        raise RuntimeError("model.yml not found. Run train_lbph.py first.")
    recognizer.read(MODEL_FILE)

    if not os.path.exists(LABELS_FILE):
        raise RuntimeError("labels.pickle not found. Run train_lbph.py first.")
    with open(LABELS_FILE, "rb") as f:
        label_map = pickle.load(f)
    # reverse map id->name
    id_to_name = {v: k for k, v in label_map.items()}
    return recognizer, id_to_name

def ensure_attendance_file():
    if not os.path.exists(ATTENDANCE_FILE):
        df = pd.DataFrame(columns=["Date", "Time", "Name"])
        df.to_csv(ATTENDANCE_FILE, index=False)

def mark_attendance(name):
    ensure_attendance_file()
    df = pd.read_csv(ATTENDANCE_FILE)
    today = datetime.now().strftime("%Y-%m-%d")
    if not ((df["Date"] == today) & (df["Name"] == name)).any():
        now = datetime.now()
        df.loc[len(df)] = [today, now.strftime("%H:%M:%S"), name]
        df.to_csv(ATTENDANCE_FILE, index=False)
        print(f"[+] Marked {name} at {now.strftime('%H:%M:%S')} on {today}")

def main():
    recognizer, id_to_name = load_model_and_labels()
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError("Failed to load Haar cascade.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Try a different index like 1 or 2.")
        return

    # Lower distance = better match. Adjust if needed (40-85 typical).
    THRESHOLD = 70.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_roi, (200, 200))

            label_id, distance = recognizer.predict(face_resized)
            # distance is a confidence distance (lower=better). Accept if <= THRESHOLD.
            if distance <= THRESHOLD and label_id in id_to_name:
                name = id_to_name[label_id]
                mark_attendance(name)
                color = (0, 200, 0)
                text = f"{name} ({distance:.1f})"
            else:
                color = (0, 0, 255)
                text = "Unknown"

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Face Attendance (LBPH)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
