\
import cv2
import os
from pathlib import Path

def main():
    person_name = input("Enter the person's name: ").strip()
    if not person_name:
        print("Name cannot be empty.")
        return

    dataset_dir = Path("dataset") / person_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Use OpenCV's built-in Haar Cascade path
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError("Failed to load Haar cascade. Check OpenCV installation.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Try a different index in VideoCapture.")
        return

    count = 0
    MAX_SAMPLES = 60
    print("Collecting images. Press 'q' to quit early.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame grab failed.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

        for (x, y, w, h) in faces:
            # Expand box slightly for nicer crop
            pad = int(0.15 * w)
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(gray.shape[1], x + w + pad), min(gray.shape[0], y + h + pad)
            face_roi = gray[y1:y2, x1:x2]
            # Normalize crop size
            face_resized = cv2.resize(face_roi, (200, 200))
            file_path = dataset_dir / f"{count:04d}.jpg"
            cv2.imwrite(str(file_path), face_resized)
            count += 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{person_name} [{count}/{MAX_SAMPLES}]", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Collecting Faces", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or count >= MAX_SAMPLES:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {count} samples in {dataset_dir}")

if __name__ == "__main__":
    main()
