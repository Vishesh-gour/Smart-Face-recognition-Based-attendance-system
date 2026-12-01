# Face Attendance System (OpenCV + LBPH)

This starter project builds a **Face Detection + Attendance** system without `dlib`.
It uses **OpenCV Haar Cascades** for detection and **LBPH** for recognition (from `opencv-contrib-python`).

## Quick Start (Windows/Mac/Linux)

1) Install **Python 3.10+ (64-bit)** from python.org
2) Open a terminal in this folder and create a virtual environment (recommended):
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```
3) Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4) **Collect face images** for each person:
   ```bash
   python collect_faces.py
   ```
   - Enter the person's name (e.g., `Ayush`).
   - Look at the webcam; ~60 samples will be saved to `dataset/<Name>/`.
   - Press `q` to stop early.
5) **Train** the LBPH recognizer:
   ```bash
   python train_lbph.py
   ```
   This creates `model.yml` and `labels.pickle`.
6) **Run Attendance**:
   ```bash
   python attendance.py
   ```
   - Recognized names are shown on the frame.
   - Attendance is saved to `attendance.csv` with **Date** and **Time**.
   - Press `q` to quit.

## Files
- `collect_faces.py` — capture & save face crops per person
- `train_lbph.py` — train LBPH model from dataset
- `attendance.py` — live recognition + CSV logging
- `requirements.txt` — Python deps
- `dataset/` — auto-created folder with collected images
- `model.yml` & `labels.pickle` — trained model artifacts
- `attendance.csv` — auto-created attendance log

## Notes
- Make sure lighting is decent when collecting samples.
- Add at least **50–100 images per person** with slight head movements.
- The LBPH confidence is a *distance* — **lower is better**. We use a default threshold of `70` (tweak in `attendance.py`).

## Troubleshooting
- If `cv2.face` is missing, you likely installed `opencv-python` instead of `opencv-contrib-python`.
- If the webcam fails to open, set another index in the code (e.g., `cv2.VideoCapture(1)`).
