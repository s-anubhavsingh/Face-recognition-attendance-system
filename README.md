# FaceAttend: Face Recognition Attendance System

A web-based attendance system that registers people by face and marks them
present through live webcam recognition. Built with **Flask**, **OpenCV**
(Haar Cascade detection + LBPH recognition) and **SQLite**.

## Features

- Register a student with a name and ID; ~40 face samples are captured from the webcam
- Train a face recognition model with one click
- Live recognition session that marks attendance automatically
- Duplicate protection: each person is marked present once per day
- Attendance log with date filter and CSV export
- Remove a student and delete all of their face data
- Dashboard showing registered students and today's check-ins

## Screenshots

### Dashboard
![Dashboard](Screenshots/Dashboard.png)

### Live face recognition
![Scan](Screenshots/Register.png)

### Attendance log
![Log](Screenshots/Log.png)

## How it works

1. **Detect**: OpenCV's Haar Cascade locates faces in each webcam frame.
2. **Register**: cropped grayscale face images are saved to `dataset/<student_id>/`.
3. **Train**: an LBPH (Local Binary Pattern Histogram) recognizer is trained on
   the dataset and saved to `trainer/trainer.yml`, with a label map linking
   each internal label back to a student ID.
4. **Recognize and mark**: during a scan, each detected face is compared with
   the trained model. A match with distance below `CONFIDENCE_THRESHOLD`
   (in `face_utils.py`) marks that student present for the day in SQLite.
5. **Review**: the `/records` page lists attendance, filterable by date, with CSV export.

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python, Flask |
| Computer vision | OpenCV (`opencv-contrib-python`): Haar Cascade, LBPH |
| Database | SQLite |
| Frontend | Jinja2 templates, Bootstrap 5, custom CSS |

## Project structure

```
.
├── app.py              # Flask routes
├── database.py         # SQLite layer (students, attendance)
├── face_utils.py       # Capture / train / recognize (OpenCV)
├── requirements.txt
├── templates/          # Jinja2 HTML pages
├── static/css/         # Styles
├── dataset/            # Captured face images (created at runtime, gitignored)
└── trainer/            # Trained model files (created at runtime, gitignored)
```

## Setup

Requires Python 3.9 or newer and a working webcam.

```bash
git clone https://github.com/s-anubhavsingh/Face-recognition-attendance-system.git
cd Face-recognition-attendance-system

python -m venv venv

# Windows (Command Prompt)
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

## Usage

1. **Register**: enter a Student ID and Name, then click *Start Capturing Face*.
   A webcam window opens; look at the camera until it closes (or press `q`).
2. Repeat for each student, then click **Train Model**.
3. **Scan**: click *Start Attendance Session*. Recognized faces are labeled
   green and marked present; unrecognized faces are red. Press `q` to finish.
4. **Log**: review attendance by date or export it as CSV.

> Re-train the model any time you add or remove a student.

## Limitation: local webcam only

The app uses `cv2.VideoCapture` and `cv2.imshow`, which open a native window
on the machine running `app.py`. It is designed to run locally, not on a
headless cloud server. A deployable version would capture frames in the
browser with `getUserMedia`, send snapshots to a Flask endpoint, and run
recognition server-side on each frame.

## Tuning accuracy

In `face_utils.py`:

- `SAMPLES_PER_STUDENT`: more samples (60-80) generally improve accuracy
- `CONFIDENCE_THRESHOLD`: LBPH returns a *distance*, so lower means a better match.
  Lower it (e.g. 50) if strangers are recognized; raise it (e.g. 90) if real
  students are shown as Unknown.
- Capture samples in varied lighting and with slight head movement.

## Privacy

Face images and the attendance database are stored locally and excluded from
version control via `.gitignore`. Only register people who have consented,
and use the Remove button to delete someone's data on request.

## Future improvements

- Replace LBPH with deep face embeddings (e.g. FaceNet / InsightFace) for better robustness
- Browser-based camera capture so the app can be deployed
- Authentication for admin pages
- Per-class attendance sessions and reports

## Troubleshooting

- **"Could not access the webcam"**: close other apps using the camera (Zoom, Teams) and check OS camera permissions.
- **`cv2.face` not found**: you installed `opencv-python` instead of `opencv-contrib-python`. Uninstall both and reinstall from `requirements.txt`.
- **Too many "Unknown" results**: re-register with better lighting, retrain, and adjust `CONFIDENCE_THRESHOLD`.
