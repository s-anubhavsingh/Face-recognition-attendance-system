"""
face_utils.py
Face capture / training / recognition using OpenCV's built-in tools:
  - Haar Cascade for face DETECTION (finding a face in a frame)
  - LBPH (Local Binary Pattern Histogram) for face RECOGNITION (who is it)

This pair ships inside `opencv-contrib-python`, so there's no dlib / cmake
build step to fight with -- it installs cleanly everywhere, which matters
more for a demo project than squeezing out the last % of accuracy.
"""

import os
import pickle

import cv2
import numpy as np

DATASET_DIR = "dataset"
TRAINER_DIR = "trainer"
TRAINER_FILE = os.path.join(TRAINER_DIR, "trainer.yml")
LABELS_FILE = os.path.join(TRAINER_DIR, "labels.pickle")

SAMPLES_PER_STUDENT = 40
# LBPH outputs a "distance" -- LOWER means a closer match.
# 70 is a reasonable starting point; tighten it (e.g. 50) if you get false matches,
# loosen it (e.g. 90) if real students aren't being recognized.
CONFIDENCE_THRESHOLD = 70

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def capture_faces(student_id, name, num_samples=SAMPLES_PER_STUDENT):
    """
    Opens the default webcam, detects a face each frame, and saves cropped
    grayscale samples to dataset/<student_id>/. Stops automatically after
    `num_samples` images, or early if 'q' is pressed in the preview window.
    Returns the number of samples actually captured.
    """
    person_dir = os.path.join(DATASET_DIR, student_id)
    os.makedirs(person_dir, exist_ok=True)

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError(
            "Could not access the webcam. Make sure it's connected, not in use "
            "by another app, and that this machine has camera permissions."
        )

    count = 0
    try:
        while count < num_samples:
            ok, frame = cam.read()
            if not ok:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

            for (x, y, w, h) in faces:
                count += 1
                face_img = gray[y:y + h, x:x + w]
                cv2.imwrite(os.path.join(person_dir, f"{student_id}_{count}.jpg"), face_img)

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 120), 2)
                cv2.putText(frame, f"Captured {count}/{num_samples}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 120), 2)
                break  # only the first detected face per frame, to keep samples clean

            cv2.putText(frame, f"Registering: {name}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Registering Face - press 'q' to stop early", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()

    return count


def train_model():
    """
    Trains an LBPH recognizer on every image under dataset/<student_id>/...
    and saves the trained model + an int-label -> student_id map.
    Returns (num_students, num_samples_used).
    """
    os.makedirs(TRAINER_DIR, exist_ok=True)
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    faces = []
    labels = []
    label_map = {}  # int label -> student_id
    next_label = 0

    if not os.path.isdir(DATASET_DIR):
        raise RuntimeError("No dataset found. Register at least one student first.")

    for student_id in sorted(os.listdir(DATASET_DIR)):
        person_dir = os.path.join(DATASET_DIR, student_id)
        if not os.path.isdir(person_dir):
            continue

        sample_added = False
        for filename in os.listdir(person_dir):
            path = os.path.join(person_dir, filename)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces.append(img)
            labels.append(next_label)
            sample_added = True

        if sample_added:
            label_map[next_label] = student_id
            next_label += 1

    if not faces:
        raise RuntimeError("No face images found in dataset/. Register students first.")

    recognizer.train(faces, np.array(labels))
    recognizer.save(TRAINER_FILE)
    with open(LABELS_FILE, "wb") as f:
        pickle.dump(label_map, f)

    return len(label_map), len(faces)


def load_model():
    """Returns (recognizer, label_map) or (None, None) if no model has been trained yet."""
    if not os.path.exists(TRAINER_FILE) or not os.path.exists(LABELS_FILE):
        return None, None
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_FILE)
    with open(LABELS_FILE, "rb") as f:
        label_map = pickle.load(f)
    return recognizer, label_map


def run_attendance_session(mark_callback, name_lookup):
    """
    Opens the webcam and runs live recognition until 'q' is pressed.
    For every confidently-recognized face, calls mark_callback(student_id, name)
    once per session. name_lookup(student_id) -> display name.
    Returns the list of student_ids recognized during this session.
    """
    recognizer, label_map = load_model()
    if recognizer is None:
        raise RuntimeError("No trained model found. Register students and train the model first.")

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError("Could not access the webcam.")

    marked_this_session = set()

    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

            for (x, y, w, h) in faces:
                label, confidence = recognizer.predict(gray[y:y + h, x:x + w])
                student_id = label_map.get(label)

                if student_id and confidence < CONFIDENCE_THRESHOLD:
                    name = name_lookup(student_id) or student_id
                    color = (0, 200, 120)
                    text = f"{name} ({confidence:.0f})"

                    if student_id not in marked_this_session:
                        newly_marked = mark_callback(student_id, name)
                        marked_this_session.add(student_id)
                        if newly_marked:
                            text = f"{name} - Marked!"
                else:
                    color = (60, 60, 230)
                    text = "Unknown"

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.putText(frame, "Press 'q' to finish", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Taking Attendance", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()

    return list(marked_this_session)
