"""
app.py
Flask web app for the Face Recognition Attendance System.

Routes:
  /                 dashboard with quick stats
  /register         add a new student + capture face samples (webcam window)
  /train            (POST) train the LBPH model on the current dataset
  /attendance       start a live recognition session (webcam window)
  /records          browse attendance logs, filter by date
  /records/export   download the (filtered) log as CSV

Note: because this opens native OpenCV windows (cv2.imshow) to show the
webcam feed, it's designed to be run locally (`python app.py` then open
http://127.0.0.1:5000) on the same machine that owns the webcam -- not
deployed to a headless cloud server. See README.md for how you'd adapt
this to a browser-based camera if you need that later.
"""

import csv
import io
import os
import shutil

from flask import Flask, Response, flash, redirect, render_template, request, url_for

import database as db
import face_utils

app = Flask(__name__)
app.secret_key = "dev-secret-key-change-me"

db.init_db()


@app.route("/")
def dashboard():
    students = db.get_all_students()
    today_count = db.get_today_count()
    return render_template("index.html", student_count=len(students), today_count=today_count)


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        student_id = request.form.get("student_id", "").strip()
        name = request.form.get("name", "").strip()

        if not student_id or not name:
            flash("Please provide both a Student ID and a Name.", "danger")
            return redirect(url_for("register"))

        if db.student_exists(student_id):
            flash(f"Student ID '{student_id}' is already registered.", "danger")
            return redirect(url_for("register"))

        try:
            captured = face_utils.capture_faces(student_id, name)
        except RuntimeError as e:
            flash(str(e), "danger")
            return redirect(url_for("register"))

        if captured == 0:
            flash("No face was captured -- try again with better lighting and face the camera directly.", "danger")
            return redirect(url_for("register"))

        db.add_student(student_id, name)
        flash(f"Captured {captured} face samples for {name}. Click 'Train Model' before taking attendance.", "success")
        return redirect(url_for("register"))

    students = db.get_all_students()
    return render_template("register.html", students=students)


@app.route("/register/delete/<student_id>", methods=["POST"])
def delete_student(student_id):
    db.delete_student(student_id)

    person_dir = os.path.join(face_utils.DATASET_DIR, student_id)
    if os.path.isdir(person_dir):
        shutil.rmtree(person_dir)

    # The trained model was built using this student's data, so it must be
    # regenerated before attendance is taken again -- otherwise their old
    # face data could still be matched, or break recognition for everyone else.
    for f in (face_utils.TRAINER_FILE, face_utils.LABELS_FILE):
        if os.path.exists(f):
            os.remove(f)

    flash(f"Removed '{student_id}' and their face data. Click 'Train Model' before taking attendance again.", "success")
    return redirect(url_for("register"))


@app.route("/train", methods=["POST"])
def train():
    try:
        people, samples = face_utils.train_model()
        flash(f"Model trained on {people} student(s) using {samples} face samples.", "success")
    except RuntimeError as e:
        flash(str(e), "danger")
    return redirect(url_for("register"))


@app.route("/attendance", methods=["GET", "POST"])
def attendance():
    if request.method == "POST":
        try:
            recognized = face_utils.run_attendance_session(db.mark_attendance, db.get_student_name)
            if recognized:
                names = ", ".join(db.get_student_name(sid) or sid for sid in recognized)
                flash(f"Session complete. Recognized: {names}.", "success")
            else:
                flash("Session complete. No registered face was recognized.", "warning")
        except RuntimeError as e:
            flash(str(e), "danger")
        return redirect(url_for("attendance"))

    return render_template("attendance.html")


@app.route("/records")
def records():
    date_filter = request.args.get("date", "")
    rows = db.get_attendance(date_filter if date_filter else None)
    return render_template("records.html", rows=rows, date_filter=date_filter)


@app.route("/records/export")
def export_csv():
    date_filter = request.args.get("date", "")
    rows = db.get_attendance(date_filter if date_filter else None)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Student ID", "Name", "Date", "Time"])
    for r in rows:
        writer.writerow([r["student_id"], r["name"], r["date"], r["time"]])

    filename = f"attendance_{date_filter or 'all'}.csv"
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment;filename={filename}"},
    )


if __name__ == "__main__":
    app.run(debug=True)
