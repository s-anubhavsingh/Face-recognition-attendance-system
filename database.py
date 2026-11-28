"""
database.py
SQLite data layer for the Face Recognition Attendance System.
Keeps two tables: `students` (registered people) and `attendance` (daily logs).
"""

import sqlite3
from datetime import datetime

DB_NAME = "attendance.db"


def get_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            registered_on TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            UNIQUE(student_id, date)
        )
    """)
    conn.commit()
    conn.close()


def add_student(student_id, name):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO students (student_id, name, registered_on) VALUES (?, ?, ?)",
        (student_id, name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()


def get_all_students():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM students ORDER BY name")
    rows = cur.fetchall()
    conn.close()
    return rows


def get_student_name(student_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT name FROM students WHERE student_id = ?", (student_id,))
    row = cur.fetchone()
    conn.close()
    return row["name"] if row else None


def student_exists(student_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT 1 FROM students WHERE student_id = ?", (student_id,))
    row = cur.fetchone()
    conn.close()
    return row is not None


def delete_student(student_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
    conn.commit()
    conn.close()


def mark_attendance(student_id, name):
    """Insert one attendance row for today. Returns True if newly marked,
    False if this student was already marked present today."""
    conn = get_connection()
    cur = conn.cursor()
    today = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")
    try:
        cur.execute(
            "INSERT INTO attendance (student_id, name, date, time) VALUES (?, ?, ?, ?)",
            (student_id, name, today, now_time),
        )
        conn.commit()
        marked = True
    except sqlite3.IntegrityError:
        marked = False
    conn.close()
    return marked


def get_attendance(date=None):
    conn = get_connection()
    cur = conn.cursor()
    if date:
        cur.execute("SELECT * FROM attendance WHERE date = ? ORDER BY time DESC", (date,))
    else:
        cur.execute("SELECT * FROM attendance ORDER BY date DESC, time DESC")
    rows = cur.fetchall()
    conn.close()
    return rows


def get_today_count():
    conn = get_connection()
    cur = conn.cursor()
    today = datetime.now().strftime("%Y-%m-%d")
    cur.execute("SELECT COUNT(*) AS c FROM attendance WHERE date = ?", (today,))
    row = cur.fetchone()
    conn.close()
    return row["c"]
