"""FastAPI backend: courses, uploads, ingestion status, and /ask.

Run with:  uvicorn main:app --reload
"""

import os
import sqlite3
import uuid

from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

import agent
import ingest
from db import UPLOADS_DIR, get_connection, init_db, utcnow

app = FastAPI(title="Lecture Assistant")

init_db()

PDF_EXTENSIONS = {".pdf"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".mp4", ".mpga"}

# In-memory chat history: {session_id: [{"role", "content"}, ...]}
MAX_HISTORY_TURNS = 6
sessions = {}


class CourseIn(BaseModel):
    name: str


class AskIn(BaseModel):
    question: str
    course_id: int | None = None
    session_id: str


@app.post("/courses")
def create_course(body: CourseIn):
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "Course name cannot be empty")

    conn = get_connection()
    try:
        try:
            cursor = conn.execute(
                "INSERT INTO courses (name, created_at) VALUES (?, ?)",
                (name, utcnow()),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            # UNIQUE constraint on courses.name fired - a course with this
            # name already exists.
            raise HTTPException(409, f'Course "{name}" already exists')
        return {"id": cursor.lastrowid, "name": name}
    finally:
        conn.close()


@app.get("/courses")
def list_courses():
    conn = get_connection()
    try:
        rows = conn.execute("SELECT id, name FROM courses ORDER BY name").fetchall()
        return [{"id": row["id"], "name": row["name"]} for row in rows]
    finally:
        conn.close()


@app.post("/courses/{course_id}/upload")
def upload(course_id: int, file: UploadFile, background_tasks: BackgroundTasks):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext in PDF_EXTENSIONS:
        doc_type = "pdf"
    elif ext in AUDIO_EXTENSIONS:
        doc_type = "audio"
    else:
        raise HTTPException(400, f"Unsupported file type: {ext or '(none)'}")

    conn = get_connection()
    try:
        course = conn.execute(
            "SELECT id FROM courses WHERE id = ?", (course_id,)
        ).fetchone()
        if course is None:
            raise HTTPException(404, "Course not found")

        # Same filename already in this course (and not failed): don't
        # re-ingest - return the existing document so the UI shows "ready".
        existing = conn.execute(
            """
            SELECT id, status FROM documents
            WHERE course_id = ? AND filename = ? AND status IN ('processing', 'ready')
            """,
            (course_id, file.filename),
        ).fetchone()
        if existing:
            return {"document_id": existing["id"], "status": existing["status"]}

        # Re-uploading a previously failed file: clear the old attempt so
        # rows and orphaned files don't accumulate.
        old_failed = conn.execute(
            """
            SELECT id, stored_path FROM documents
            WHERE course_id = ? AND filename = ? AND status = 'failed'
            """,
            (course_id, file.filename),
        ).fetchall()
        for old in old_failed:
            if os.path.exists(old["stored_path"]):
                os.remove(old["stored_path"])
            conn.execute("DELETE FROM documents WHERE id = ?", (old["id"],))

        stored_path = f"{UPLOADS_DIR}/{uuid.uuid4().hex}{ext}"
        with open(stored_path, "wb") as out:
            while chunk := file.file.read(1024 * 1024):
                out.write(chunk)

        cursor = conn.execute(
            """
            INSERT INTO documents
                (course_id, doc_type, filename, stored_path, status, created_at)
            VALUES (?, ?, ?, ?, 'processing', ?)
            """,
            (course_id, doc_type, file.filename, stored_path, utcnow()),
        )
        conn.commit()
        document_id = cursor.lastrowid
    finally:
        conn.close()

    task = ingest.ingest_pdf if doc_type == "pdf" else ingest.ingest_audio
    background_tasks.add_task(task, document_id)
    return {"document_id": document_id, "status": "processing"}


@app.get("/documents/{document_id}/status")
def document_status(document_id: int):
    conn = get_connection()
    try:
        doc = conn.execute(
            "SELECT status, error_message FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if doc is None:
            raise HTTPException(404, "Document not found")
        return {"status": doc["status"], "error_message": doc["error_message"]}
    finally:
        conn.close()


@app.post("/ask")
def ask(body: AskIn):
    history = sessions.get(body.session_id, [])
    result = agent.ask(
        body.question, course_id=body.course_id, chat_history=history
    )

    history = history + [
        {"role": "user", "content": body.question},
        {"role": "assistant", "content": result["answer"]},
    ]
    sessions[body.session_id] = history[-MAX_HISTORY_TURNS * 2 :]

    return result
