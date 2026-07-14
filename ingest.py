"""Turn uploaded files into searchable chunks in Chroma.

Two entry points, both taking a document id:
  - ingest_pdf(document_id)
  - ingest_audio(document_id)

On success the document row is marked "ready"; on any failure it is marked
"failed" with the error message saved.
"""

import glob
import os
import shutil
import subprocess
import tempfile
import time
import traceback

import chromadb
from dotenv import load_dotenv
from groq import Groq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from db import get_connection

load_dotenv()

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 300
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # Groq Whisper upload limit
SEGMENT_SECONDS = 3600  # split oversized audio into 1-hour parts (~7MB each)

_chroma = chromadb.PersistentClient(path=os.path.join("data", "chroma"))
# Cosine space so query distances convert cleanly to similarity = 1 - distance.
collection = _chroma.get_or_create_collection(
    "lecture_chunks", metadata={"hnsw:space": "cosine"}
)

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
)


def _add_chunks(texts, metadatas, document_id):
    ids = [f"doc{document_id}-chunk{i}" for i in range(len(texts))]
    collection.add(ids=ids, documents=texts, metadatas=metadatas)


def _run(document_id, expected_type, worker):
    """Load the document row, run worker(doc), and record ready/failed."""
    conn = get_connection()
    try:
        doc = conn.execute(
            "SELECT * FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        if doc is None:
            raise ValueError(f"No document with id {document_id}")
        if doc["doc_type"] != expected_type:
            raise ValueError(
                f"Document {document_id} is {doc['doc_type']}, not {expected_type}"
            )
        try:
            worker(doc)
            conn.execute(
                "UPDATE documents SET status = 'ready', error_message = NULL "
                "WHERE id = ?",
                (document_id,),
            )
        except Exception as e:  # noqa: BLE001 - anything goes to "failed"
            traceback.print_exc()  # full details in the server console
            conn.execute(
                "UPDATE documents SET status = 'failed', error_message = ? "
                "WHERE id = ?",
                (str(e), document_id),
            )
        conn.commit()
    finally:
        conn.close()


def ingest_pdf(document_id):
    def worker(doc):
        reader = PdfReader(doc["stored_path"])
        texts, metadatas = [], []
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if not page_text:
                continue
            for chunk in _splitter.split_text(page_text):
                texts.append(chunk)
                metadatas.append(
                    {
                        "document_id": doc["id"],
                        "course_id": doc["course_id"],
                        "source_type": "pdf",
                        "filename": doc["filename"],
                        "stored_path": doc["stored_path"],
                        "page_number": page_number,
                    }
                )
        if not texts:
            raise ValueError("No extractable text found in this PDF")
        _add_chunks(texts, metadatas, doc["id"])

    _run(document_id, "pdf", worker)


def _find_tool(name):
    """Locate a working ffmpeg/ffprobe. Checks PATH first, then the winget
    install location (a process started before the install won't have it on
    PATH). Candidates are test-run, because PATH can hold broken aliases."""
    candidates = []
    on_path = shutil.which(name)
    if on_path:
        candidates.append(on_path)
    candidates += glob.glob(
        os.path.join(
            os.environ.get("LOCALAPPDATA", ""),
            "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*", "*", "bin",
            f"{name}.exe",
        )
    )
    for candidate in candidates:
        try:
            subprocess.run([candidate, "-version"], capture_output=True, check=True)
            return candidate
        except Exception:
            continue
    return None


def _split_audio(source_path):
    """Compress + split an oversized audio file into <=25MB parts.

    Re-encodes to 16kbps mono Opus (plenty for speech) in 1-hour segments
    (~7MB each). Returns [(part_path, start_offset_seconds), ...] and the
    temp dir holding the parts, which the caller must delete.
    """
    ffmpeg, ffprobe = _find_tool("ffmpeg"), _find_tool("ffprobe")
    if ffmpeg is None or ffprobe is None:
        raise ValueError(
            "Audio is over 25MB (Groq's limit) and ffmpeg is not installed, "
            "so it can't be compressed automatically. Install it with "
            '"winget install ffmpeg", restart the terminal, and re-upload.'
        )
    tmpdir = tempfile.mkdtemp(prefix="lecture_split_")
    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error", "-i", source_path,
            "-ac", "1", "-c:a", "libopus", "-b:a", "16k",
            "-f", "segment", "-segment_time", str(SEGMENT_SECONDS),
            "-reset_timestamps", "1",
            os.path.join(tmpdir, "part_%03d.ogg"),
        ],
        check=True, capture_output=True, text=True,
    )
    parts, offset = [], 0.0
    for part in sorted(glob.glob(os.path.join(tmpdir, "part_*.ogg"))):
        parts.append((part, offset))
        probe = subprocess.run(
            [
                ffprobe, "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", part,
            ],
            check=True, capture_output=True, text=True,
        )
        offset += float(probe.stdout.strip())
    return parts, tmpdir


def ingest_audio(document_id):
    def worker(doc):
        client = Groq()

        tmpdir = None
        if os.path.getsize(doc["stored_path"]) <= MAX_AUDIO_BYTES:
            parts = [(doc["stored_path"], 0.0)]
        else:
            parts, tmpdir = _split_audio(doc["stored_path"])

        def call_whisper(endpoint, path, model):
            # Transient timeouts happen; one shouldn't sink a multi-part job.
            for attempt in range(3):
                try:
                    with open(path, "rb") as f:
                        return endpoint(
                            file=(os.path.basename(path), f),
                            model=model,
                            response_format="verbose_json",
                        )
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(5 * (attempt + 1))

        segments = []
        try:
            translate = False
            for i, (path, offset) in enumerate(parts):
                transcription = call_whisper(
                    client.audio.transcriptions.create,
                    path,
                    "whisper-large-v3-turbo",
                )

                # Non-English lecture: re-run through Whisper's translation
                # endpoint so chunks are stored in English. The default
                # embedding model is English-only, so storing e.g. Hindi text
                # would break retrieval. Detected once, on the first part.
                # (Translation only supports whisper-large-v3, not turbo.)
                if i == 0:
                    language = (
                        getattr(transcription, "language", None) or "english"
                    ).lower()
                    translate = language not in ("english", "en")
                if translate:
                    transcription = call_whisper(
                        client.audio.translations.create,
                        path,
                        "whisper-large-v3",
                    )

                # Shift part-relative times onto the original file's timeline
                # so citations still seek to the right moment.
                for seg in getattr(transcription, "segments", None) or []:
                    seg = seg if isinstance(seg, dict) else seg.model_dump()
                    seg["start"] += offset
                    seg["end"] += offset
                    segments.append(seg)
        finally:
            if tmpdir:
                shutil.rmtree(tmpdir, ignore_errors=True)
        texts, metadatas = [], []

        def flush(seg_texts, start, end):
            texts.append(" ".join(seg_texts))
            metadatas.append(
                {
                    "document_id": doc["id"],
                    "course_id": doc["course_id"],
                    "source_type": "audio",
                    "filename": doc["filename"],
                    "stored_path": doc["stored_path"],
                    "timestamp_start": float(start),
                    "timestamp_end": float(end),
                }
            )

        # Merge consecutive segments into ~CHUNK_SIZE chunks, never splitting
        # a segment mid-way.
        seg_texts, chunk_start, chunk_end, length = [], None, None, 0
        for seg in segments:
            seg = seg if isinstance(seg, dict) else seg.model_dump()
            text = seg["text"].strip()
            if not text:
                continue
            if not seg_texts:
                chunk_start = seg["start"]
            seg_texts.append(text)
            chunk_end = seg["end"]
            length += len(text)
            if length >= CHUNK_SIZE:
                flush(seg_texts, chunk_start, chunk_end)
                seg_texts, length = [], 0
        if seg_texts:
            flush(seg_texts, chunk_start, chunk_end)

        if not texts:
            raise ValueError("Transcription produced no text")
        _add_chunks(texts, metadatas, doc["id"])

    _run(document_id, "audio", worker)
