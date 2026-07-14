# Lecture Assistant

Multi-modal RAG assistant for lecture material. Upload lecture **audio
recordings** and **PDF notes** grouped by course, then ask questions in a chat.

- Answers come from your material with **exact citations** — `[Audio: 14:22]`
  or `[PDF: page 12]`
- Click an audio citation to **play from that exact timestamp**
- When your material doesn't cover the question, a LangGraph agent **falls
  back to live web search** (Tavily) — and clearly says so

## Demo

Upload lecture material for a course:

![Upload sidebar](docs/Screenshot-1.png)

Ask a question and get a cited answer — PDF page citations, audio citations
you can play from the exact timestamp, and a clear note when web search was
used because local material fell short:

![Cited answer with playable audio citations](docs/Screenshot-3.png)

## Architecture

![Agent graph: classify routes to retrieve or web_search, retrieve feeds check_confidence which answers directly or falls back to web_search, both paths converge on answer](docs/lecture_assistant_graph.png)

| Piece | Tool |
|---|---|
| Backend API | FastAPI |
| UI | Streamlit |
| Agent | LangGraph |
| Vector DB | Chroma (local, persistent) |
| Metadata DB | SQLite (raw SQL via `sqlite3`) |
| Transcription | Whisper `whisper-large-v3-turbo` via Groq |
| PDF parsing | pypdf |
| LLM | Groq (LLaMA 3.3 70B) |
| Web search | Tavily |

All data lives in a local `data/` folder (gitignored): `data/lecture.db`,
`data/chroma/`, `data/uploads/`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt

copy .env.example .env        # then fill in GROQ_API_KEY and TAVILY_API_KEY
```

Get keys at [console.groq.com](https://console.groq.com) and
[tavily.com](https://tavily.com). Without a Tavily key everything still works —
web fallback just degrades to "couldn't find this".

## Run

Two terminals:

```bash
uvicorn main:app            # terminal 1 — API on :8000
streamlit run app.py        # terminal 2 — UI on :8501
```

Create a course in the sidebar, upload PDFs or audio files, wait for
processing, then chat. Audio files over 25MB (Groq's upload limit) are
automatically compressed and split into parts — this requires
[ffmpeg](https://ffmpeg.org) (`winget install ffmpeg`); smaller files
need nothing extra.

## How it works

1. **Ingestion** (`ingest.py`) — PDFs are split per page into ~1500-char
   chunks tagged with page numbers. Audio is transcribed by Whisper with
   segment timestamps; consecutive segments are merged into ~1500-char chunks
   that keep their start/end times. Everything is embedded into a local
   Chroma collection. **Non-English lectures** (e.g. Hindi) are detected
   automatically and routed through Whisper's translation endpoint instead,
   so chunks are always stored in English — the local embedding model is
   English-only, and this keeps retrieval quality intact.
2. **Agent** (`agent.py`) — a five-node LangGraph:
   - `classify` rewrites follow-ups into standalone questions and routes
     local vs. web
   - `retrieve` pulls the top 6 chunks from Chroma (scoped to the course)
   - `check_confidence` requires ≥2 chunks with cosine similarity ≥0.35,
     otherwise triggers the web fallback
   - `web_search` queries Tavily (fails soft to empty results)
   - `answer` builds a numbered source list, asks the LLM to cite `[S#]`
     inline, and extracts the cited labels into structured citations
3. **API** (`main.py`) — courses, uploads (processed via FastAPI
   `BackgroundTasks`), status polling, and `/ask` with per-session chat
   history (last 6 turns).
4. **UI** (`app.py`) — Streamlit chat; audio citations render an
   `st.audio(..., start_time=...)` player that starts at the cited moment.

