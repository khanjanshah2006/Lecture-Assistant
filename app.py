"""Streamlit UI: course sidebar, uploads, chat with citations + audio player.

Run with:  streamlit run app.py   (with the FastAPI backend already running)
"""

import os
import time
import uuid

import requests
import streamlit as st

# In Docker Compose, the frontend and backend are separate containers, so
# "localhost" doesn't reach the backend - it's overridden to the service
# name (see docker-compose.yml). Local (non-Docker) runs use the default.
API = os.environ.get("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="Lecture Assistant", page_icon="🎓")
st.title("🎓 Lecture Assistant")

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
if "messages" not in st.session_state:
    st.session_state.messages = []


def api_get(path):
    r = requests.get(f"{API}{path}", timeout=30)
    r.raise_for_status()
    return r.json()


def api_post(path, **kwargs):
    r = requests.post(f"{API}{path}", timeout=180, **kwargs)
    r.raise_for_status()
    return r.json()


# --- sidebar: courses + upload ---------------------------------------------

with st.sidebar:
    st.header("Courses")

    try:
        courses = api_get("/courses")
    except requests.ConnectionError:
        st.error("Backend not running. Start it with:\n\n`uvicorn main:app`")
        st.stop()

    new_name = st.text_input("New course name")
    if st.button("Create course") and new_name.strip():
        try:
            api_post("/courses", json={"name": new_name.strip()})
            st.rerun()
        except requests.HTTPError as e:
            st.error(e.response.json().get("detail", str(e)))

    options = {c["name"]: c["id"] for c in courses}
    course_name = st.selectbox("Course", list(options) or ["(no courses yet)"])
    course_id = options.get(course_name)

    st.divider()
    st.header("Upload material")
    # The uploader's key changes after each batch, which resets the widget -
    # otherwise the same files linger and get re-sent on the next click.
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    uploaded_files = st.file_uploader(
        "Lecture PDFs or audio recordings",
        type=["pdf", "mp3", "wav", "m4a", "ogg", "flac", "webm", "mp4"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )
    if uploaded_files and course_id and st.button("Upload & process"):
        pending = {}  # doc_id -> filename
        for uploaded in uploaded_files:
            resp = api_post(
                f"/courses/{course_id}/upload",
                files={"file": (uploaded.name, uploaded.getvalue())},
            )
            pending[resp["document_id"]] = uploaded.name

        results = []
        with st.spinner(f"Processing {len(pending)} file(s)..."):
            while pending:
                for doc_id, name in list(pending.items()):
                    status = api_get(f"/documents/{doc_id}/status")
                    if status["status"] == "ready":
                        results.append(("ok", f"{name} is ready!"))
                        del pending[doc_id]
                    elif status["status"] == "failed":
                        results.append(
                            ("error", f"{name} failed: {status['error_message']}")
                        )
                        del pending[doc_id]
                if pending:
                    time.sleep(2)

        st.session_state.upload_results = results
        st.session_state.uploader_key += 1
        st.rerun()

    for kind, msg in st.session_state.pop("upload_results", []):
        (st.success if kind == "ok" else st.error)(msg)


# --- chat -------------------------------------------------------------------


def render_citations(citations):
    for c in citations:
        if c["source_type"] == "pdf":
            st.caption(f"📄 {c['filename']} — page {c['page_number']}")
        elif c["source_type"] == "audio":
            start = int(c["timestamp_start"])
            mins, secs = divmod(start, 60)
            st.caption(f"🎙️ {c['filename']} — {mins}:{secs:02d}")
            # Older data ingested on Windows may have backslash paths, which
            # aren't valid separators on Linux (e.g. inside a container).
            st.audio(c["stored_path"].replace("\\", "/"), start_time=start)
        else:  # web
            st.caption(f"🌐 [{c['title'] or c['url']}]({c['url']})")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            render_citations(msg["citations"])

if question := st.chat_input("Ask about your lectures..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = api_post(
                    "/ask",
                    json={
                        "question": question,
                        "course_id": course_id,
                        "session_id": st.session_state.session_id,
                    },
                )
            except requests.HTTPError as e:
                result = {
                    "answer": f"Backend error: {e.response.text}",
                    "citations": [],
                    "used_web": False,
                }
        st.markdown(result["answer"])
        if result["used_web"]:
            st.info("This answer used live web search.")
        render_citations(result["citations"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "citations": result["citations"],
        }
    )
