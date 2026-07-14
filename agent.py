"""The LangGraph agent: classify -> retrieve -> check_confidence -> answer,
with a web-search fallback when local retrieval is insufficient.

    classify --(local)--> retrieve --> check_confidence --(sufficient)--> answer
        |                                     |
        +---(web)---------> web_search <--(insufficient)
                                 |
                                 +--> answer
"""

import json
import os
import re
from typing import Optional, TypedDict

from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import END, StateGraph

from ingest import collection
from prompts import ANSWER_PROMPT, ROUTER_PROMPT

load_dotenv()

LLM_MODEL = "llama-3.3-70b-versatile"
TOP_K = 6
SIMILARITY_THRESHOLD = 0.35
MIN_GOOD_CHUNKS = 2
MAX_WEB_RESULTS = 5

_groq = None


def _llm():
    global _groq
    if _groq is None:
        _groq = Groq()
    return _groq


class AgentState(TypedDict, total=False):
    question: str
    standalone_question: str
    course_id: Optional[int]
    chat_history: list  # [{"role": "user"|"assistant", "content": str}, ...]
    route: str  # "local" | "web"
    chunks: list  # [{"text", "metadata", "similarity"}, ...]
    sufficient: bool
    web_results: list  # [{"title", "url", "content"}, ...]
    answer: str
    citations: list
    used_web: bool


# --- nodes -----------------------------------------------------------------


def classify(state: AgentState) -> AgentState:
    messages = [{"role": "system", "content": ROUTER_PROMPT}]
    messages += state.get("chat_history") or []
    messages.append({"role": "user", "content": state["question"]})

    route, standalone = "local", state["question"]
    try:
        resp = _llm().chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0,
        )
        parsed = json.loads(resp.choices[0].message.content)
        if parsed.get("route") in ("local", "web"):
            route = parsed["route"]
        if parsed.get("standalone_question"):
            standalone = parsed["standalone_question"]
    except Exception:
        pass  # fall back to local route with the raw question
    return {"route": route, "standalone_question": standalone}


def retrieve(state: AgentState) -> AgentState:
    where = {"course_id": state["course_id"]} if state.get("course_id") else None
    result = collection.query(
        query_texts=[state["standalone_question"]],
        n_results=TOP_K,
        where=where,
    )
    chunks = []
    for text, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        chunks.append({"text": text, "metadata": meta, "similarity": 1 - dist})
    return {"chunks": chunks}


def check_confidence(state: AgentState) -> AgentState:
    good = sum(
        1 for c in state["chunks"] if c["similarity"] >= SIMILARITY_THRESHOLD
    )
    return {"sufficient": good >= MIN_GOOD_CHUNKS}


def web_search(state: AgentState) -> AgentState:
    results = []
    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        resp = client.search(state["standalone_question"], max_results=MAX_WEB_RESULTS)
        for r in resp.get("results", []):
            results.append(
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "content": r.get("content", ""),
                }
            )
    except Exception:
        pass  # no key / network error: continue with empty results
    return {"web_results": results, "used_web": True}


def answer(state: AgentState) -> AgentState:
    sources = []  # parallel list of citation dicts, index i -> label S{i+1}
    lines = []

    for c in state.get("chunks") or []:
        m = c["metadata"]
        label = f"S{len(sources) + 1}"
        if m["source_type"] == "pdf":
            desc = f'(PDF "{m["filename"]}", page {m["page_number"]})'
        else:
            mins, secs = divmod(int(m["timestamp_start"]), 60)
            desc = f'(Audio "{m["filename"]}", {mins}:{secs:02d})'
        lines.append(f"[{label}] {desc}: {c['text']}")
        sources.append({"label": label, **m, "snippet": c["text"][:200]})

    for r in state.get("web_results") or []:
        label = f"S{len(sources) + 1}"
        lines.append(f"[{label}] (Web \"{r['title']}\", {r['url']}): {r['content']}")
        sources.append(
            {
                "label": label,
                "source_type": "web",
                "title": r["title"],
                "url": r["url"],
                "snippet": r["content"][:200],
            }
        )

    if not sources:
        return {
            "answer": "I couldn't find anything about this in your material, "
            "and web search was unavailable. Try rephrasing, or upload the "
            "relevant lecture.",
            "citations": [],
            "used_web": state.get("used_web", False),
        }

    prompt = ANSWER_PROMPT.format(
        sources="\n\n".join(lines), question=state["standalone_question"]
    )
    try:
        resp = _llm().chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        answer_text = resp.choices[0].message.content
    except Exception as e:
        return {
            "answer": f"The language model call failed: {e}",
            "citations": [],
            "used_web": state.get("used_web", False),
        }

    cited_labels = set(re.findall(r"\[(S\d+)\]", answer_text))
    citations = [s for s in sources if s["label"] in cited_labels]
    return {
        "answer": answer_text,
        "citations": citations,
        "used_web": state.get("used_web", False),
    }


# --- graph -----------------------------------------------------------------


def _route_after_classify(state: AgentState) -> str:
    return "web_search" if state["route"] == "web" else "retrieve"


def _route_after_confidence(state: AgentState) -> str:
    return "answer" if state["sufficient"] else "web_search"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("classify", classify)
    graph.add_node("retrieve", retrieve)
    graph.add_node("check_confidence", check_confidence)
    graph.add_node("web_search", web_search)
    graph.add_node("answer", answer)

    graph.set_entry_point("classify")
    # Explicit path maps (not just the routing function) so LangGraph's
    # graph introspection - and the auto-generated diagram - can resolve
    # what each branch actually leads to.
    graph.add_conditional_edges(
        "classify",
        _route_after_classify,
        {"retrieve": "retrieve", "web_search": "web_search"},
    )
    graph.add_edge("retrieve", "check_confidence")
    graph.add_conditional_edges(
        "check_confidence",
        _route_after_confidence,
        {"answer": "answer", "web_search": "web_search"},
    )
    graph.add_edge("web_search", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


_agent = build_graph()


def ask(question, course_id=None, chat_history=None):
    """Run the agent. Returns {"answer", "citations", "used_web"}."""
    result = _agent.invoke(
        {
            "question": question,
            "course_id": course_id,
            "chat_history": chat_history or [],
            "used_web": False,
        }
    )
    return {
        "answer": result["answer"],
        "citations": result["citations"],
        "used_web": result["used_web"],
    }
