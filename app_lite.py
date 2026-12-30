"""Adaptive Study Tutor — Lite (hybrid RAG, one LLM call per turn).

Run with:  streamlit run app_lite.py
"""

from __future__ import annotations

import streamlit as st
from google import genai
from google.genai import errors

from study_tutor import config
from study_tutor.agent.lite_tutor import run_turn
from study_tutor.auth import require_user, user_card
from study_tutor.learning import scheduler
from study_tutor.learning.progress_store import load_progress, record_attempt, reset_progress
from study_tutor.llm.gemini_client import friendly_error, make_client
from study_tutor.retrieval import hybrid, rag
from study_tutor.ui import components as ui
from study_tutor.ui.theme import inject_css

st.set_page_config(page_title="Study Tutor Lite", page_icon="🎓", layout="wide")

AVATARS = {"assistant": "🎓"}


def get_client(key: str) -> genai.Client:
    # Short retries (~1s + 2s) so a busy model fails fast and we fall back to the next one.
    return ui.session_client(key, lambda k: make_client(api_key=k, attempts=3, initial_delay=1.0, max_delay=4.0))


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("messages", [])  # {"role", "content", "meta"?}
    ss.setdefault("source_pages", set())  # every page retrieved this chat -> valid citations
    if "index" not in ss:
        ss.index = hybrid.load_sample_index() if config.demo_mode() else hybrid.load_hybrid_index()


# ---------------- sidebar ----------------


def sidebar(client: genai.Client) -> None:
    ss = st.session_state
    with st.sidebar:
        ui.brand("Study Tutor", "LITE · HYBRID RAG")
        user_card(st.session_state.user_obj)
        ui.key_and_demo_notes(
            config.demo_mode(),
            "Public demo: uploads stay in your session, and progress resets when the app restarts. "
            f"To watch the AI agent call its tools, try the [Agent tutor]({config.AGENT_DEMO_URL}).",
        )
        st.divider()
        ui.section("📖 Textbook")
        uploaded = st.file_uploader("Upload a PDF textbook", type=["pdf"], label_visibility="collapsed")

        if st.button(
            "Index PDF · instant & local", type="primary", icon="⚡", disabled=uploaded is None, width="stretch"
        ):
            bar = st.progress(0.0, text="Extracting…")
            try:
                pages = rag.extract_pages(uploaded, lambda f, m: bar.progress(f, text=m))
                if not pages:
                    raise ValueError("No extractable text found (scanned PDF? needs OCR).")
                chunks = rag.build_chunks(pages)
                if config.demo_mode():  # public demo: never write a visitor's PDF where other visitors load from
                    ss.index = hybrid.HybridIndex(chunks=chunks, source=uploaded.name)
                else:
                    hybrid.save_chunks(chunks, uploaded.name)
                    ss.index = hybrid.load_hybrid_index()
                ss.messages, ss.source_pages = [], set()
                bar.progress(1.0, text=f"BM25 index ready: {len(chunks)} chunks")
            except Exception as e:
                st.error(str(e))

        idx = ss.index
        if idx:
            ui.book_card(
                idx.source,
                len(idx),
                len({c["page"] for c in idx.chunks}),
                *(
                    ("hybrid", "🔀 Hybrid · BM25 + vectors")
                    if idx.has_vectors
                    else ("sparse", "🔤 Keyword · BM25 only")
                ),
            )
            if not idx.has_vectors and st.button(
                "Add semantic vectors",
                icon="🧬",
                width="stretch",
                help="Optional. Embeds chunks with gemini-embedding-001 to enable hybrid retrieval. "
                "Paced for the free tier and resumable.",
            ):
                build_vectors(client, idx)
        else:
            st.caption("No textbook indexed yet.")

        st.divider()
        ui.section("🧠 Progress")
        book = idx.source if idx else None
        progress = load_progress(book, user=ss.user)
        if book:
            ui.review_schedule(progress)
        ui.concept_groups(progress)
        if book and (progress["history"] or progress["weak_concepts"] or progress["mastered_concepts"]):
            st.write("")
            with st.popover("Reset progress", icon="🗑️", width="stretch"):
                st.caption(f"Deletes all concepts and history for **{book}**.")
                if st.button("Yes, reset", type="primary", key="confirm_reset"):
                    reset_progress(book, user=ss.user)
                    st.rerun()

        st.divider()
        ui.section("⚙️ Session")
        if st.button("Start new chat", icon="✨", width="stretch"):
            ss.messages, ss.source_pages = [], set()
            st.rerun()


def build_vectors(client: genai.Client, idx: hybrid.HybridIndex) -> None:
    with st.status("Embedding chunks…", expanded=True) as status:
        st.caption(f"Paced to {rag.EMBED_REQUESTS_PER_MINUTE} chunks/min (free tier). Resumes if interrupted.")
        bar = st.progress(0.0)
        try:
            rag.embed_chunks(
                client,
                idx.chunks,
                idx.source,
                on_progress=lambda f, m: bar.progress(min(max((f - 0.15) / 0.85, 0.0), 1.0), text=m),
            )
            st.session_state.index = hybrid.load_hybrid_index()
            status.update(label="Vectors ready — hybrid retrieval on", state="complete")
            st.rerun()
        except errors.APIError as e:
            status.update(label="Embedding paused", state="error")
            st.warning(f"{friendly_error(e)}\n\nProgress saved. BM25 still works; click again to resume.")


# ---------------- main area ----------------


def render_header() -> None:
    ss = st.session_state
    idx = ss.index
    vectors = bool(idx and idx.has_vectors)
    if ss.messages:  # mid-conversation: give the chat the space
        ui.compact_header(
            "Study Tutor",
            "Lite",
            *(("hybrid", "🔀 Hybrid") if vectors else ("sparse", "🔤 BM25")),
            load_progress(idx.source, user=ss.user) if idx else None,
        )
        return
    ui.header(
        "Study Tutor",
        "Lite",
        "Hybrid RAG tutor · one LLM call per turn · resilient to a busy Gemini",
        [
            ("📄", "PDF", True),
            ("✂️", "Chunk", True),
            ("🔤", "BM25", True),
            ("🧬", "Vectors", vectors),
            ("🔀", "RRF fusion", vectors),
            ("✨", "Gemini", True),
            ("🎯", "Feedback", True),
        ],
        first_name=st.session_state.user_obj.first_name,
    )
    if idx:
        ui.stat_cards(load_progress(idx.source, user=st.session_state.user))


def render_meta(meta: dict, key: str) -> None:
    mode = meta["mode"]
    items = [
        ("gray", f"⚡ {meta['model']}"),
        ("violet" if mode == "hybrid" else "orange", "🔀 hybrid" if mode == "hybrid" else "🔤 BM25"),
        ("gray", f"⏱ {meta['latency']:.1f}s"),
    ]
    g = meta.get("grounding") or {}
    items += ui.grounding_badges(
        g.get("citations"), g.get("rewrites", ()), (g.get("confidence") or {}).get("weak", False)
    )
    ui.meta_badges(items)
    ui.retrieval_panel(meta["hits"], meta.get("n_answer"))
    ui.trace_panel(meta.get("trace"))


def chat(client: genai.Client) -> None:
    ss = st.session_state
    render_header()

    quick = None
    if not ss.messages:
        progress = load_progress(ss.index.source, user=ss.user) if ss.index else {"weak_concepts": []}
        quick = ui.hero(ss.index is not None, progress["weak_concepts"], scheduler.queue(progress) if ss.index else ())
        ui.scroll_to_top()

    me = ss.user_obj
    for i, m in enumerate(ss.messages):
        if m["role"] == "user":
            ui.user_bubble(m["content"], me.initials, me.picture)
            continue
        with st.container(key=f"tutor_{i}"), st.chat_message("assistant", avatar=AVATARS["assistant"]):
            if (m.get("meta") or {}).get("logged"):
                ui.result_banner(m["meta"]["passed"], m["meta"]["logged"])
            allowed = ((m.get("meta") or {}).get("grounding") or {}).get("allowed_pages")
            ui.tutor_reply(m["content"], key=str(i), allowed=allowed)
            if m.get("meta"):
                render_meta(m["meta"], key=str(i))

    typed = st.chat_input("Answer the question or ask the tutor…", disabled=ss.index is None)
    prompt = typed or quick
    if not prompt:
        return

    ui.user_bubble(prompt, me.initials, me.picture)

    with st.container(key="pending"), st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Retrieving passages → fusing rankings → generating feedback…"):
            try:
                result = run_turn(
                    client,
                    ss.index,
                    load_progress(ss.index.source, user=ss.user),
                    ss.messages,
                    prompt,
                    known_pages=ss.source_pages,
                )
            except Exception as e:
                st.error(f"⚠️ {friendly_error(e)}\n\nYour message wasn't lost — send it again.")
                return

    r = result.reply
    logged = None
    if r.graded_answer and r.concept.strip():
        record_attempt(r.concept, r.passed, book=ss.index.source, user=ss.user)
        logged = r.concept

    meta = {
        "model": result.model,
        "mode": result.retrieval_mode,
        "latency": result.latency_s,
        "logged": logged,
        "passed": r.passed,
        "n_answer": result.n_answer_hits,
        "trace": result.trace,
        "grounding": result.grounding,
        "hits": [
            {
                "page": h.chunk["page"],
                "text": h.chunk["text"],
                "rrf": h.rrf,
                "bm25_rank": h.bm25_rank,
                "bm25_score": h.bm25_score,
                "dense_rank": h.dense_rank,
                "cosine": h.cosine,
            }
            for h in result.hits
        ],
    }
    ss.source_pages |= set(result.grounding["allowed_pages"])
    ss.messages.append({"role": "user", "content": prompt})
    ss.messages.append({"role": "assistant", "content": r.message, "meta": meta})
    st.rerun()  # refresh sidebar + stats immediately


def main() -> None:
    inject_css()
    user = require_user("Study Tutor Lite")
    st.session_state.user = user.email
    st.session_state.user_obj = user
    client = get_client(ui.require_api_key(demo=config.demo_mode()))
    init_state()
    sidebar(client)
    chat(client)


main()
