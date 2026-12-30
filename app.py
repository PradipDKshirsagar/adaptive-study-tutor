"""Adaptive Study Tutor — agentic version (Gemini function calling over a vector index).

Run with:  streamlit run app.py
"""

from __future__ import annotations

import time

import streamlit as st
from google import genai
from google.genai import errors

from study_tutor import config
from study_tutor.agent.tracing import Tracer
from study_tutor.agent.tutor import make_tools, run_turn
from study_tutor.auth import require_user, user_card
from study_tutor.config import CHAT_MODEL
from study_tutor.learning import scheduler
from study_tutor.learning.progress_store import load_progress, reset_progress
from study_tutor.llm.gemini_client import friendly_error, make_client
from study_tutor.retrieval import rag
from study_tutor.retrieval.grounding import check_citations
from study_tutor.ui import components as ui
from study_tutor.ui.theme import inject_css

st.set_page_config(page_title="Adaptive Study Tutor", page_icon="🎓", layout="wide")

AVATARS = {"assistant": "🎓"}


def get_client(key: str) -> genai.Client:
    return ui.session_client(key, lambda k: make_client(api_key=k))


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("messages", [])  # [{"role", "content", "meta"?}] for display
    ss.setdefault("history", [])  # list[types.Content] incl. tool calls, sent to Gemini
    ss.setdefault("source_pages", set())  # every page search_textbook returned -> valid citations
    if "index" not in ss:  # auto-load from disk on startup; the public demo uses the bundled sample book
        ss.index = rag.load_sample_index() if config.demo_mode() else rag.load_index()


def reset_chat() -> None:
    st.session_state.messages = []
    st.session_state.history = []
    st.session_state.source_pages = set()


def render_sidebar(client: genai.Client) -> None:
    ss = st.session_state
    with st.sidebar:
        ui.brand("Adaptive Study Tutor", "AGENTIC RAG · GEMINI TOOLS")
        user_card(st.session_state.user_obj)
        demo = config.demo_mode()
        ui.key_and_demo_notes(
            demo,
            "Public demo: the agent studies the preloaded sample book, and progress resets when the app restarts. "
            f"To use your own PDF, open the [Lite tutor]({config.LITE_DEMO_URL}): it indexes instantly, "
            "without embeddings.",
        )
        st.divider()
        ui.section("📖 Textbook")
        # In the demo, no uploads here: embedding a whole book is slow on a free key, and the index
        # would be saved where every visitor loads from.
        uploaded = (
            None if demo else st.file_uploader("Upload a PDF textbook", type=["pdf"], label_visibility="collapsed")
        )
        if not demo and st.button("Index PDF", type="primary", icon="🧬", disabled=uploaded is None, width="stretch"):
            with st.status(f"Indexing {uploaded.name}…", expanded=True) as status:
                st.caption(
                    f"Embedding is paced to {rag.EMBED_REQUESTS_PER_MINUTE} chunks/min "
                    "(free tier), so large books take several minutes. Resumes if interrupted."
                )
                bar = st.progress(0.0, text="Starting…")
                try:
                    ss.index = rag.build_index(
                        client,
                        uploaded,
                        uploaded.name,
                        on_progress=lambda f, msg: bar.progress(min(f, 1.0), text=msg),
                    )
                    status.update(label=f"Indexed {len(ss.index)} chunks", state="complete")
                    reset_chat()
                except errors.APIError as e:
                    status.update(label="Indexing paused", state="error")
                    st.error(
                        f"{friendly_error(e)}\n\n"
                        "Progress is saved — click **Index PDF** again to resume where it stopped."
                    )
                except Exception as e:
                    status.update(label="Indexing failed", state="error")
                    st.error(str(e))

        if ss.index:
            ui.book_card(
                ss.index.source,
                len(ss.index),
                len({c["page"] for c in ss.index.chunks}),
                "dense",
                "🧭 Dense · Gemini vectors",
            )
        else:
            st.caption("No textbook indexed yet.")

        st.divider()
        ui.section("🧠 Progress")
        book = ss.index.source if ss.index else None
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
            reset_chat()
            st.rerun()


def render_header() -> None:
    ss = st.session_state
    progress = load_progress(ss.index.source, user=ss.user) if ss.index else None
    if ss.messages:  # mid-conversation: slim header so the chat gets the space
        ui.compact_header("Adaptive Study", "Tutor", "dense", "🤖 Agentic", progress)
        return
    ui.header(
        "Adaptive Study",
        "Tutor",
        "Agentic RAG · Gemini decides when to search the textbook, log your progress and plan reviews",
        # the agent comes before its tools: it chooses whether, when and how often to call each one
        [
            ("📄", "PDF", True),
            ("✂️", "Chunk", True),
            ("🧬", "Embed", True),
            ("🤖", "Gemini agent", True),
            ("🔎", "search_textbook()", True),
            ("📝", "log_attempt()", True),
            ("🗓️", "get_study_plan()", True),
        ],
        first_name=ss.user_obj.first_name,
    )
    if progress is not None:
        ui.stat_cards(progress)


def last_logged(book: str | None, seen: int) -> dict:
    """The attempt log_attempt() recorded during this turn, if any (the last one wins)."""
    new = load_progress(book, user=st.session_state.user)["history"][seen:]
    return {"logged": new[-1]["concept"], "passed": new[-1]["passed"]} if new else {}


def render_chat(client: genai.Client) -> None:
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
            ui.tutor_reply(m["content"], key=str(i), allowed=(m.get("meta") or {}).get("allowed_pages"))
            meta = m.get("meta") or {}
            if "model" in meta:
                ui.meta_badges(
                    [
                        ("gray", f"⚡ {meta['model']}"),
                        ("orange", f"↪ fallback from {CHAT_MODEL}") if meta["model"] != CHAT_MODEL else ("gray", ""),
                        ("gray", f"⏱ {meta['latency']:.1f}s"),
                        *ui.grounding_badges(meta.get("citations")),
                    ]
                )
            ui.trace_panel(meta.get("trace"))

    prompt = st.chat_input("Answer the question or ask the tutor…", disabled=ss.index is None) or quick
    if not prompt:
        return

    ss.messages.append({"role": "user", "content": prompt})
    ui.user_bubble(prompt, me.initials, me.picture)

    with st.container(key="pending"), st.chat_message("assistant", avatar=AVATARS["assistant"]):
        meta = None
        with st.spinner("Thinking… (retries automatically if Gemini is busy)"):
            t0 = time.perf_counter()
            book = ss.index.source if ss.index else None
            seen = len(load_progress(book, user=ss.user)["history"])
            tracer = Tracer()
            try:
                tools = make_tools(
                    client, lambda: st.session_state.index, user=ss.user, tracer=tracer, seen_pages=ss.source_pages
                )
                reply, ss.history, model = run_turn(
                    client, ss.history, prompt, tools, book, user=ss.user, tracer=tracer
                )
                meta = {
                    "model": model,
                    "latency": time.perf_counter() - t0,
                    **last_logged(book, seen),
                    "citations": check_citations(reply, ss.source_pages),
                    "allowed_pages": sorted(ss.source_pages),
                    "trace": tracer.to_dict(),
                }
            except Exception as e:  # history is untouched on failure, so resending is safe
                reply = f"⚠️ {friendly_error(e)}"
                meta = {"trace": tracer.to_dict()}  # keep the trace: it shows where the turn failed
        st.markdown(reply)

    ss.messages.append({"role": "assistant", "content": reply, "meta": meta})
    st.rerun()  # refresh sidebar so newly logged concepts show immediately


def main() -> None:
    inject_css()
    user = require_user("Adaptive Study Tutor")
    st.session_state.user = user.email
    st.session_state.user_obj = user
    client = get_client(ui.require_api_key(demo=config.demo_mode()))
    init_state()
    render_sidebar(client)
    render_chat(client)


main()
