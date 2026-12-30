"""End-to-end tests of both Streamlit apps with streamlit.testing (headless, no network).

Gemini is replaced by fakes, the signed-in user by a patched identity, and every data file
lives in the per-test temp dir (see conftest.isolated_files).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from study_tutor import auth, config
from study_tutor.agent.lite_tutor import TutorReply
from study_tutor.learning import progress_store
from study_tutor.llm import gemini_client
from study_tutor.retrieval import hybrid, rag
from tests.conftest import CHUNKS, FakeModels, ScriptedChat, api_error, unit

ROOT = Path(__file__).resolve().parent.parent
USER = auth.CurrentUser(email="ann@example.com", name="Ann Lee")


# ---------- fixtures & helpers ----------


def fake_chat(owner, model):
    """app.py's Gemini: search, then (optionally) grade via log_attempt, then answer."""
    if model in owner.fail:
        err = owner.fail[model]
        return SimpleNamespace(send_message=lambda m: (_ for _ in ()).throw(err))
    script = [[("search_textbook", {"query": "phases of mitosis"})]]
    if owner.grade is not None:
        script.append([("log_attempt", {"concept": "mitosis", "passed": owner.grade})])
    usage = SimpleNamespace(prompt_token_count=800, candidates_token_count=90, total_token_count=890)
    return ScriptedChat(script + ["Good (p. 10).\n\nWhat happens in anaphase?"], usage=usage)


class FakeGemini:
    def __init__(self):
        self.models = FakeModels({"mitosis": 0, "photosynthesis": 1, "meiosis": 2, "atp": 3})
        self.models.reply = TutorReply(
            graded_answer=True,
            concept="mitosis",
            passed=False,
            message="Not quite — there are four phases (p. 10).\n\nName the first phase?",
        )
        self.fail: dict[str, Exception] = {}
        self.grade: bool | None = True
        self.chats = SimpleNamespace(create=lambda model, config, history: fake_chat(self, model))


@pytest.fixture
def gemini(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(gemini_client, "make_client", lambda **kw: fake)
    monkeypatch.setattr(auth, "auth_status", lambda: (True, []))
    monkeypatch.setattr(auth, "_identity", lambda: USER)
    st.cache_resource.clear()  # get_client() is cached across runs in this process
    yield fake
    st.cache_resource.clear()


def lite_book():
    hybrid.save_chunks(CHUNKS, "bio.pdf")


def vector_book():
    rag.save_index(rag.TextbookIndex(chunks=CHUNKS, embeddings=np.stack([unit(i) for i in range(4)]), source="bio.pdf"))


def run(app: str) -> AppTest:
    at = AppTest.from_file(str(ROOT / app), default_timeout=30).run()
    assert not at.exception, at.exception
    return at


def page_html(at: AppTest) -> str:
    """Rendered markdown/HTML, without the injected <style> block."""
    return " ".join(m.value for m in at.markdown if not m.value.lstrip().startswith("<style>"))


def expander_labels(at: AppTest) -> list[str]:
    return [e.label for e in at.expander]


def send(at: AppTest, text: str) -> AppTest:
    at.chat_input[0].set_value(text).run()
    assert not at.exception, at.exception
    return at


def user_progress() -> dict:
    return progress_store.load_progress("bio.pdf", user=USER.email)


# ---------- gates ----------


def test_agent_app_without_a_server_key_asks_for_the_visitors_own(gemini, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    keys: list[str] = []
    monkeypatch.setattr(gemini_client, "make_client", lambda **kw: keys.append(kw["api_key"]) or gemini)
    vector_book()
    at = run("app.py")
    assert at.text_input[0].label == "Gemini API key" and not at.chat_input
    at.text_input[0].set_value("AIza-visitor")
    at.button[0].click().run()
    assert not at.exception and at.chat_input and keys == ["AIza-visitor"]


def test_lite_without_a_server_key_asks_for_the_visitors_own(gemini, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    keys: list[str] = []
    monkeypatch.setattr(gemini_client, "make_client", lambda **kw: keys.append(kw["api_key"]) or gemini)
    lite_book()
    at = run("app_lite.py")
    assert at.text_input[0].label == "Gemini API key" and not at.chat_input and not keys
    assert "never saved" in at.caption[0].value

    at.text_input[0].set_value("  AIza-visitor  ")
    at.button[0].click().run()  # the form's submit button
    assert not at.exception and at.chat_input and keys == ["AIza-visitor"]
    assert os.environ.get("GEMINI_API_KEY") is None  # kept in the session, not the process environment
    assert any("for this session only" in c.value for c in at.sidebar.caption)

    send(at, "mitosis")  # the client is reused for the session, not rebuilt each run
    assert keys == ["AIza-visitor"]

    forget = next(b for b in at.sidebar.button if b.label == "Forget my key")
    forget.click().run()
    assert at.text_input and at.text_input[0].label == "Gemini API key" and not at.chat_input


def test_an_empty_key_is_not_accepted(gemini, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = run("app_lite.py")
    at.text_input[0].set_value("   ")
    at.button[0].click().run()
    assert at.text_input and not at.chat_input


def test_agent_demo_uses_the_sample_book_and_no_uploads(gemini, monkeypatch):
    monkeypatch.setenv("STUDY_TUTOR_DEMO", "1")
    vector_book()  # a book saved on the server's disk is ignored in the public demo
    at = run("app.py")
    assert isinstance(at.session_state["index"], rag.TextbookIndex)
    assert at.session_state["index"].source == "RubyNotesForProfessionals.pdf"
    assert any("[Lite tutor](" + config.LITE_DEMO_URL in i.value for i in at.sidebar.info)
    assert not any(b.label == "Index PDF" for b in at.sidebar.button)  # the agent embeds; no uploads in the demo

    send(at, "prophase, metaphase, anaphase, telophase")  # a full agent turn works on the sample book
    assert "ast-result" in page_html(at)


def test_lite_demo_preloads_the_sample_book_and_says_progress_is_temporary(gemini, monkeypatch):
    monkeypatch.setenv("STUDY_TUTOR_DEMO", "1")
    lite_book()  # a book saved on the server's disk is ignored in the public demo
    at = run("app_lite.py")
    assert at.session_state["index"].source == "RubyNotesForProfessionals.pdf"
    assert at.session_state["index"].has_vectors
    assert any("progress resets" in i.value and config.AGENT_DEMO_URL in i.value for i in at.sidebar.info)


def test_outside_demo_mode_the_saved_book_loads_and_no_demo_note(gemini):
    lite_book()
    at = run("app_lite.py")
    assert at.session_state["index"].source == "bio.pdf" and not at.sidebar.info
    assert not any("for this session only" in c.value for c in at.sidebar.caption)  # server key in use


@pytest.mark.parametrize("app", ["app_lite.py", "app.py"])
def test_unconfigured_sign_in_shows_the_setup_guide(gemini, monkeypatch, app):
    monkeypatch.setattr(auth, "auth_status", lambda: (False, ["client_id"]))
    at = run(app)
    assert "Set up Google sign-in" in page_html(at) and "`client_id`" in at.warning[0].value
    assert not at.chat_input


@pytest.mark.parametrize("app", ["app_lite.py", "app.py"])
def test_signed_out_user_sees_the_login_screen(gemini, monkeypatch, app):
    monkeypatch.setattr(auth, "_identity", lambda: None)
    at = run(app)
    assert at.button(key="login_btn") and not at.chat_input and not at.sidebar.button
    html = page_html(at)  # the first screen a visitor (and the hosted preview) sees shows the agent at work
    assert "An AI agent you can watch" in html and "search_textbook(" in html and "log_attempt(" in html
    assert any(auth.REPO_URL in c.value for c in at.caption)


def test_progress_from_before_sign_in_is_claimed_once(gemini):
    legacy = progress_store.PROGRESS_DIR / "bio-pdf.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps({"weak_concepts": ["osmosis"], "mastered_concepts": [], "history": []}))
    lite_book()
    at = run("app_lite.py")
    assert user_progress()["weak_concepts"] == ["osmosis"]
    assert any("earlier progress" in t.value for t in at.toast)


# ---------- lite app ----------


def test_lite_without_a_book_asks_for_an_upload(gemini):
    at = run("app_lite.py")
    assert "Let’s get you set up" in page_html(at) and at.chat_input[0].disabled
    assert any("No textbook indexed yet" in c.value for c in at.sidebar.caption)


def test_lite_home_view_shows_full_header_stats_and_quick_starts(gemini):
    lite_book()
    at = run("app_lite.py")
    html = page_html(at)
    assert "ast-title" in html and "ast-stats" in html and "ast-compact" not in html
    assert "Good " in html and "Ann" in html and "Keyword · BM25 only" in html
    assert at.button(key="qs_0") and not at.chat_input[0].disabled


def test_lite_graded_turn_shows_banner_compact_header_panels_and_saves_progress(gemini):
    lite_book()
    at = send(run("app_lite.py"), "two phases")
    html = page_html(at)
    assert "ast-result fail" in html and "Not quite" in html and "“mitosis” added to Needs review" in html
    assert "ast-compact" in html and "ast-title" not in html and "ast-stats" not in html
    labels = expander_labels(at)
    assert any(lab.startswith("🔎 Retrieved context") for lab in labels)
    assert any(lab.startswith("🧭 Agent trace · 1 model call") for lab in labels)
    assert user_progress()["weak_concepts"] == ["mitosis"]
    assert gemini.models.gen_calls == ["gemini-3.5-flash-lite"]  # exactly one LLM call


def test_lite_quick_start_button_starts_a_turn(gemini):
    lite_book()
    gemini.models.reply = TutorReply(graded_answer=False, concept="", passed=False, message="Here's one: what is ATP?")
    at = run("app_lite.py")
    at.button(key="qs_0").click().run()
    assert not at.exception
    assert "Quiz me on an important concept" in page_html(at) and "what is ATP?" in page_html(at)
    assert "ast-result" not in page_html(at) and user_progress()["history"] == []  # nothing graded


def test_lite_reports_failure_and_keeps_the_conversation_clean(gemini):
    lite_book()
    gemini.models.gen_errors = {m: api_error(503) for m in ("gemini-3.5-flash-lite", "gemini-3.5-flash")}
    at = send(run("app_lite.py"), "two phases")
    assert any("overloaded" in e.value and "wasn't lost" in e.value for e in at.error)
    assert at.session_state["messages"] == []


def test_lite_new_chat_and_reset_progress(gemini):
    lite_book()
    at = send(run("app_lite.py"), "two phases")
    assert len(at.session_state["messages"]) == 2
    at.button(key="confirm_reset").click().run()
    assert user_progress() == {"weak_concepts": [], "mastered_concepts": [], "history": []}
    next(b for b in at.sidebar.button if b.label == "Start new chat").click().run()
    assert at.session_state["messages"] == [] and "ast-title" in page_html(at)


def test_lite_shows_hybrid_mode_when_vectors_match(gemini):
    lite_book()
    vector_book()
    at = send(run("app_lite.py"), "four phases of mitosis")
    assert "Hybrid · BM25 + vectors" in page_html(at)
    assert at.session_state["messages"][-1]["meta"]["mode"] == "hybrid"


# ---------- agentic app ----------


def test_agent_home_view(gemini):
    vector_book()
    at = run("app.py")
    html = page_html(at)
    assert "ast-title" in html and "Dense · Gemini vectors" in html and at.button(key="qs_0")


def test_agent_header_lists_every_tool_after_the_agent(gemini):
    """The header must match the real tools, and show the agent driving them (not a fixed pipeline)."""
    import re

    from study_tutor.agent.tutor import make_tools

    vector_book()
    nodes = re.findall(r'class="ast-node[^"]*">([^<]+)</span>', page_html(run("app.py")))
    labels = [n.split(" ", 1)[1] for n in nodes]
    tools = [f"{t.__name__}()" for t in make_tools(None, lambda: None)]
    assert labels[labels.index("Gemini agent") + 1 :] == tools


def test_agent_turn_logs_via_tool_and_shows_banner_and_trace(gemini):
    vector_book()
    at = send(run("app.py"), "prophase, metaphase, anaphase, telophase")
    html = page_html(at)
    assert "ast-result pass" in html and "Correct" in html and "ast-compact" in html
    assert any(
        lab.rsplit(" · ", 1)[0] == "🧭 Agent trace · 3 model calls · 2 tool calls" for lab in expander_labels(at)
    )
    meta = at.session_state["messages"][-1]["meta"]
    assert meta["logged"] == "mitosis" and meta["passed"] is True and meta["model"] == config.CHAT_MODEL
    assert user_progress()["mastered_concepts"] == ["mitosis"]


def test_agent_question_without_a_grade_has_no_banner(gemini):
    vector_book()
    gemini.grade = None  # the model only searched and answered
    at = send(run("app.py"), "what is mitosis?")
    assert "ast-result" not in page_html(at) and "logged" not in at.session_state["messages"][-1]["meta"]


def test_agent_fallback_is_badged(gemini, monkeypatch):
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "backup-model")
    vector_book()
    gemini.fail = {config.CHAT_MODEL: api_error(503)}
    at = send(run("app.py"), "four phases")
    assert at.session_state["messages"][-1]["meta"]["model"] == "backup-model"
    assert f"fallback from {config.CHAT_MODEL}" in page_html(at)


def test_agent_failure_keeps_the_trace_for_debugging(gemini, monkeypatch):
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "backup-model")
    vector_book()
    gemini.fail = {config.CHAT_MODEL: api_error(503), "backup-model": api_error(503)}
    at = send(run("app.py"), "four phases")
    last = at.session_state["messages"][-1]
    assert "overloaded" in last["content"]
    assert last["meta"]["trace"]["counts"]["fallback"] == 1
    assert any(lab.startswith("🧭 Agent trace") for lab in expander_labels(at))


def test_agent_new_chat_clears_the_gemini_history_too(gemini):
    vector_book()
    at = send(run("app.py"), "four phases")
    next(b for b in at.sidebar.button if b.label == "Start new chat").click().run()
    assert at.session_state["messages"] == [] and at.session_state["history"] == []


# ---------- grounding in the UI ----------


def badges(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown if "-badge[" in m.value)


def test_lite_flags_a_citation_to_a_page_that_was_never_retrieved(gemini):
    lite_book()
    gemini.models.reply = TutorReply(
        graded_answer=False,
        concept="",
        passed=False,
        message="Four phases (p. 10), as also shown (p. 77).\n\nWhat comes first?",
    )
    at = send(run("app_lite.py"), "what are the phases of mitosis")
    b = badges(at)
    assert ":red-badge[⚠️ p. 77 · not in sources]" in b and ":violet-badge[📄 p. 10]" in b
    assert "1 unverified citation" in b


def test_agent_citations_are_verified_against_search_results(gemini):
    vector_book()
    at = send(run("app.py"), "four phases")
    meta = at.session_state["messages"][-1]["meta"]
    assert meta["citations"] == {"cited": [10], "unsupported": []} and 10 in meta["allowed_pages"]
    assert "✅ 1 citation verified" in badges(at)


def test_new_chat_forgets_retrieved_pages(gemini):
    vector_book()
    at = send(run("app.py"), "four phases")
    assert at.session_state["source_pages"]
    next(b for b in at.sidebar.button if b.label == "Start new chat").click().run()
    assert at.session_state["source_pages"] == set()


# ---------- spaced repetition in the UI ----------


def sidebar_html(at: AppTest) -> str:
    return " ".join(m.value for m in at.sidebar.markdown)


@pytest.mark.parametrize("app, book", [("app_lite.py", lite_book), ("app.py", vector_book)])
def test_due_reviews_show_in_sidebar_stats_and_quick_start(gemini, app, book):
    book()
    progress_store.record_attempt("mitosis", False, book="bio.pdf", user=USER.email)
    at = run(app)
    side = sidebar_html(at)
    assert "1 due now" in side and "mitosis" in side and "due today" in side
    assert "Due for review" in page_html(at) and "Today’s reviews (1)" in page_html(at)
    at.button(key="qs_0").click().run()
    assert not at.exception and "Start my review session" in page_html(at)


def test_all_caught_up_when_nothing_is_due(gemini):
    lite_book()
    progress_store.record_attempt("mitosis", True, book="bio.pdf", user=USER.email)  # next review tomorrow
    at = run("app_lite.py")
    side = sidebar_html(at)
    assert "All caught up" in side and "<b>1</b> tomorrow" in side
    assert "Today’s reviews" not in page_html(at)
