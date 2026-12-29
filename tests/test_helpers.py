"""Small units: user-facing error text, model fallback edge cases, sign-in helpers, UI helpers."""

from types import SimpleNamespace

import pytest
from google import genai

from study_tutor import auth
from study_tutor.llm import gemini_client
from study_tutor.llm.gemini_client import candidate_models, friendly_error, generate_with_fallback
from study_tutor.ui import components as ui
from tests.conftest import FakeModels, api_error

# ---------- gemini_client ----------


@pytest.mark.parametrize(
    "code, expected",
    [
        (503, "overloaded"),
        (429, "Rate limit"),
        (404, "Model not available"),
        (400, "Gemini API error 400"),
    ],
)
def test_friendly_error_messages(code, expected):
    assert expected in friendly_error(api_error(code, "boom"))


def test_friendly_error_for_non_api_errors():
    assert friendly_error(ValueError("bad")) == "Unexpected error: bad"


def test_make_client_returns_a_real_client():
    assert isinstance(gemini_client.make_client(api_key="offline", attempts=2), genai.Client)


def test_candidate_models_dedupes_and_reads_env(monkeypatch):
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", " b , a ,, b")
    assert candidate_models("a") == ["a", "b"]


def test_generate_with_fallback_raises_last_error_when_every_model_fails():
    models = FakeModels()
    models.gen_errors = {"a": api_error(503), "b": api_error(429)}
    with pytest.raises(Exception) as exc:
        generate_with_fallback(SimpleNamespace(models=models), ["a", "b"], "hi")
    assert exc.value.code == 429 and models.gen_calls == ["a", "b"]


def test_generate_with_fallback_does_not_fall_back_on_client_errors():
    models = FakeModels()
    models.gen_errors = {"a": api_error(400)}
    with pytest.raises(Exception) as exc:
        generate_with_fallback(SimpleNamespace(models=models), ["a", "b"], "hi")
    assert exc.value.code == 400 and models.gen_calls == ["a"]  # a bad request won't succeed elsewhere


def test_generate_with_fallback_needs_models():
    with pytest.raises(ValueError):
        generate_with_fallback(SimpleNamespace(models=FakeModels()), [], "hi")


# ---------- auth ----------

GOOD = {
    "redirect_uri": "http://localhost:8501/oauth2callback",
    "cookie_secret": "s3cret",
    "client_id": "123.apps.googleusercontent.com",
    "client_secret": "abc",
    "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration",
}


@pytest.mark.parametrize(
    "secrets, ok, missing",
    [
        ({"auth": GOOD}, True, []),
        ({"auth": {**GOOD, "client_id": "YOUR_CLIENT_ID"}}, False, ["client_id"]),
        ({"auth": {**GOOD, "cookie_secret": "PASTE_A_RANDOM_STRING"}}, False, ["cookie_secret"]),
        ({"auth": {k: v for k, v in GOOD.items() if k != "client_secret"}}, False, ["client_secret"]),
        ({}, False, list(auth._REQUIRED)),
    ],
)
def test_auth_status_flags_missing_and_placeholder_secrets(monkeypatch, secrets, ok, missing):
    monkeypatch.setattr(auth.st, "secrets", secrets)
    assert auth.auth_status() == (ok, missing)


def test_auth_status_without_any_secrets_file(monkeypatch):
    class NoFile:
        def get(self, key):
            raise FileNotFoundError("no secrets.toml")

    monkeypatch.setattr(auth.st, "secrets", NoFile())
    assert auth.auth_status() == (False, list(auth._REQUIRED))


@pytest.mark.parametrize(
    "name, email, initials, first",
    [
        ("Ann Lee", "ann@example.com", "AL", "Ann"),
        ("ann maria lee", "a@x.io", "AM", "ann"),
        ("", "zed@example.com", "Z", "zed"),
    ],
)
def test_current_user_initials_and_first_name(name, email, initials, first):
    u = auth.CurrentUser(email=email, name=name)
    assert (u.initials, u.first_name) == (initials, first)


# ---------- ui helpers ----------


def test_duration_formatting():
    assert [ui._dur(x) for x in (0.2, 12.4, 999, 1530)] == ["<1 ms", "12 ms", "999 ms", "1.5 s"]


def test_ring_clamps_and_escapes_its_label():
    svg = ui._ring(140, label="<b>")
    assert 'stroke-dasharray="100.0 100"' in svg and "&lt;b&gt;" in svg and "<b>" not in svg


def test_greeting_uses_first_name():
    assert ui._greeting("Ann").endswith(", Ann 👋") and ui._greeting(None).endswith("👋")


def test_trace_lines_escape_tool_output_from_the_textbook():
    step = {
        "kind": "tool",
        "name": "search_textbook",
        "detail": {"args": "query='<img src=x>'", "result": "[Page 3] <script>alert(1)</script>", "pages": [3]},
    }
    title, lines = ui._trace_lines(step)
    html_out = " ".join(lines)
    assert title == "search_textbook()" and "<script>" not in html_out and "&lt;script&gt;" in html_out
    assert "&lt;img" in html_out and "p. 3" in html_out


def test_trace_lines_for_each_step_kind():
    llm = ui._trace_lines({"kind": "llm", "name": "gemini-x", "detail": {"decision": "call log_attempt()"}})
    assert llm == ("Gemini · gemini-x", ["→ call log_attempt()"])
    ret = ui._trace_lines(
        {"kind": "retrieve", "name": "Retrieve", "detail": {"query": "q", "mode": "hybrid", "pages": []}}
    )
    assert "hybrid BM25 + vectors · no passages" in ret[1][1]
    fb = ui._trace_lines({"kind": "fallback", "name": "a → b", "detail": {"failed": "a", "to": "b", "error": "503"}})
    assert fb[1] == ["a returned 503, retrying on b"]  # the error isn't repeated on a second line


def test_mix_counts_which_retriever_found_each_chunk():
    hits = [
        {"bm25_rank": 1, "dense_rank": 2},
        {"bm25_rank": 2, "dense_rank": None},
        {"bm25_rank": None, "dense_rank": 1},
    ]
    out = ui._mix(hits)
    assert "both retrievers · 1" in out and "keyword (BM25) only · 1" in out and "vectors only · 1" in out


def test_trace_shows_the_graders_reasoning_before_its_verdict():
    title, lines = ui._trace_lines(
        {
            "kind": "llm",
            "name": "gemini-x",
            "detail": {
                "decision": "graded “hash merge”: incorrect",
                "check": "p. 85 says <hash2> wins; the student said hash1.",
            },
        }
    )
    assert lines[0] == "reasoning: p. 85 says &lt;hash2&gt; wins; the student said hash1."
    assert lines[1].startswith("→ graded")
