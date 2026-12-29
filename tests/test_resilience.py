"""Rate limiting, retry-delay parsing, model fallback — the 'busy Gemini' behaviour."""

from types import SimpleNamespace

import numpy as np
import pytest
from google.genai import errors

from study_tutor.llm import gemini_client as gc
from study_tutor.retrieval import rag
from tests.conftest import api_error

RETRY_INFO = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "27s"}]


@pytest.fixture
def fake_clock(monkeypatch):
    clock = {"t": 0.0, "sleeps": []}
    monkeypatch.setattr(rag.time, "monotonic", lambda: clock["t"])

    def sleep(s):
        clock["sleeps"].append(round(s, 2))
        clock["t"] += s
    monkeypatch.setattr(rag.time, "sleep", sleep)
    return clock


def test_rate_limiter_waits_for_window(fake_clock):
    lim = rag.RateLimiter(100)
    lim.acquire(60)
    lim.acquire(60)  # would exceed 100/min -> must wait for the first batch to expire
    assert fake_clock["sleeps"] and fake_clock["sleeps"][0] == pytest.approx(60.05)


def test_try_acquire_never_blocks():
    lim = rag.RateLimiter(10)
    assert lim.try_acquire(10) and not lim.try_acquire(1)


def test_retry_delay_parsed_from_retryinfo_and_message():
    assert rag._retry_delay(api_error(429, details=RETRY_INFO)) == 27.0
    assert rag._retry_delay(api_error(429, "Please retry in 12.5s.")) == 12.5
    assert rag._retry_delay(api_error(429, "no hint")) is None


def test_embed_retries_429_honouring_server_delay(fake_clock):
    calls = {"n": 0}

    def embed_content(model, contents, config):
        calls["n"] += 1
        if calls["n"] == 1:
            raise api_error(429, details=RETRY_INFO)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0] + [0.0] * 766)])

    vecs = rag.embed_texts(SimpleNamespace(models=SimpleNamespace(embed_content=embed_content)), ["x"], "RETRIEVAL_QUERY")
    assert 28.0 in fake_clock["sleeps"]                       # 27s + 1s safety margin
    assert np.isclose(np.linalg.norm(vecs[0]), 1.0)           # vectors are L2-normalized


def test_non_blocking_embed_fails_fast(monkeypatch):
    monkeypatch.setattr(rag, "_LIMITER", rag.RateLimiter(1))
    rag._LIMITER.try_acquire(1)
    with pytest.raises(rag.RateLimited):
        rag.embed_texts(SimpleNamespace(models=None), ["x"], "RETRIEVAL_QUERY", block=False)


def test_resumable_indexing_skips_finished_batches(fake_client, monkeypatch):
    chunks = [{"page": i, "text": f"chunk {i}"} for i in range(120)]
    monkeypatch.setattr(rag, "EMBED_BATCH_SIZE", 50)
    models = fake_client.models
    original = models.embed_content
    state = {"calls": 0}

    def flaky(model, contents, config):
        state["calls"] += 1
        if state["calls"] == 2:
            raise api_error(400, "bad request")  # non-retryable: aborts after batch 1
        return original(model, contents, config)
    models.embed_content = flaky
    with pytest.raises(errors.APIError):
        rag.embed_chunks(fake_client, chunks, "book.pdf")
    calls = []

    def counting(model, contents, config):
        calls.append(len(contents))
        return original(model, contents, config)
    models.embed_content = counting
    index = rag.embed_chunks(fake_client, chunks, "book.pdf")
    assert calls == [50, 20] and len(index) == 120             # batch 1 came from the checkpoint
    assert not rag.CHECKPOINT_FILE.exists()


def test_generate_falls_back_to_next_model(fake_client):
    fake_client.models.gen_errors = {"model-a": api_error(503)}
    fake_client.models.reply = SimpleNamespace(model_dump_json=lambda: "{}")
    _, used = gc.generate_with_fallback(fake_client, ["model-a", "model-b"], "hi")
    assert used == "model-b" and fake_client.models.gen_calls == ["model-a", "model-b"]


@pytest.mark.parametrize("code", [404, 429, 500, 503, 504])
def test_fallback_codes(fake_client, code):
    fake_client.models.gen_errors = {"a": api_error(code)}
    fake_client.models.reply = SimpleNamespace(model_dump_json=lambda: "{}")
    assert gc.generate_with_fallback(fake_client, ["a", "b"], "hi")[1] == "b"


def test_client_errors_are_not_swallowed(fake_client):
    fake_client.models.gen_errors = {"a": api_error(400)}
    with pytest.raises(errors.APIError):
        gc.generate_with_fallback(fake_client, ["a", "b"], "hi")


def test_chat_history_untouched_when_all_models_fail():
    class Chat:
        def send_message(self, msg):
            raise api_error(503)
    client = SimpleNamespace(chats=SimpleNamespace(create=lambda model, config, history: Chat()))
    history = ["turn-1"]
    with pytest.raises(errors.APIError):
        gc.send_with_fallback(client, "a", None, history, "q")
    assert history == ["turn-1"]
