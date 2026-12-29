"""Agent evaluation harness: case generation, one turn per tutor, metrics, report, resume."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from evaluation import agent_eval as ev
from study_tutor.agent.lite_tutor import TutorReply
from study_tutor.learning import progress_store
from study_tutor.retrieval import rag
from study_tutor.retrieval.hybrid import HybridIndex
from tests.conftest import CHUNKS, FakeModels, ScriptedChat, api_error, unit

CASE_OK = {
    "id": "0-correct",
    "chunk": 0,
    "page": 10,
    "question": "What does mitosis produce?",
    "answer": "two identical daughter cells",
    "label": True,
}
CASE_BAD = {
    "id": "0-wrong",
    "chunk": 0,
    "page": 10,
    "question": "What does mitosis produce?",
    "answer": "four different gametes",
    "label": False,
}


def test_build_cases_makes_a_correct_and_a_wrong_case_per_passage(monkeypatch):
    monkeypatch.setattr(ev, "MIN_CHUNK_CHARS", 10)
    idx = HybridIndex(chunks=CHUNKS, source="bio.pdf")
    g = ev.GeneratedCase
    generated = [
        g(id=0, question="Q0?", correct_answer="right", wrong_answer="wrong"),
        g(id=0, question="dup?", correct_answer="x", wrong_answer="y"),  # duplicate id
        g(id=99, question="Q?", correct_answer="a", wrong_answer="b"),  # not in batch
        g(id=1, question="Q1?", correct_answer="", wrong_answer="b"),
    ]  # incomplete
    client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda model, contents, config: SimpleNamespace(parsed=generated, text="")
        )
    )
    cases = ev.build_cases(client, idx, n=4)
    assert [(c["id"], c["label"], c["answer"]) for c in cases] == [
        ("0-correct", True, "right"),
        ("0-wrong", False, "wrong"),
    ]
    assert cases[0]["page"] == 10 and cases[0]["label_source"] == "generated"


class Gemini:
    """Fake client: lite gets a structured grade; the agent searches, then logs a grade."""

    def __init__(self):
        self.models = FakeModels({"mitosis": 0, "daughter": 0, "gamete": 2})
        self.models.reply = TutorReply(graded_answer=True, concept="mitosis", passed=True, message="Right (p. 10).")
        self.chats = SimpleNamespace(create=lambda model, config, history: self._chat())

    def _chat(self):
        chat = ScriptedChat(
            [[("search_textbook", {"query": "what mitosis produces"})], None, "See (p. 10) and (p. 77)."]
        )
        send = chat.send_message

        def send_message(message):  # grade depends on the student's answer (the first message)
            if isinstance(message, str):
                chat.script[1] = [("log_attempt", {"concept": "mitosis", "passed": "identical" in message})]
            return send(message)

        chat.send_message = send_message
        return chat


def _vector_index():
    return rag.TextbookIndex(chunks=CHUNKS, embeddings=np.stack([unit(i) for i in range(4)]), source="bio.pdf")


def test_lite_case_reports_the_structured_grade():
    r = ev.run_lite_case(Gemini(), HybridIndex(chunks=CHUNKS, source="bio.pdf"), CASE_OK)
    assert r["graded"] and r["passed"] is True and r["concept"] == "mitosis"
    assert r["llm_calls"] == 1 and r["citations"] == {"cited": [10], "unsupported": []}


def test_agent_case_uses_what_log_attempt_recorded_and_never_touches_real_progress():
    real = progress_store.progress_path("bio.pdf")
    ok = ev.run_agent_case(Gemini(), _vector_index(), CASE_OK)
    bad = ev.run_agent_case(Gemini(), _vector_index(), CASE_BAD)
    assert ok["passed"] is True and bad["passed"] is False
    assert ok["log_calls"] == 1 and ok["searched_first"] and ok["tool_calls"] == 2 and ok["llm_calls"] == 3
    assert ok["citations"]["unsupported"] == [77]  # p. 77 was never retrieved
    assert not real.exists() and progress_store.PROGRESS_DIR.name == "progress"  # restored afterwards


def _run(label, passed, graded=True, cited=(10,), bad=(), **extra):
    return {
        "id": f"c{label}{passed}",
        "label": label,
        "result": {
            "graded": graded,
            "passed": passed if graded else None,
            "citations": {"cited": list(cited), "unsupported": list(bad)},
            "llm_calls": 1,
            "tool_calls": 0,
            "latency_s": 1.0,
            **extra,
        },
    }


def test_summary_metrics():
    runs = [
        _run(True, True),
        _run(True, False),
        _run(False, True, bad=(9,)),
        _run(False, False, cited=()),
        {"id": "e", "label": True, "error": "busy"},
    ]
    s = ev.summarize(runs)
    assert s["cases"] == 5 and s["errors"] == 1
    assert s["grading_accuracy"] == 0.5 and s["false_pass_rate"] == 0.5 and s["false_fail_rate"] == 0.5
    assert s["cited_rate"] == 0.75 and s["citation_validity"] == 0.6667 and "logged_exactly_once" not in s


def test_summary_agent_tool_metrics():
    runs = [
        _run(True, True, log_calls=1, searched_first=True),
        _run(False, None, graded=False, log_calls=0, searched_first=True),
    ]
    s = ev.summarize(runs)
    assert s["logged_exactly_once"] == 0.5 and s["searched_before_grading"] == 1.0 and s["graded_rate"] == 0.5


def test_report_lists_misgraded_cases():
    runs = {"lite": [{**_run(True, True), "id": "0-correct"}, {**_run(False, True), "id": "0-wrong"}]}
    md = ev.to_markdown({"lite": ev.summarize(runs["lite"])}, runs, [CASE_OK, CASE_BAD], "bio.pdf")
    assert "| Grading accuracy | 50% |" in md and "| False passes (wrong → “correct”) | 100% |" in md
    assert "## Misgraded by Lite" in md and "| 0-wrong | 10 | wrong | correct | – | four different gametes |" in md


DAILY = [
    {
        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
        "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}],
    }
]
MINUTE = [
    {
        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
        "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}],
    }
]


def test_per_minute_limit_waits_once_then_retries(tmp_path, monkeypatch):
    attempts, slept = [], []

    def limited(client, index, case):
        attempts.append(case["id"])
        if attempts.count(case["id"]) == 1:
            raise api_error(429, details=MINUTE)
        return _ok_result(case)

    monkeypatch.setattr(ev, "run_lite_case", limited)
    monkeypatch.setattr(ev.time, "sleep", slept.append)
    out = ev.run_all(None, [CASE_OK, CASE_BAD], ["lite"], None, None, runs_file=tmp_path / "r.json")
    assert all("result" in r for r in out["lite"]) and slept == [ev.RATE_LIMIT_WAIT] * 2


def test_still_limited_after_waiting_stops_the_run_and_keeps_results(tmp_path, monkeypatch):
    calls = []

    def limited(client, index, case):
        calls.append(case["id"])
        if case["id"] == "0-wrong":
            raise api_error(429)
        return _ok_result(case)

    monkeypatch.setattr(ev, "run_lite_case", limited)
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)
    f = tmp_path / "r.json"
    with pytest.raises(ev.QuotaExhausted):
        ev.run_all(
            None, [CASE_OK, CASE_BAD, {**CASE_OK, "id": "1-correct"}], ["lite", "agent"], None, None, runs_file=f
        )
    assert calls == ["0-correct", "0-wrong", "0-wrong"]  # stopped: 1-correct and the agent never ran
    saved = json.loads(f.read_text())["lite"]
    assert sorted("result" in r for r in saved.values()) == [False, True]


def test_daily_quota_stops_immediately_without_waiting(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(ev, "run_lite_case", lambda c, i, case: (_ for _ in ()).throw(api_error(429, details=DAILY)))
    monkeypatch.setattr(ev.time, "sleep", slept.append)
    with pytest.raises(ev.QuotaExhausted, match="midnight Pacific"):
        ev.run_all(None, [CASE_OK, CASE_BAD], ["lite"], None, None, runs_file=tmp_path / "r.json")
    assert slept == []


def test_quota_kind_and_message():
    from study_tutor.llm.gemini_client import friendly_error, quota_kind

    assert quota_kind(api_error(429, details=DAILY)) == "daily"
    assert quota_kind(api_error(429, details=MINUTE)) == "per-minute"
    assert quota_kind(api_error(429)) is None and quota_kind(api_error(503)) is None
    assert "resets at midnight Pacific" in friendly_error(api_error(429, details=DAILY))
    assert "Wait a minute" in friendly_error(api_error(429, details=MINUTE))


def test_contents_and_index_pages_are_not_sampled():
    toc = (
        "Chapter 8: Comments 22 ............................ "
        "Section 8.1: Single & Multiple line comments 22 ........................ " * 4
    )
    assert rag.is_navigation_page(toc) and not rag.is_navigation_page(CHUNKS[0]["text"] * 5)
    code = "a = [1, 1, 2, 3, 4, 4, 5] a.uniq #=> [1, 2, 3, 4, 5] (1...10).each { |i| puts i } # 1 2 3 ... 9 " * 5
    assert not rag.is_navigation_page(code)  # numbers and Ruby ranges are real content
    idx = HybridIndex(chunks=[{"page": 1, "text": toc}, {"page": 9, "text": CHUNKS[0]["text"] * 6}], source="b.pdf")
    assert ev.sample_chunks(idx, 5) == [1]


def _ok_result(case):
    return {
        "graded": True,
        "passed": case["label"],
        "citations": {"cited": [], "unsupported": []},
        "llm_calls": 1,
        "tool_calls": 0,
        "latency_s": 0.1,
    }


def test_run_all_caches_results_and_retries_errors(tmp_path, monkeypatch):
    calls = []

    def flaky(client, index, case):
        calls.append(case["id"])
        if len(calls) == 1:
            raise api_error(503)
        return _ok_result(case)

    monkeypatch.setattr(ev, "run_lite_case", flaky)
    f = tmp_path / "runs.json"
    first = ev.run_all(None, [CASE_OK, CASE_BAD], ["lite"], None, None, runs_file=f)
    assert "error" in first["lite"][0] and "result" in first["lite"][1]
    second = ev.run_all(None, [CASE_OK, CASE_BAD], ["lite"], None, None, runs_file=f)
    assert all("result" in r for r in second["lite"]) and calls == ["0-correct", "0-wrong", "0-correct"]


def test_editing_one_case_reruns_only_that_case(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ev, "run_lite_case", lambda c, i, case: calls.append(case["id"]) or _ok_result(case))
    f = tmp_path / "runs.json"
    ev.run_all(None, [CASE_OK, CASE_BAD], ["lite"], None, None, runs_file=f)
    edited = {**CASE_BAD, "answer": "a reworded wrong answer"}  # same id, new content
    out = ev.run_all(None, [CASE_OK, edited], ["lite"], None, None, runs_file=f)
    assert calls == ["0-correct", "0-wrong", "0-wrong"] and len(out["lite"]) == 2


def test_fresh_reruns_only_the_selected_systems(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ev, "run_lite_case", lambda c, i, case: calls.append("lite") or _ok_result(case))
    monkeypatch.setattr(ev, "run_agent_case", lambda c, i, case: calls.append("agent") or _ok_result(case))
    f = tmp_path / "runs.json"
    ev.run_all(None, [CASE_OK], ["lite", "agent"], None, None, runs_file=f)
    ev.run_all(None, [CASE_OK], ["lite"], None, None, fresh=True, runs_file=f)
    out = ev.run_all(None, [CASE_OK], ["lite", "agent"], None, None, runs_file=f)
    assert calls == ["lite", "agent", "lite"] and set(out) == {"lite", "agent"}  # agent result kept


def test_case_key_tracks_content_not_key_order():
    assert ev.case_key(CASE_OK) == ev.case_key(dict(reversed(list(CASE_OK.items()))))
    assert ev.case_key(CASE_OK) != ev.case_key({**CASE_OK, "label": False})
    assert ev.case_key(CASE_OK).startswith("0-correct#")


def test_runs_record_reply_pages_and_whether_the_source_was_found():
    r = ev.run_lite_case(Gemini(), HybridIndex(chunks=CHUNKS, source="bio.pdf"), CASE_OK)
    assert r["reply"] == "Right (p. 10)." and r["source_retrieved"] and 10 in r["pages"]
    a = ev.run_agent_case(Gemini(), _vector_index(), CASE_OK)
    assert a["source_retrieved"] and a["pages"] and a["reply"].startswith("See (p. 10)")


def test_latency_is_the_median_so_one_quota_stall_does_not_dominate():
    runs = [{**_run("correct", True, latency_s=t), "id": f"{i}-correct"} for i, t in enumerate([5.0, 6.0, 7.0, 553.0])]
    assert ev.summarize(runs)["median_latency_s"] == 6.5
