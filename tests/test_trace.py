import json
from types import SimpleNamespace

import numpy as np
from google import genai
from google.genai import types

from study_tutor.agent import lite_tutor, tutor
from study_tutor.agent.lite_tutor import TutorReply
from study_tutor.agent.tracing import Tracer
from study_tutor.retrieval.hybrid import HybridIndex
from tests.conftest import CHUNKS, ScriptedChat, api_error, unit


def test_wrapped_tools_keep_the_same_gemini_declaration():
    client = genai.Client(api_key="offline")
    for raw, wrapped in zip(
        tutor.make_tools(client, lambda: None),
        tutor.make_tools(client, lambda: None, tracer=Tracer()),
        strict=True,  # same number of tools with and without tracing
    ):
        a = types.FunctionDeclaration.from_callable(client=client._api_client, callable=raw)
        b = types.FunctionDeclaration.from_callable(client=client._api_client, callable=wrapped)
        assert a.model_dump() == b.model_dump()


def test_gaps_between_tool_calls_become_labelled_model_calls():
    tr = Tracer()
    start = tr.now_ms()
    tr.wrap_tool(lambda query: f"[Page 10] about {query}\n\n[Page 31] more")(query="mitosis")
    tr.fill_llm_gaps(start, tr.now_ms() + 5, "gemini-x")
    steps = tr.to_dict()["steps"]
    assert [s["kind"] for s in steps] == ["llm", "tool", "llm"]
    assert steps[0]["detail"]["decision"] == "call <lambda>()"
    assert steps[2]["detail"]["decision"] == "final reply"
    assert steps[1]["detail"]["pages"] == [10, 31] and "query='mitosis'" in steps[1]["detail"]["args"]


def _agent_client(fail=()):
    usage = SimpleNamespace(prompt_token_count=900, candidates_token_count=120, total_token_count=1020)

    def create(model, config, history):
        assert config.automatic_function_calling.disable  # the app runs the tool loop itself
        if model in fail:
            return SimpleNamespace(send_message=lambda m: (_ for _ in ()).throw(api_error(503)))
        return ScriptedChat(
            [
                [("search_textbook", {"query": "mitosis phases"})],
                [("log_attempt", {"concept": "mitosis", "passed": True})],
                "Correct (p. 10).",
            ],
            usage=usage,
        )

    return SimpleNamespace(chats=SimpleNamespace(create=create))


def test_agent_turn_trace_records_model_calls_tools_and_tokens():
    idx = HybridIndex(chunks=CHUNKS, source="bio.pdf")
    tr = Tracer()
    client = _agent_client()
    tools = tutor.make_tools(client, lambda: idx, user="ann@example.com", tracer=tr)
    text, _, model = tutor.run_turn(client, [], "four phases", tools, "bio.pdf", user="ann@example.com", tracer=tr)
    t = tr.to_dict()
    assert text == "Correct (p. 10)." and model == tutor.CHAT_MODEL
    assert [s["kind"] for s in t["steps"]] == ["llm", "tool", "llm", "tool", "llm"]
    assert t["counts"] == {"llm": 3, "tool": 2, "fallback": 0}
    assert t["usage"] == {"prompt": 900, "output": 120, "total": 1020}
    assert "MASTERED" in t["steps"][3]["detail"]["result"]
    json.dumps(t)  # must be storable in session state


def test_agent_trace_shows_fallback_and_which_model_failed(monkeypatch):
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "backup-model")
    tr = Tracer()
    client = _agent_client(fail=[tutor.CHAT_MODEL])
    tools = tutor.make_tools(client, lambda: HybridIndex(chunks=CHUNKS, source="bio.pdf"), tracer=tr)
    _, _, model = tutor.run_turn(client, [], "hi", tools, "bio.pdf", tracer=tr)
    steps = tr.to_dict()["steps"]
    assert model == "backup-model"
    assert steps[0]["kind"] == "llm" and not steps[0]["ok"] and steps[0]["name"] == tutor.CHAT_MODEL
    assert steps[1]["kind"] == "fallback" and steps[1]["detail"]["error"] == "503"
    assert {s["name"] for s in steps[2:] if s["kind"] == "llm"} == {"backup-model"}


def test_lite_turn_trace_has_each_pipeline_stage(fake_client):
    idx = HybridIndex(chunks=CHUNKS, source="bio.pdf", embeddings=np.stack([unit(i) for i in range(4)]))
    fake_client.models.reply = TutorReply(
        graded_answer=True,
        concept="mitosis",
        check="p. 10 says four phases; the student said two.",
        passed=False,
        message="No (p. 10).",
    )
    fake_client.models.gen_errors["gemini-3.5-flash-lite"] = api_error(503)
    res = lite_tutor.run_turn(
        fake_client, idx, {"weak_concepts": [], "mastered_concepts": [], "history": []}, [], "quiz me on mitosis"
    )
    steps = res.trace["steps"]
    assert [s["kind"] for s in steps] == ["retrieve", "event", "retrieve", "augment", "llm", "fallback", "llm", "event"]
    assert steps[-1]["name"] == "Citation check" and steps[-1]["ok"]  # "(p. 10)" was retrieved
    assert steps[1]["name"] == "Planner · next focus"
    failed, ok = steps[4], steps[6]
    assert failed["name"] == "gemini-3.5-flash-lite" and not failed["ok"]
    assert ok["name"] == "gemini-3.5-flash" and ok["ok"] and "incorrect" in ok["detail"]["decision"]
    assert ok["detail"]["check"].startswith("p. 10 says four phases")  # the reasoning behind the verdict
    assert res.trace["steps"][0]["detail"]["mode"] == "hybrid"
