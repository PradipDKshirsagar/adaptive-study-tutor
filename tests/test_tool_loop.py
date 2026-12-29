"""The manual function-calling loop that replaced the SDK's automatic one.

Regression: in the agent evaluation, Gemini once called a tool that doesn't exist
("log_attribute" instead of "log_attempt"). The SDK's automatic function calling raised
KeyError and the whole turn failed. Now the model is told the valid names and recovers.
"""

from types import SimpleNamespace

from study_tutor.learning import progress_store as ps
from study_tutor.agent import tutor
from study_tutor.agent.tracing import Tracer
from study_tutor.llm.gemini_client import run_tool_loop
from study_tutor.retrieval.hybrid import HybridIndex
from tests.conftest import CHUNKS, ScriptedChat


def test_unknown_tool_is_reported_to_the_model_which_recovers():
    chat = ScriptedChat([[("search_textbook", {"query": "cats"})],
                         [("log_attribute", {"concept": "attr readers", "passed": False})],  # invented name
                         [("log_attempt", {"concept": "attr readers", "passed": False})],
                         "Not quite (p. 10)."])
    unknown = []
    tools = tutor.make_tools(None, lambda: HybridIndex(CHUNKS, "bio.pdf"))
    tools[0] = lambda query, top_k=4: "[Page 10] text"  # search without embeddings
    tools[0].__name__ = "search_textbook"
    response = run_tool_loop(chat, "It returns Banjo", tools, max_calls=10, on_unknown=lambda n, a: unknown.append(n))
    assert response.text == "Not quite (p. 10)."
    assert unknown == ["log_attribute"]
    err = chat.responses[1]["error"]
    assert "Unknown tool 'log_attribute'" in err and "log_attempt" in err and "search_textbook" in err
    assert ps.load_progress("bio.pdf")["weak_concepts"] == ["attr readers"]  # logged once, by the real tool


def test_a_failing_tool_returns_its_error_to_the_model():
    def boom(x: int) -> str:
        """Fails."""
        raise ValueError("bad x")

    chat = ScriptedChat([[("boom", {"x": 1})], [("boom", {"nope": 1})], "ok"])
    assert run_tool_loop(chat, "hi", [boom], max_calls=5).text == "ok"
    assert chat.responses[0] == {"error": "ValueError: bad x"}
    assert chat.responses[1]["error"].startswith("TypeError")  # unexpected argument


def test_tool_results_are_sent_back_with_the_call_id():
    def echo(text: str) -> str:
        """Echo."""
        return text.upper()

    chat = ScriptedChat([[("echo", {"text": "a"}), ("echo", {"text": "b"})], "done"])
    run_tool_loop(chat, "hi", [echo], max_calls=5)
    parts = chat.sent[1]
    assert [p.function_response.response for p in parts] == [{"result": "A"}, {"result": "B"}]
    assert [p.function_response.id for p in parts] == ["call-0", "call-1"]


def test_loop_stops_at_the_tool_call_budget():
    calls = []

    def again() -> str:
        """Loops forever if allowed."""
        calls.append(1)
        return "more"

    chat = ScriptedChat([[("again", {})]] * 20)
    response = run_tool_loop(chat, "hi", [again], max_calls=3)
    assert len(calls) == 3 and response.function_calls  # budget hit: last response still wants tools


def test_agent_turn_survives_an_invented_tool_and_traces_it():
    idx = HybridIndex(CHUNKS, "bio.pdf")

    def create(model, config, history):
        assert config.automatic_function_calling.disable
        return ScriptedChat([[("log_attribute", {"concept": "x"})], [("log_attempt", {"concept": "x", "passed": True})],
                             "Correct."])

    client = SimpleNamespace(chats=SimpleNamespace(create=create))
    tr = Tracer()
    tools = tutor.make_tools(client, lambda: idx, tracer=tr)
    text, _, _ = tutor.run_turn(client, [], "answer", tools, "bio.pdf", tracer=tr)
    steps = tr.to_dict()["steps"]
    bad = next(s for s in steps if s["name"] == "log_attribute")
    assert text == "Correct." and bad["kind"] == "tool" and not bad["ok"]
    assert "unknown tool" in bad["detail"]["result"]
    assert [s["name"] for s in steps if s["kind"] == "tool"] == ["log_attribute", "log_attempt"]
