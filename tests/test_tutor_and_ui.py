import numpy as np

from study_tutor.agent import lite_tutor
from study_tutor.agent.lite_tutor import TutorReply
from study_tutor.retrieval.hybrid import HybridIndex
from study_tutor.ui import components as ui
from tests.conftest import CHUNKS, unit


def test_lite_turn_makes_exactly_one_llm_call(fake_client):
    idx = HybridIndex(chunks=CHUNKS, source="bio.pdf", embeddings=np.stack([unit(i) for i in range(4)]))
    fake_client.models.reply = TutorReply(graded_answer=True, concept="mitosis", passed=True, message="Yes (p. 10).")
    progress = {"weak_concepts": ["mitosis"], "mastered_concepts": [], "history": []}
    res = lite_tutor.run_turn(
        fake_client, idx, progress, [{"role": "assistant", "content": "Phases of mitosis?"}], "four"
    )
    assert fake_client.models.gen_calls == ["gemini-3.5-flash-lite"]
    assert res.reply.passed and res.retrieval_mode == "hybrid"
    assert 0 < res.n_answer_hits <= len(res.hits)
    assert res.hits[0].chunk["page"] == 10


def test_focus_is_least_recently_practised_weak_concept():
    progress = {"weak_concepts": ["a", "b"], "mastered_concepts": [], "history": [{"concept": "b"}, {"concept": "a"}]}
    assert lite_tutor.pick_focus(progress, None) == "b"


def test_unparseable_reply_falls_back_to_text():
    r = lite_tutor._parse_fallback("plain text answer")
    assert r.message == "plain text answer" and not r.graded_answer


def test_question_split_from_feedback():
    body, q = ui._split_question("Right (p. 3).\n\n```ruby\nx = 1 # ?\n```\n\nNext: what is y?")
    assert q == "Next: what is y?" and "```" in body


def test_citations_badged_outside_code_only():
    out = ui._badge_citations("See (p. 42) and [Page 7].\n```\n# (p. 9)\n```")
    assert ":violet-badge[📄 p. 42]" in out and ":violet-badge[📄 p. 7]" in out and "# (p. 9)" in out


def test_progress_stats():
    s = ui.progress_stats(
        {
            "weak_concepts": ["a"],
            "mastered_concepts": ["b", "c"],
            "history": [{"passed": False}, {"passed": True}, {"passed": True}],
        }
    )
    assert s == {"mastered": 2, "weak": 1, "due": 1, "attempts": 3, "accuracy": 67, "streak": 2}


def test_lite_grading_rubric_makes_the_passages_the_answer_key():
    prompt = lite_tutor.build_prompt(
        {"weak_concepts": [], "mastered_concepts": [], "history": []}, "bio.pdf", [], "four phases", [], [], "mitosis"
    )
    assert (
        "The PASSAGES are the answer key" in prompt
        and "Never mark an answer wrong because of outside knowledge" in prompt
    )
    assert "right in substance" in prompt and "passed=false only when" in prompt
    assert "Fill `check` first" in prompt


def test_reasoning_field_comes_before_the_verdict():
    """Gemini fills fields in schema order; the verdict must be decided after the reasoning."""
    from study_tutor.agent.lite_tutor import TutorReply

    fields = list(TutorReply.model_fields)
    assert fields.index("check") < fields.index("passed") < fields.index("message")
    assert TutorReply(graded_answer=False, concept="", passed=False, message="hi").check == ""
