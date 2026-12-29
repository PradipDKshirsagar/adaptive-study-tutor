"""Corrective retrieval and citation verification."""

from types import SimpleNamespace

import numpy as np
import pytest

from study_tutor.agent import lite_tutor, tutor
from study_tutor.agent.lite_tutor import TutorReply
from study_tutor.retrieval import grounding, rag
from study_tutor.retrieval.grounding import Rewrites, check_citations, cited_pages, pages_in, retrieval_confidence
from study_tutor.retrieval.hybrid import Hit, HybridIndex
from study_tutor.ui import components as ui
from tests.conftest import CHUNKS, FakeModels, api_error, unit

EMPTY = {"weak_concepts": [], "mastered_concepts": [], "history": []}


# ---------- citations ----------


@pytest.mark.parametrize(
    "spec, pages",
    [
        ("42", [42]),
        ("12-14", [12, 13, 14]),
        ("12 – 13, 20", [12, 13, 20]),
        ("5-1", [5]),
        ("1-9999", [1]),
        ("x, 7", [7]),
    ],
)
def test_page_specs(spec, pages):
    assert pages_in(spec) == pages


def test_cited_pages_ignore_code_and_dedupe():
    text = "See (p. 42) and [Page 7], again (p. 42).\n```\nprint('(p. 99)')\n```\nAlso (pp. 3-4)."
    assert cited_pages(text) == [42, 7, 3, 4]


def test_check_citations_flags_pages_that_were_never_retrieved():
    assert check_citations("Yes (p. 10), see also (p. 99).", {10, 22}) == {"cited": [10, 99], "unsupported": [99]}
    assert check_citations("No citations here.", set()) == {"cited": [], "unsupported": []}


def test_ui_turns_unverified_citations_red():
    out = ui._badge_citations("Right (p. 10). Wrong (p. 99). Range (pp. 10-11).", allowed=[10])
    assert ":violet-badge[📄 p. 10]" in out
    assert ":red-badge[⚠️ p. 99 · not in sources]" in out and ":red-badge[⚠️ p. 10-11 · not in sources]" in out
    assert ":red-badge" not in ui._badge_citations("Right (p. 10).")  # no list -> nothing to verify against


def test_grounding_badges():
    assert ui.grounding_badges({"cited": [1, 2], "unsupported": []}) == [("green", "✅ 2 citations verified")]
    assert ui.grounding_badges({"cited": [1, 9], "unsupported": [9]}, ["q"], weak=True) == [
        ("orange", "🔁 query rewritten ×1"),
        ("red", "⚠️ low retrieval confidence"),
        ("red", "⚠️ 1 unverified citation"),
    ]
    assert ui.grounding_badges({"cited": [], "unsupported": []}) == []


# ---------- retrieval confidence ----------


def test_confidence_from_term_coverage():
    text = [CHUNKS[0]["text"]]
    assert not retrieval_confidence(["phases of mitosis"], text).weak
    weak = retrieval_confidence(["quantum chromodynamics gluons"], text)
    assert weak.weak and weak.term_coverage == 0.0


def test_confidence_from_cosine_when_terms_differ():
    text = [CHUNKS[1]["text"]]
    assert not retrieval_confidence(["how plants make food from sunlight"], text, [0.81]).weak
    assert retrieval_confidence(["how plants make food from sunlight"], text, [0.30]).weak


def test_tutoring_words_and_empty_queries_are_not_retrieval_failures():
    text = [CHUNKS[0]["text"]]
    assert not retrieval_confidence(["Quiz me on an important concept from the textbook."], text).weak
    assert not retrieval_confidence(["yes", ""], text).weak
    # an empty previous question must not mask a weak topical query
    assert retrieval_confidence(["quantum gluons", ""], text).weak


def test_no_passages_is_weak():
    assert retrieval_confidence(["mitosis"], []).weak


def test_fuse_prefers_chunks_found_by_several_queries():
    a, b, c = (Hit(chunk=CHUNKS[i], rrf=0.01, idx=i) for i in range(3))
    fused = grounding.fuse([[a, b], [c, b], [b]], top_k=2)
    assert [h.idx for h in fused] == [1, 0]


# ---------- query rewriting ----------


class ReplyBySchema(FakeModels):
    """Returns the canned reply matching the requested schema (rewrite vs. tutor reply)."""

    def __init__(self, rewrites, reply, **kw):
        super().__init__(**kw)
        self.rewrites, self.tutor_reply = rewrites, reply

    def generate_content(self, model, contents, config):
        self.gen_calls.append(model)
        if model in self.gen_errors and config.response_schema in self.fail_schemas:
            raise self.gen_errors[model]
        r = self.rewrites if config.response_schema is Rewrites else self.tutor_reply
        self.prompts.append(contents)
        return SimpleNamespace(parsed=r, text=r.model_dump_json())

    fail_schemas = ()
    prompts: list


def _client(rewrites, reply):
    m = ReplyBySchema(Rewrites(queries=rewrites), reply)
    m.prompts = []
    return SimpleNamespace(models=m)


def test_rewrite_queries_dedupes_and_limits():
    c = _client(["  photosynthesis   light ", "Plants food?", "photosynthesis light", "chloroplast", "extra"], None)
    queries, model = grounding.rewrite_queries(c, ["m"], "plants food?", "bio.pdf")
    assert queries == ["photosynthesis light", "chloroplast", "extra"] and model == "m"


def _index():
    return HybridIndex(chunks=CHUNKS, source="bio.pdf")


def test_weak_retrieval_is_rewritten_and_retried():
    reply = TutorReply(graded_answer=False, concept="", passed=False, message="Plants use light (p. 22). Next?")
    c = _client(["photosynthesis chloroplasts light energy"], reply)
    res = lite_tutor.run_turn(c, _index(), EMPTY, [], "how do leaves feed themselves")
    g = res.grounding
    assert c.models.gen_calls == ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]  # rewrite + answer
    assert g["rewrites"] == ["photosynthesis chloroplasts light energy"] and not g["confidence"]["weak"]
    assert res.hits[0].chunk["page"] == 22
    assert "RETRIEVAL CONFIDENCE IS LOW" not in c.models.prompts[-1]
    assert g["citations"] == {"cited": [22], "unsupported": []}
    names = [s["name"] for s in res.trace["steps"]]
    assert "Gemini · rewrite query" in names and any(n.startswith("Corrective retrieval") for n in names)


def test_still_weak_after_rewriting_tells_the_model_not_to_guess():
    reply = TutorReply(graded_answer=False, concept="", passed=False, message="The book doesn't cover that.")
    c = _client(["quark gluon plasma"], reply)
    res = lite_tutor.run_turn(c, _index(), EMPTY, [], "explain quantum chromodynamics")
    assert res.grounding["confidence"]["weak"]
    assert "RETRIEVAL CONFIDENCE IS LOW" in c.models.prompts[-1]


def test_strong_retrieval_makes_no_extra_call():
    reply = TutorReply(graded_answer=False, concept="", passed=False, message="Four phases (p. 10).")
    c = _client(["unused"], reply)
    res = lite_tutor.run_turn(c, _index(), EMPTY, [], "what are the phases of mitosis")
    assert c.models.gen_calls == ["gemini-3.5-flash-lite"] and res.grounding["rewrites"] == []


def test_a_busy_model_during_rewriting_does_not_fail_the_turn():
    reply = TutorReply(graded_answer=False, concept="", passed=False, message="Not covered.")
    c = _client(["x"], reply)
    c.models.gen_errors = {"gemini-3.5-flash-lite": api_error(503), "gemini-3.5-flash": api_error(503)}
    c.models.fail_schemas = (Rewrites,)  # only the rewrite call fails
    res = lite_tutor.run_turn(c, _index(), EMPTY, [], "explain quantum chromodynamics")
    assert res.reply.message == "Not covered." and res.grounding["rewrites"] == []


def test_unsupported_citation_is_reported_and_earlier_pages_count():
    reply = TutorReply(graded_answer=False, concept="", passed=False, message="Phases (p. 10); ATP (p. 45); (p. 99).")
    c = _client([], reply)
    res = lite_tutor.run_turn(c, _index(), EMPTY, [], "what are the phases of mitosis", known_pages={45})
    assert res.grounding["citations"] == {"cited": [10, 45, 99], "unsupported": [99]}
    check = res.trace["steps"][-1]
    assert check["name"] == "Citation check" and not check["ok"] and "p. 99" in check["detail"]["result"]


# ---------- agent tool ----------


def _vector_index():
    return rag.TextbookIndex(chunks=CHUNKS, embeddings=np.stack([unit(i) for i in range(4)]), source="bio.pdf")


def test_agent_search_flags_low_confidence_and_records_pages(fake_client):
    seen: set[int] = set()
    search, *_ = tutor.make_tools(fake_client, _vector_index, seen_pages=seen)
    good = search(query="mitosis daughter cells", top_k=2)
    assert not good.startswith("LOW CONFIDENCE") and "[Page 10]" in good
    bad = search(query="quantum chromodynamics", top_k=2)
    assert bad.startswith("LOW CONFIDENCE") and "Try a more specific query" in bad
    assert 10 in seen and len(seen) >= 2


def test_agent_prompt_explains_how_to_self_correct():
    prompt = tutor.build_system_prompt(EMPTY, "bio.pdf")
    assert "LOW CONFIDENCE" in prompt and "at most 2 more times" in prompt and "Only cite pages" in prompt
