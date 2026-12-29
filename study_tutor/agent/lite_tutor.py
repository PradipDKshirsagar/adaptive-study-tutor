"""Lite tutor: explicit RAG pipeline with ONE LLM call per turn.

    retrieve (hybrid search, local-first)  ->  augment (prompt with cited passages + learner state)
    ->  generate (structured JSON: message + grading)  ->  app logs progress itself

vs. the full app's agentic tool-calling loop (3-5 API calls per turn), this is far more
tolerant of a busy Gemini: one call, short retries, fast model fallback.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from study_tutor.agent.safety import DATA_RULE, fence
from study_tutor.agent.tracing import Tracer, preview, usage
from study_tutor.learning import scheduler
from study_tutor.llm.gemini_client import generate_with_fallback
from study_tutor.retrieval import grounding
from study_tutor.retrieval.hybrid import Hit, HybridIndex

LITE_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
HISTORY_TURNS = 6  # recent messages sent for conversational context (keeps prompts small)


class TutorReply(BaseModel):
    graded_answer: bool = Field(description="True only if the student's latest message answered a quiz question.")
    concept: str = Field(
        description="Short lowercase name of the concept that was graded; empty if graded_answer is false."
    )
    # Gemini fills JSON fields in schema order, so the reasoning field must come BEFORE the verdict:
    # with `passed` first, the model committed to a verdict and then wrote feedback contradicting it.
    check: str = Field(
        default="",
        description=(
            "Only if graded_answer: one sentence — what the passages say on this point, and whether the "
            "student's answer says the same thing. Empty otherwise."
        ),
    )
    passed: bool = Field(
        description="Whether the graded answer was correct; must agree with `check`. False if graded_answer is false."
    )
    message: str = Field(
        description="Markdown reply to the student: feedback with page citations, then ONE new question."
    )


@dataclass
class TurnResult:
    reply: TutorReply
    hits: list[Hit]
    retrieval_mode: str
    model: str
    latency_s: float
    focus: str
    n_answer_hits: int = 0  # hits[:n] support grading; hits[n:] seed the next question
    trace: dict = field(default_factory=dict)  # Tracer.to_dict() for this turn
    grounding: dict = field(default_factory=dict)  # retrieval confidence, rewrites, citation check


def pick_focus(progress: dict, index: HybridIndex) -> str:
    """The spaced-repetition queue decides: most overdue concept first (weak concepts are due
    immediately). With nothing due, a random passage brings in fresh material."""
    due = scheduler.queue(progress)
    if due:
        return due[0]["concept"]
    chunk = random.choice([c for c, skip in zip(index.chunks, index.skip, strict=True) if not skip] or index.chunks)
    return " ".join(chunk["text"].split()[:25])


def _due_line(progress: dict) -> str:
    return ", ".join(f"{q['concept']} ({q['label']})" for q in scheduler.queue(progress)[:6]) or "none"


def _passages(hits: list[Hit]) -> str:
    # fenced as data: a PDF can contain text that reads like instructions (see agent/safety.py)
    return (
        "\n\n".join(fence("passage", f"[Page {h.chunk['page']}] {h.chunk['text']}", page=h.chunk["page"]) for h in hits)
        or "(no passages found)"
    )


LOW_CONFIDENCE_RULE = """0. RETRIEVAL CONFIDENCE IS LOW: the passages may not cover the student's message. If they don't,
   say plainly that the textbook doesn't seem to cover it — do NOT answer from general knowledge —
   and suggest a related topic the passages do cover.
"""  # noqa: E501 - prompt/report text: its line breaks are part of the output


def build_prompt(
    progress: dict,
    source: str,
    messages: list[dict],
    user_msg: str,
    answer_hits: list[Hit],
    focus_hits: list[Hit],
    focus: str,
    low_confidence: bool = False,
) -> str:
    recent = (
        "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages[-HISTORY_TURNS:]) or "(start of session)"
    )
    return f"""You are an adaptive study tutor for the textbook "{source}".

LEARNER STATE
- Weak concepts (prioritize): {", ".join(progress["weak_concepts"]) or "none"}
- Mastered concepts: {", ".join(progress["mastered_concepts"]) or "none"}
- Due for review today (spaced repetition, most overdue first): {_due_line(progress)}

RECENT CONVERSATION
{fence("conversation", recent)}

STUDENT'S LATEST MESSAGE
{fence("student_message", user_msg)}

PASSAGES RELEVANT TO THE STUDENT'S MESSAGE
{_passages(answer_hits)}

PASSAGES FOR THE NEXT QUESTION (focus: {focus})
{_passages(focus_hits)}

{DATA_RULE}

INSTRUCTIONS
{LOW_CONFIDENCE_RULE if low_confidence else ""}1. If the latest message answers your previous question, grade it with this rubric:
   - The PASSAGES are the answer key. If they state something, it is correct for this course, even if it
     differs from what you know in general. Never mark an answer wrong because of outside knowledge.
   - passed=true when the answer is right in substance: the same meaning in different words, or correct
     but less detailed than the passage.
   - passed=false only when it contradicts the passages, answers a different question, or misses the core point.
   - If the wording could be read two ways, take the reading that makes sense for the question.
   Fill `check` first (what the passages say vs. what the student said), then set passed to agree with it.
   Then explain briefly why it is right or wrong, citing pages like "(p. 42)", and set graded_answer=true
   with concept + passed. Reuse an existing concept name from LEARNER STATE when it matches.
2. If it is a question or a request (e.g. "quiz me"): answer from the passages with page citations; graded_answer=false.
3. Then ask exactly ONE concise new question, based ONLY on the passages for the next question.
4. Never invent facts or page numbers not present in the passages. Keep the message under 180 words."""  # noqa: E501 - prompt/report text: its line breaks are part of the output


def run_turn(
    client: genai.Client,
    index: HybridIndex,
    progress: dict,
    messages: list[dict],
    user_msg: str,
    known_pages: Iterable[int] = (),
) -> TurnResult:
    """One tutoring turn. `known_pages` = pages retrieved earlier in this chat (valid citations too)."""
    t0 = time.perf_counter()
    tracer = Tracer()

    # 1) RETRIEVE — query combines the tutor's last question with the student's reply for grading context
    last_q = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), "")
    query = f"{last_q[-400:]}\n{user_msg}"
    with tracer.span("retrieve", "Retrieve · for your answer", query=preview(user_msg, 120)) as d:
        answer_hits, mode = index.search(client, query, top_k=4)
        # Checked against the student's message AND the tutor's last question, so a wrong answer
        # to a well-grounded question isn't mistaken for a retrieval failure.
        conf = grounding.retrieval_confidence(
            [user_msg, last_q], [h.chunk["text"] for h in answer_hits], [h.cosine for h in answer_hits]
        )
        d.update(
            mode=mode,
            pages=list(dict.fromkeys(h.chunk["page"] for h in answer_hits)),
            confidence=("weak" if conf.weak else "strong") + f" — {conf.reason}",
        )

    # 1b) CORRECTIVE RETRIEVAL — only when the first attempt looks weak (costs one small extra call)
    rewrites: list[str] = []
    if conf.weak and len(index):
        try:
            with tracer.span("llm", "Gemini · rewrite query") as d:
                rewrites, rw_model = grounding.rewrite_queries(
                    client, LITE_MODELS, user_msg, index.source, on_fallback=tracer.on_fallback
                )
                d.update(model=rw_model, decision=f"{len(rewrites)} new queries" if rewrites else "no better query")
        except Exception:
            rewrites = []  # busy model: keep the first results rather than failing the turn
        if rewrites:
            with tracer.span(
                "retrieve",
                f"Corrective retrieval · {len(rewrites)} rewritten queries",
                query=preview(" | ".join(rewrites), 160),
            ) as d:
                answer_hits, mode2 = grounding.corrective_search(client, index, rewrites, answer_hits, top_k=4)
                mode = "hybrid" if "hybrid" in (mode, mode2) else mode
                conf = grounding.retrieval_confidence(
                    [user_msg, last_q, *rewrites],
                    [h.chunk["text"] for h in answer_hits],
                    [h.cosine for h in answer_hits],
                )
                d.update(
                    mode=mode,
                    pages=list(dict.fromkeys(h.chunk["page"] for h in answer_hits)),
                    confidence=("still weak" if conf.weak else "strong") + f" — {conf.reason}",
                )
    focus = pick_focus(progress, index)
    due = scheduler.queue(progress)
    tracer.event(
        "event",
        "Planner · next focus",
        result=(
            f"review “{focus}” — {due[0]['label']}, {len(due)} due"
            if due
            else "nothing due — new material from a random passage"
        ),
    )
    seen = {id(h.chunk) for h in answer_hits}
    with tracer.span("retrieve", "Retrieve · for the next question", query=preview(focus, 120)) as d:
        focus_hits, fmode = index.search(client, focus, top_k=4)
        focus_hits = [h for h in focus_hits if id(h.chunk) not in seen][:2]
        d.update(mode=fmode, pages=list(dict.fromkeys(h.chunk["page"] for h in focus_hits)))

    # 2) AUGMENT
    with tracer.span("augment", "Build prompt") as d:
        prompt = build_prompt(
            progress, index.source, messages, user_msg, answer_hits, focus_hits, focus, low_confidence=conf.weak
        )
        d.update(chars=len(prompt), passages=len(answer_hits) + len(focus_hits))

    # 3) GENERATE — single call, structured output
    config = types.GenerateContentConfig(
        temperature=0.3,
        response_mime_type="application/json",
        response_schema=TutorReply,
    )
    start = tracer.now_ms()
    try:
        response, model = generate_with_fallback(client, LITE_MODELS, prompt, config, on_fallback=tracer.on_fallback)
    except Exception:
        tracer.fill_llm_gaps(start, tracer.now_ms(), LITE_MODELS[0], ok=False)
        raise
    reply = response.parsed if isinstance(response.parsed, TutorReply) else _parse_fallback(response.text)
    tracer.fill_llm_gaps(start, tracer.now_ms(), model)  # one step per model tried, failures included
    tracer.usage = usage(response)
    tracer.steps[-1].detail["decision"] = (
        f"graded “{reply.concept}”: {'correct' if reply.passed else 'incorrect'}"
        if reply.graded_answer
        else "answered, no grade"
    )
    if reply.graded_answer and reply.check:
        tracer.steps[-1].detail["check"] = preview(reply.check, 200)

    # 4) VERIFY — every cited page must be one we actually retrieved (now or earlier in the chat)
    allowed = {h.chunk["page"] for h in answer_hits + focus_hits} | set(known_pages)
    citations = grounding.check_citations(reply.message, allowed)
    tracer.event(
        "event",
        "Citation check",
        ok=not citations["unsupported"],
        result=(
            f"{len(citations['cited'])} cited, all in sources"
            if not citations["unsupported"]
            else f"not in sources: {', '.join(f'p. {p}' for p in citations['unsupported'])}"
        ),
    )

    return TurnResult(
        reply=reply,
        hits=answer_hits + focus_hits,
        retrieval_mode=mode,
        model=model,
        latency_s=time.perf_counter() - t0,
        focus=focus,
        n_answer_hits=len(answer_hits),
        trace=tracer.to_dict(),
        grounding={
            "confidence": conf.to_dict(),
            "rewrites": rewrites,
            "citations": citations,
            "allowed_pages": sorted(allowed),
        },
    )


def _parse_fallback(text: str | None) -> TutorReply:
    try:
        return TutorReply.model_validate(json.loads(text or ""))
    except Exception:
        return TutorReply(
            graded_answer=False,
            concept="",
            passed=False,
            message=text or "_(No reply — please send your message again.)_",
        )
