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
from dataclasses import dataclass

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from gemini_client import generate_with_fallback
from hybrid import Hit, HybridIndex

LITE_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
HISTORY_TURNS = 6  # recent messages sent for conversational context (keeps prompts small)


class TutorReply(BaseModel):
    graded_answer: bool = Field(description="True only if the student's latest message answered a quiz question.")
    concept: str = Field(description="Short lowercase name of the concept that was graded; empty if graded_answer is false.")
    passed: bool = Field(description="Whether the graded answer was correct. False if graded_answer is false.")
    message: str = Field(description="Markdown reply to the student: feedback with page citations, then ONE new question.")


@dataclass
class TurnResult:
    reply: TutorReply
    hits: list[Hit]
    retrieval_mode: str
    model: str
    latency_s: float
    focus: str
    n_answer_hits: int = 0  # hits[:n] support grading; hits[n:] seed the next question


def pick_focus(progress: dict, index: HybridIndex) -> str:
    """Least-recently-practiced weak concept; otherwise a random passage for fresh material."""
    weak = progress["weak_concepts"]
    if weak:
        last_seen = {h["concept"].casefold(): i for i, h in enumerate(progress["history"])}
        return min(weak, key=lambda c: last_seen.get(c.casefold(), -1))
    chunk = random.choice(index.chunks)
    return " ".join(chunk["text"].split()[:25])


def _passages(hits: list[Hit]) -> str:
    return "\n\n".join(f"[Page {h.chunk['page']}] {h.chunk['text']}" for h in hits) or "(no passages found)"


def build_prompt(progress: dict, source: str, messages: list[dict], user_msg: str,
                 answer_hits: list[Hit], focus_hits: list[Hit], focus: str) -> str:
    recent = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages[-HISTORY_TURNS:]) or "(start of session)"
    return f"""You are an adaptive study tutor for the textbook "{source}".

LEARNER STATE
- Weak concepts (prioritize): {", ".join(progress["weak_concepts"]) or "none"}
- Mastered concepts: {", ".join(progress["mastered_concepts"]) or "none"}

RECENT CONVERSATION
{recent}

STUDENT'S LATEST MESSAGE
{user_msg}

PASSAGES RELEVANT TO THE STUDENT'S MESSAGE
{_passages(answer_hits)}

PASSAGES FOR THE NEXT QUESTION (focus: {focus})
{_passages(focus_hits)}

INSTRUCTIONS
1. If the latest message answers your previous question: grade it against the passages, explain briefly
   why it is right or wrong citing pages like "(p. 42)", and set graded_answer=true with concept + passed.
   Reuse an existing concept name from LEARNER STATE when it matches.
2. If it is a question or a request (e.g. "quiz me"): answer from the passages with page citations; graded_answer=false.
3. Then ask exactly ONE concise new question, based ONLY on the passages for the next question.
4. Never invent facts or page numbers not present in the passages. Keep the message under 180 words."""


def run_turn(client: genai.Client, index: HybridIndex, progress: dict,
             messages: list[dict], user_msg: str) -> TurnResult:
    t0 = time.perf_counter()

    # 1) RETRIEVE — query combines the tutor's last question with the student's reply for grading context
    last_q = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), "")
    answer_hits, mode = index.search(client, f"{last_q[-400:]}\n{user_msg}", top_k=4)
    focus = pick_focus(progress, index)
    seen = {id(h.chunk) for h in answer_hits}
    focus_hits = [h for h in index.search(client, focus, top_k=4)[0] if id(h.chunk) not in seen][:2]

    # 2) AUGMENT
    prompt = build_prompt(progress, index.source, messages, user_msg, answer_hits, focus_hits, focus)

    # 3) GENERATE — single call, structured output
    config = types.GenerateContentConfig(
        temperature=0.3,
        response_mime_type="application/json",
        response_schema=TutorReply,
    )
    response, model = generate_with_fallback(client, LITE_MODELS, prompt, config)
    reply = response.parsed if isinstance(response.parsed, TutorReply) else _parse_fallback(response.text)

    return TurnResult(reply=reply, hits=answer_hits + focus_hits, retrieval_mode=mode,
                      model=model, latency_s=time.perf_counter() - t0, focus=focus,
                      n_answer_hits=len(answer_hits))


def _parse_fallback(text: str | None) -> TutorReply:
    try:
        return TutorReply.model_validate(json.loads(text or ""))
    except Exception:
        return TutorReply(graded_answer=False, concept="", passed=False,
                          message=text or "_(No reply — please send your message again.)_")
