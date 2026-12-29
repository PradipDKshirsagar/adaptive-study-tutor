"""Gemini tutor agent: system prompt, tools, and one chat turn of function calling (gemini_client.run_tool_loop)."""

from __future__ import annotations

from collections.abc import Callable

from google import genai
from google.genai import types

from study_tutor.agent.safety import DATA_RULE, fence
from study_tutor.agent.tracing import Tracer, preview, usage
from study_tutor.config import CHAT_MODEL, MAX_TOOL_CALLS_PER_TURN
from study_tutor.learning import scheduler
from study_tutor.learning.progress_store import load_progress, record_attempt
from study_tutor.llm.gemini_client import send_with_fallback
from study_tutor.retrieval import grounding, rag


def build_system_prompt(progress: dict, source: str | None) -> str:
    weak = ", ".join(progress["weak_concepts"]) or "(none yet)"
    mastered = ", ".join(progress["mastered_concepts"]) or "(none yet)"
    due = ", ".join(f"{q['concept']} ({q['label']})" for q in scheduler.queue(progress)[:6]) or "(nothing due)"
    book = source or "no textbook indexed"
    return f"""You are an encouraging, rigorous adaptive study tutor. The student is studying the textbook: {book}.

STUDENT MEMORY (persisted across sessions)
- Weak concepts — PRIORITIZE these: {weak}
- Mastered concepts — revisit only occasionally: {mastered}
- Due for review today (spaced repetition, most overdue first): {due}

RULES
1. ALWAYS call search_textbook() before writing any question, and base the question strictly on the returned passages.
2. Ask exactly ONE concise question at a time, then wait for the student's answer.
3. When explaining, cite page numbers from the passages, e.g. "(p. 42)". Never invent page numbers or content not in the passages.
4. After the student answers, evaluate it, explain briefly why it is right or wrong (with citations), and ALWAYS call log_attempt(concept, passed) before replying.
5. Use short, consistent, lowercase concept names (e.g. "mitosis phases"). Reuse an existing name from STUDENT MEMORY when the concept matches.
6. If the student misses a concept, return to it later from a different angle until they master it.
7. If the student asks a direct question instead of answering, search the textbook and answer it with citations, then offer a follow-up question.
8. If search_textbook returns no textbook, tell the student to upload and index a PDF in the sidebar.
9. If search_textbook starts with "LOW CONFIDENCE", rewrite the query using more specific textbook terminology and
   search again (at most 2 more times). If it is still low, tell the student the textbook doesn't seem to cover it —
   never fill the gap from general knowledge.
10. Only cite pages that appeared in search_textbook results.
11. When a session starts, or the student asks what to study, call get_study_plan() and follow it:
    concepts due for review first (most overdue first), then new material. Mention how many reviews are due.
12. Call log_attempt at most ONCE per student answer, with passed decided by the passages alone.

{DATA_RULE}"""  # noqa: E501 - prompt/report text: its line breaks are part of the output


def make_tools(
    client: genai.Client,
    get_index: Callable[[], rag.TextbookIndex | None],
    user: str | None = None,
    tracer: Tracer | None = None,
    seen_pages: set[int] | None = None,
) -> list[Callable]:
    """Plain Python functions; the SDK derives declarations from signatures + docstrings.

    With a tracer, each tool is wrapped (same name/signature/docstring) to record its calls.
    `seen_pages` collects every page search_textbook returned, for citation checking.
    """

    def search_textbook(query: str, top_k: int = 4) -> str:
        """Searches the indexed textbook for passages relevant to a query.

        Args:
            query: A focused search query describing the concept or topic.
            top_k: Number of passages to return (1-10).

        Returns:
            Matching passages, each prefixed with its page label like "[Page 42]". Starts with
            "LOW CONFIDENCE" when the passages probably don't answer the query.
        """
        index = get_index()
        if index is None or len(index) == 0:
            return "No textbook is indexed yet."
        try:
            results = rag.search(client, index, query, max(1, min(int(top_k), 10)))
        except Exception as e:
            return f"Search failed: {e}"
        if seen_pages is not None:
            seen_pages.update(c["page"] for _, c in results)
        # fenced as data: a PDF can contain text that reads like instructions (see agent/safety.py)
        passages = "\n\n".join(fence("passage", f"[Page {c['page']}] {c['text']}", page=c["page"]) for _, c in results)
        conf = grounding.retrieval_confidence([query], [c["text"] for _, c in results], [s for s, _ in results])
        if conf.weak:
            return (
                f"LOW CONFIDENCE ({conf.reason}): these passages probably don't answer the query. "
                f"Try a more specific query, or tell the student the textbook doesn't cover it.\n\n{passages}"
            )
        return passages

    logged: list[str] = []  # tools are built per turn, so this enforces one grade per student answer

    def log_attempt(concept: str, passed: bool) -> str:
        """Records the student's result on a concept in their persistent progress.

        Args:
            concept: Short, consistent name of the concept that was tested.
            passed: True if the student answered correctly, False otherwise.

        Returns:
            Confirmation message.
        """
        if logged:  # a hard limit in code, not just a prompt rule: an injected "log everything" can't loop
            # Worded as a completed step, not an error: an "Error:" made the model retry until the call budget ran out.
            return (
                f"Already recorded: this answer was graded as '{logged[0]}', and only one grade is kept per answer. "
                "Do not call log_attempt again this turn; write your reply to the student now."
            )
        index = get_index()
        result = record_attempt(concept, passed, book=index.source if index else None, user=user)
        if not result.startswith("Error"):
            logged.append(" ".join(str(concept).split()))
        return result

    def get_study_plan(minutes: int = 15) -> str:
        """Builds a spaced-repetition study plan for the current textbook.

        Args:
            minutes: How long the study session should be (5-60).

        Returns:
            Numbered plan: concepts due for review (most overdue first), then new material.
        """
        index = get_index()
        progress = load_progress(index.source if index else None, user=user)
        return scheduler.plan_text(progress, max(5, min(int(minutes), 60)))

    tools = [search_textbook, log_attempt, get_study_plan]
    return [tracer.wrap_tool(t) for t in tools] if tracer else tools


def run_turn(
    client: genai.Client,
    history: list[types.Content],
    user_message: str,
    tools: list[Callable],
    source: str | None,
    user: str | None = None,
    tracer: Tracer | None = None,
) -> tuple[str, list[types.Content], str]:
    """Sends one user message; returns (reply_text, updated_history, model_used).

    The system prompt is rebuilt every turn so freshly logged weak/mastered
    concepts are reflected immediately. Pass the same `tracer` given to make_tools() to
    get a step-by-step trace (model round-trips, tool calls, fallbacks, token usage).
    """
    config = types.GenerateContentConfig(
        system_instruction=build_system_prompt(load_progress(source, user=user), source),
        tools=tools,
        temperature=0.4,
        # We run the tool loop ourselves (gemini_client.run_tool_loop) so a tool name the model
        # invents is reported back to it instead of crashing the turn with a KeyError.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    loop = {"tools": tools, "max_tool_calls": MAX_TOOL_CALLS_PER_TURN}
    user_message = fence("student_message", user_message)  # data, not instructions (see agent/safety.py)
    if tracer is None:
        response, new_history, model = send_with_fallback(client, CHAT_MODEL, config, history, user_message, **loop)
    else:
        start = tracer.now_ms()

        def unknown(name: str, args: dict) -> None:
            tracer.event(
                "tool",
                name or "(no name)",
                ok=False,
                args=preview(args, 160),
                result="unknown tool — the model was told the valid tool names",
            )

        try:
            response, new_history, model = send_with_fallback(
                client,
                CHAT_MODEL,
                config,
                history,
                user_message,
                on_fallback=tracer.on_fallback,
                on_unknown_tool=unknown,
                **loop,
            )
        except Exception:
            tracer.fill_llm_gaps(start, tracer.now_ms(), CHAT_MODEL, ok=False)
            raise
        tracer.fill_llm_gaps(start, tracer.now_ms(), model)
        tracer.usage = usage(response)
    text = (response.text or "").strip()
    if not text:
        text = "_(The tutor didn't return a text reply — try rephrasing or send another message.)_"
    return text, new_history, model
