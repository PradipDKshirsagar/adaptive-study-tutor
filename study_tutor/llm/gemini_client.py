"""Shared Gemini client with resilient retries and model fallback.

- Transient server errors (5xx) are retried inside the SDK with exponential backoff.
- 429 is NOT retried by the SDK: rag.py paces embeddings and honors retryDelay itself,
  and for chat a 429 means that model's quota is spent, so we fall back instead.
- If a model stays unavailable (or is retired) after retries, the next model in the fallback list is tried.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from typing import Any

from google import genai
from google.genai import errors, types

# Errors that mean "this model can't serve us right now" -> try the next model.
# 404 = model retired / not available to this account.
FALLBACK_ON = {404, 429, 500, 503, 504}

DEFAULT_FALLBACKS = "gemini-3.5-flash-lite"


def make_client(
    api_key: str | None = None, attempts: int = 5, initial_delay: float = 2.0, max_delay: float = 20.0
) -> genai.Client:
    """Defaults retry ~2s, 4s, 8s, 16s (+ jitter) ≈ 30-45s per model before giving up."""
    retry = types.HttpRetryOptions(
        attempts=attempts,  # including the original call
        initial_delay=initial_delay,
        max_delay=max_delay,
        http_status_codes=[408, 500, 502, 503, 504],
    )
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(retry_options=retry))


def candidate_models(primary: str) -> list[str]:
    """Primary model first, then GEMINI_FALLBACK_MODELS (comma-separated), deduped."""
    fallbacks = os.environ.get("GEMINI_FALLBACK_MODELS", DEFAULT_FALLBACKS)
    models = [primary] + [m.strip() for m in fallbacks.split(",") if m.strip()]
    return list(dict.fromkeys(models))


UnknownToolFn = Callable[[str, dict], None]


def _call_tool(call: Any, tools: dict[str, Callable], on_unknown: UnknownToolFn | None) -> types.Part:
    """Run one function call and wrap the outcome as a function-response part.

    Unlike the SDK's automatic function calling (which raises KeyError on a tool name the model
    invented), an unknown name or a failing tool is reported back to the model so it can recover.
    """
    name, args = call.name or "", dict(call.args or {})
    fn = tools.get(name)
    if fn is None:
        if on_unknown:
            on_unknown(name, args)
        response = {"error": f"Unknown tool '{name}'. Available tools: {', '.join(sorted(tools))}."}
    else:
        try:
            response = {"result": fn(**args)}
        except Exception as e:  # bad arguments etc. -> let the model see and fix it
            response = {"error": f"{type(e).__name__}: {e}"}
    # Built directly: Part.from_function_response() only accepts `id` in google-genai 3.x, and Python 3.10
    # installs 2.x. FunctionResponse.id exists in both, and it pairs the result with the model's call.
    return types.Part(
        function_response=types.FunctionResponse(id=getattr(call, "id", None), name=name, response=response)
    )


def run_tool_loop(
    chat: Any, message, tools: Sequence[Callable], max_calls: int, on_unknown: UnknownToolFn | None = None
) -> types.GenerateContentResponse:
    """Manual function-calling loop: send, run requested tools, send their results, repeat."""
    by_name = {t.__name__: t for t in tools}
    response = chat.send_message(message)
    used = 0
    while (calls := getattr(response, "function_calls", None)) and used < max_calls:
        calls = calls[: max_calls - used]
        used += len(calls)
        response = chat.send_message([_call_tool(c, by_name, on_unknown) for c in calls])
    return response


def send_with_fallback(
    client: genai.Client,
    primary_model: str,
    config: types.GenerateContentConfig | None,
    history: list[types.Content],
    message,
    on_fallback: Callable[[str, str, errors.APIError], None] | None = None,
    tools: Sequence[Callable] | None = None,
    max_tool_calls: int = 10,
    on_unknown_tool: UnknownToolFn | None = None,
) -> tuple[types.GenerateContentResponse, list[types.Content], str]:
    """Send one chat message, falling back across models on overload/quota errors.

    With `tools`, function calls are executed by run_tool_loop (pass a config with automatic
    function calling disabled). Returns (response, updated_history, model_used). A failed attempt
    never modifies `history`, so the caller can safely retry the same message.
    """
    models = candidate_models(primary_model)
    last_error: errors.APIError | None = None
    for i, model in enumerate(models):
        chat = client.chats.create(model=model, config=config, history=list(history))
        try:
            if tools:
                response = run_tool_loop(chat, message, tools, max_tool_calls, on_unknown_tool)
            else:
                response = chat.send_message(message)
            return response, chat.get_history(), model
        except errors.APIError as e:
            if e.code not in FALLBACK_ON:
                raise
            last_error = e
            if on_fallback and i + 1 < len(models):
                on_fallback(model, models[i + 1], e)
    assert last_error is not None
    raise last_error


def generate_with_fallback(
    client: genai.Client,
    models: list[str],
    contents,
    config: types.GenerateContentConfig | None = None,
    on_fallback: Callable[[str, str, errors.APIError], None] | None = None,
) -> tuple[types.GenerateContentResponse, str]:
    """Single stateless generate_content call, trying each model in order on overload/quota errors."""
    last_error: errors.APIError | None = None
    ordered = list(dict.fromkeys(models))
    for i, model in enumerate(ordered):
        try:
            return client.models.generate_content(model=model, contents=contents, config=config), model
        except errors.APIError as e:
            if e.code not in FALLBACK_ON:
                raise
            last_error = e
            if on_fallback and i + 1 < len(ordered):
                on_fallback(model, ordered[i + 1], e)
    if last_error is None:
        raise ValueError("No models given")
    raise last_error


def quota_kind(e: Exception) -> str | None:
    """For a 429: "daily" or "per-minute", from the quota ids Gemini puts in the error details."""
    if not isinstance(e, errors.APIError) or e.code != 429:
        return None
    blob = json.dumps(e.details, default=str) if e.details else str(e.message)
    if "PerDay" in blob:
        return "daily"
    if "PerMinute" in blob:
        return "per-minute"
    return None


def friendly_error(e: Exception) -> str:
    if isinstance(e, errors.APIError):
        if e.code == 503:
            return (
                "Gemini is overloaded right now (503) on every model tried. Wait a minute and send your message again."
            )
        if e.code == 404:
            return f"Model not available to this account (404): {e.message}"
        if e.code == 429:
            if quota_kind(e) == "daily":
                return (
                    "Daily free-tier quota used up (429) on every model tried. It resets at midnight Pacific "
                    "time; until then, use a paid key or try again tomorrow."
                )
            return (
                "Rate limit / quota reached (429) on every model tried. "
                "Wait a minute (or check your quota) and try again."
            )
        return f"Gemini API error {e.code}: {e.message}"
    return f"Unexpected error: {e}"
