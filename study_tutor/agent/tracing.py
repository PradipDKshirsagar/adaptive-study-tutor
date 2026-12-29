"""Lightweight agent tracing: what the tutor did in one turn, in order, with timings.

- `span()` times an explicit step (retrieval, prompt building, a generate call).
- `wrap_tool()` records every call the agent makes to a Python tool (args, result, time).
  The tool loop runs inside one send_with_fallback() call, so the gaps *between* tool calls
  are the model's own round-trips; `fill_llm_gaps()` turns those gaps into "Gemini call"
  steps labelled with what the model decided next.
- `to_dict()` is JSON-safe, so a trace can live in st.session_state and be rendered later.
"""

from __future__ import annotations

import functools
import re
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

PREVIEW_CHARS = 240


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def preview(value: Any, limit: int = PREVIEW_CHARS) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def usage(response: Any) -> dict:
    """Token counts from a Gemini response, if the API reported them."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return {}
    out = {
        "prompt": getattr(meta, "prompt_token_count", None),
        "output": getattr(meta, "candidates_token_count", None),
        "total": getattr(meta, "total_token_count", None),
    }
    return {k: v for k, v in out.items() if isinstance(v, int)}


@dataclass
class Step:
    kind: str  # "llm" | "tool" | "retrieve" | "augment" | "fallback" | "event"
    name: str
    start_ms: float
    ms: float = 0.0
    ok: bool = True
    detail: dict = field(default_factory=dict)


class Tracer:
    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self.steps: list[Step] = []
        self.usage: dict = {}

    def now_ms(self) -> float:
        return _ms(time.perf_counter() - self._t0)

    @contextmanager
    def span(self, kind: str, name: str, **detail):
        """Time a block. Yields the step's detail dict so the block can add results."""
        step = Step(kind, name, self.now_ms(), detail=dict(detail))
        self.steps.append(step)
        try:
            yield step.detail
        except Exception as e:
            step.ok = False
            step.detail["error"] = preview(e, 160)
            raise
        finally:
            step.ms = round(self.now_ms() - step.start_ms, 1)

    def event(self, kind: str, name: str, ok: bool = True, **detail) -> None:
        self.steps.append(Step(kind, name, self.now_ms(), ok=ok, detail=dict(detail)))

    def on_fallback(self, failed: str, nxt: str, error: Exception) -> None:
        code = getattr(error, "code", None)
        self.event(
            "fallback",
            f"{failed} → {nxt}",
            ok=False,
            failed=failed,
            to=nxt,
            error=f"{code}" if code else preview(error, 80),
        )

    def wrap_tool(self, fn: Callable) -> Callable:
        """Same name/signature/docstring (so the SDK builds the same declaration), plus tracing."""

        @functools.wraps(fn)
        def traced(*args, **kwargs):
            with self.span("tool", fn.__name__, args=preview(_fmt_args(args, kwargs), 200)) as d:
                result = fn(*args, **kwargs)
                d["result"] = preview(result)
                pages = re.findall(r"\[Page (\d+)\]", str(result))
                if pages:
                    d["pages"] = list(dict.fromkeys(int(p) for p in pages))
                return result

        return traced

    def fill_llm_gaps(self, start_ms: float, end_ms: float, model: str, ok: bool = True) -> None:
        """Insert a "Gemini call" step for each gap between tool/fallback steps in [start, end]."""
        inner = sorted(
            (s for s in self.steps if s.kind in ("tool", "fallback") and s.start_ms >= start_ms),
            key=lambda s: s.start_ms,
        )
        # During a fallback the earlier gaps belong to the model that failed.
        current = next((s.detail["failed"] for s in inner if s.kind == "fallback"), model)
        cursor, ordered = start_ms, []
        for s in inner:
            if s.kind == "fallback":
                ordered.append(
                    Step(
                        "llm",
                        current,
                        cursor,
                        round(s.start_ms - cursor, 1),
                        ok=False,
                        detail={"decision": f"failed ({s.detail['error']}) — falling back"},
                    )
                )
                current = s.detail["to"]
            else:
                ordered.append(
                    Step("llm", current, cursor, round(s.start_ms - cursor, 1), detail={"decision": f"call {s.name}()"})
                )
            ordered.append(s)
            cursor = s.start_ms + s.ms
        ordered.append(
            Step(
                "llm",
                current,
                cursor,
                round(end_ms - cursor, 1),
                ok=ok,
                detail={"decision": "final reply" if ok else "failed"},
            )
        )
        inner_ids = {id(s) for s in inner}
        # Rebuild in true order: model call -> the tool it requested -> next model call ...
        self.steps = [s for s in self.steps if id(s) not in inner_ids] + ordered

    def to_dict(self) -> dict:
        steps = sorted(self.steps, key=lambda s: s.start_ms)  # stable: ties keep causal order
        total = max([s.start_ms + s.ms for s in steps] + [self.now_ms() if not steps else 0])
        return {
            "total_ms": round(total, 1),
            "usage": dict(self.usage),
            "steps": [asdict(s) for s in steps],
            "counts": {
                "llm": sum(s.kind == "llm" for s in steps),
                "tool": sum(s.kind == "tool" for s in steps),
                "fallback": sum(s.kind == "fallback" for s in steps),
            },
        }


def _fmt_args(args: tuple, kwargs: dict) -> str:
    parts = [repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()]
    return ", ".join(parts)
