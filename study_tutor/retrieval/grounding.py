"""Grounding checks: is the retrieved context good enough, and are the citations real?

1. Retrieval confidence (no API calls): how well the best passage covers the query's
   key terms, plus cosine similarity when vectors exist. Low confidence triggers
   corrective retrieval (query rewriting) and, if it stays low, an instruction to
   say the textbook doesn't cover it instead of answering from general knowledge.
2. Query rewriting (one small, structured LLM call, only when confidence is low).
3. Citation verification: every "(p. N)" in a reply must be a page that was actually
   retrieved; anything else is flagged in the UI as "not in sources".

The thresholds are heuristics; tune them with the evaluation harness for a given book.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from study_tutor.llm.gemini_client import generate_with_fallback
from study_tutor.retrieval.hybrid import RRF_K, Hit, HybridIndex, tokenize

TERM_COVERAGE_MIN = 0.5  # best passage should contain at least half of the query's key terms...
COSINE_MIN = 0.62        # ...or be this semantically close (when vectors exist)
MAX_REWRITES = 3
MAX_RANGE = 30           # "pp. 1-9999" won't expand into thousands of pages

# Words about the tutoring itself, not the subject: "quiz me on an important concept" has no topic to find.
_META = set("""quiz test question questions ask answer explain explanation help review revise practice drill
concept concepts idea ideas key important main topic topics textbook book chapter section page simple simply
terms term please tell give show me next another new again then one some something anything start let lets
study learn understand know think right wrong correct yes yeah yep nope ok okay sure thanks thank hi hello
hey sorry maybe idk dont don sure got it""".split())

# (p. 42) (pp. 12-14) (page 7) (pages 3, 5) [Page 42]
CITATION = re.compile(r"\((?:p\.|pp\.|page|pages)\s*(\d+(?:\s*[-–,]\s*\d+)*)\)|\[Page\s+(\d+)\]", re.IGNORECASE)


# ---------- retrieval confidence ----------

@dataclass
class Confidence:
    weak: bool
    term_coverage: float          # best share of query key terms found in one passage
    cosine: float | None          # best cosine similarity, if vectors were used
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def term_coverage(query: str, text: str) -> float:
    terms = set(tokenize(query)) - _META
    if not terms:
        return 1.0  # nothing to look for ("yes", "ok") -> not a retrieval problem
    return len(terms & set(tokenize(text))) / len(terms)


def retrieval_confidence(queries: Sequence[str], texts: Sequence[str],
                         cosines: Iterable[float | None] = ()) -> Confidence:
    """Strong if the best passage covers enough of ANY of the queries' key terms, or is semantically close."""
    if not texts:
        return Confidence(True, 0.0, None, "no passages retrieved")
    # Queries with no subject terms ("", "yes", "quiz me") say nothing about retrieval quality.
    topical = [q for q in queries if set(tokenize(q)) - _META]
    cov = max((term_coverage(q, t) for q in topical for t in texts), default=1.0)
    sims = [c for c in cosines if c is not None]
    cos = max(sims) if sims else None
    weak = cov < TERM_COVERAGE_MIN and (cos is None or cos < COSINE_MIN)
    reason = f"best passage covers {cov:.0%} of the key terms" + (f", cosine {cos:.2f}" if cos is not None else "")
    return Confidence(weak, round(cov, 3), None if cos is None else round(cos, 3), reason)


# ---------- corrective retrieval ----------

class Rewrites(BaseModel):
    queries: list[str] = Field(description="Up to 3 short search queries using the textbook's own terminology.")


def rewrite_queries(client: genai.Client, models: Sequence[str], message: str, source: str,
                    on_fallback=None) -> tuple[list[str], str]:
    """Ask a small model for better search queries. Returns (queries, model_used)."""
    prompt = (f'A student studying the textbook "{source}" wrote:\n"{message}"\n\n'
              f"Keyword and semantic search over the textbook found nothing relevant. Write up to {MAX_REWRITES} "
              "short, different search queries (3-8 words each) that use the standard technical terms a "
              "textbook would use for this topic. Expand abbreviations and fix typos. Don't answer the question.")
    config = types.GenerateContentConfig(temperature=0.2, response_mime_type="application/json",
                                         response_schema=Rewrites)
    response, model = generate_with_fallback(client, models, prompt, config, on_fallback=on_fallback)
    parsed = response.parsed if isinstance(response.parsed, Rewrites) else Rewrites.model_validate_json(response.text or "{}")
    seen, queries = {message.strip().casefold()}, []
    for q in parsed.queries:
        q = " ".join(q.split())
        if q and q.casefold() not in seen:
            seen.add(q.casefold())
            queries.append(q)
    return queries[:MAX_REWRITES], model


def fuse(result_lists: Sequence[Sequence[Hit]], top_k: int) -> list[Hit]:
    """Reciprocal Rank Fusion across several queries' hit lists (same index, so chunk idx identifies a hit)."""
    best: dict[int, Hit] = {}
    score: dict[int, float] = {}
    for hits in result_lists:
        for rank, h in enumerate(hits, 1):
            key = h.idx if h.idx >= 0 else id(h.chunk)
            score[key] = score.get(key, 0.0) + 1.0 / (RRF_K + rank)
            if key not in best or (h.rrf > best[key].rrf):
                best[key] = h
    order = sorted(score, key=score.get, reverse=True)[:top_k]
    return [best[k] for k in order]


def corrective_search(client: genai.Client, index: HybridIndex, rewrites: Sequence[str],
                      first: Sequence[Hit], top_k: int) -> tuple[list[Hit], str]:
    lists, mode = [list(first)], "bm25"
    for q in rewrites:
        hits, m = index.search(client, q, top_k=top_k)
        lists.append(hits)
        mode = "hybrid" if m == "hybrid" else mode
    return fuse(lists, top_k), mode


# ---------- citation verification ----------

def pages_in(spec: str) -> list[int]:
    """'12-14, 20' -> [12, 13, 14, 20]"""
    pages: list[int] = []
    for part in spec.split(","):
        m = re.fullmatch(r"(\d+)(?:\s*[-–]\s*(\d+))?", part.strip())
        if not m:
            continue
        lo = int(m[1])
        hi = int(m[2]) if m[2] else lo
        if hi < lo or hi - lo > MAX_RANGE:
            hi = lo
        pages.extend(range(lo, hi + 1))
    return pages


def cited_pages(text: str) -> list[int]:
    """Pages cited outside fenced code blocks, in order of first appearance."""
    segments = (text or "").split("```")
    found: list[int] = []
    for seg in segments[::2]:
        for m in CITATION.finditer(seg):
            found.extend(pages_in(m.group(1) or m.group(2)))
    return list(dict.fromkeys(found))


def check_citations(text: str, allowed_pages: Iterable[int]) -> dict:
    allowed = set(allowed_pages)
    cited = cited_pages(text)
    return {"cited": cited, "unsupported": [p for p in cited if p not in allowed]}
