"""Local RAG: PDF extraction, chunking, Gemini embeddings, NumPy cosine search."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from google import genai
from google.genai import errors, types
from pypdf import PdfReader

from study_tutor.config import (
    CHECKPOINT_FILE,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKS_FILE,
    EMBED_BATCH_SIZE,
    EMBED_DIM,
    EMBED_MAX_RETRIES,
    EMBED_MODEL,
    EMBED_REQUESTS_PER_MINUTE,
    EMBEDDINGS_FILE,
    SAMPLE_DIR,
)

ProgressFn = Callable[[float, str], None]
WaitFn = Callable[[float, str], None]  # (seconds, reason)
_RETRYABLE = {429, 500, 502, 503, 504}


class RateLimiter:
    """Sliding 60s window. Each text embedded counts as one request (Gemini quota semantics)."""

    def __init__(self, per_minute: int, window: float = 60.0):
        self.per_minute = max(1, per_minute)
        self.window = window
        self._events: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def _used(self, now: float) -> int:
        while self._events and now - self._events[0][0] >= self.window:
            self._events.popleft()
        return sum(n for _, n in self._events)

    def try_acquire(self, n: int) -> bool:
        """Non-blocking: reserve capacity if available right now."""
        with self._lock:
            now = time.monotonic()
            if self._used(now) + n <= self.per_minute:
                self._events.append((now, n))
                return True
            return False

    def acquire(self, n: int, on_wait: WaitFn | None = None) -> None:
        n = min(n, self.per_minute)
        while True:
            with self._lock:
                now = time.monotonic()
                if self._used(now) + n <= self.per_minute:
                    self._events.append((now, n))
                    return
                wait = self.window - (now - self._events[0][0]) + 0.05
            if on_wait:
                on_wait(wait, "Pacing for free-tier rate limit")
            time.sleep(wait)


_LIMITER = RateLimiter(EMBED_REQUESTS_PER_MINUTE)


def _retry_delay(err: errors.APIError) -> float | None:
    """Extract the server-suggested delay (RetryInfo.retryDelay or 'retry in Ns')."""
    details = err.details.get("error", {}).get("details", []) if isinstance(err.details, dict) else []
    for d in details:
        if isinstance(d, dict) and "retryDelay" in d:
            m = re.match(r"([\d.]+)s", str(d["retryDelay"]))
            if m:
                return float(m.group(1))
    m = re.search(r"retry in ([\d.]+)s", err.message or "")
    return float(m.group(1)) if m else None


@dataclass
class TextbookIndex:
    chunks: list[dict]  # [{"page": int, "text": str}]
    embeddings: np.ndarray  # (n, EMBED_DIM), L2-normalized float32
    source: str

    def __len__(self) -> int:
        return len(self.chunks)


# ---------- extraction & chunking ----------


def extract_pages(pdf_file: BinaryIO, on_progress: ProgressFn | None = None) -> list[tuple[int, str]]:
    reader = PdfReader(pdf_file)
    total = len(reader.pages)
    pages: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # malformed page: skip rather than abort the whole book
            text = ""
        text = " ".join(text.split())
        if text:
            pages.append((i, text))
        if on_progress:
            on_progress(i / total, f"Extracting page {i}/{total}")
    return pages


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if len(text) <= size:
        return [text]
    chunks, start, step = [], 0, size - overlap
    while start < len(text):
        end = min(start + size, len(text))
        # Prefer breaking on whitespace so words aren't split.
        if end < len(text):
            space = text.rfind(" ", start + step // 2, end)
            if space != -1:
                end = space
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return [c for c in chunks if c]


def build_chunks(pages: list[tuple[int, str]]) -> list[dict]:
    return [{"page": p, "text": c} for p, text in pages for c in chunk_text(text)]


# ---------- embeddings ----------


def _normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vecs / norms).astype(np.float32)


class RateLimited(RuntimeError):
    """Raised by embed_texts(block=False) when the local rate budget is exhausted."""


def embed_texts(
    client: genai.Client,
    texts: list[str],
    task_type: str,
    retries: int = EMBED_MAX_RETRIES,
    on_wait: WaitFn | None = None,
    block: bool = True,
) -> np.ndarray:
    """block=False: never sleep — raise immediately on local budget exhaustion or API errors."""
    config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM)
    if not block:
        retries = 1
    for attempt in range(retries):
        if block:
            _LIMITER.acquire(len(texts), on_wait)
        elif not _LIMITER.try_acquire(len(texts)):
            raise RateLimited("Embedding rate budget exhausted")
        try:
            result = client.models.embed_content(model=EMBED_MODEL, contents=texts, config=config)
            vecs = np.array([e.values for e in result.embeddings], dtype=np.float32)
            return _normalize(vecs)
        except errors.APIError as e:
            if e.code not in _RETRYABLE or attempt == retries - 1:
                raise
            suggested = _retry_delay(e)
            wait = (suggested + 1.0) if suggested is not None else min(2**attempt * 2, 60)
            if on_wait:
                on_wait(wait, f"API returned {e.code}; retry {attempt + 1}/{retries - 1}")
            time.sleep(wait)
    raise RuntimeError("unreachable")


# ---------- resumable checkpoint ----------


def fingerprint(chunks: list[dict]) -> str:
    h = hashlib.sha256(f"{EMBED_MODEL}:{EMBED_DIM}".encode())
    for c in chunks:
        h.update(f"{c['page']}\x00{c['text']}\x01".encode())
    return h.hexdigest()


def _load_checkpoint(fingerprint: str) -> np.ndarray | None:
    if not CHECKPOINT_FILE.exists():
        return None
    try:
        with np.load(CHECKPOINT_FILE) as data:
            if str(data["fingerprint"]) == fingerprint:
                return data["embeddings"].astype(np.float32)
    except (OSError, ValueError, KeyError):
        pass
    return None


def _save_checkpoint(fingerprint: str, embeddings: np.ndarray) -> None:
    tmp = CHECKPOINT_FILE.with_name(CHECKPOINT_FILE.stem + ".tmp.npz")
    np.savez(tmp, fingerprint=np.array(fingerprint), embeddings=embeddings)
    tmp.replace(CHECKPOINT_FILE)


# ---------- index lifecycle ----------


def build_index(
    client: genai.Client, pdf_file: BinaryIO, source: str, on_progress: ProgressFn | None = None
) -> TextbookIndex:
    report = on_progress or (lambda *_: None)

    pages = extract_pages(pdf_file, lambda f, m: report(f * 0.15, m))
    if not pages:
        raise ValueError("No extractable text found. The PDF may be scanned images (needs OCR).")
    return embed_chunks(client, build_chunks(pages), source, on_progress=report)


def embed_chunks(
    client: genai.Client, chunks: list[dict], source: str, on_progress: ProgressFn | None = None
) -> TextbookIndex:
    """Embed pre-built chunks (paced, resumable via checkpoint) and persist the vector index."""
    report = on_progress or (lambda *_: None)
    total = len(chunks)
    fp = fingerprint(chunks)

    # Resume from a previous interrupted run of the same PDF, if any.
    done_vecs = _load_checkpoint(fp)
    embeddings = done_vecs if done_vecs is not None else np.empty((0, EMBED_DIM), np.float32)
    if len(embeddings):
        report(0.15 + 0.85 * len(embeddings) / total, f"Resuming: {len(embeddings)}/{total} chunks already embedded")

    def frac() -> float:
        return 0.15 + 0.85 * len(embeddings) / total

    def on_wait(seconds: float, reason: str) -> None:
        report(frac(), f"{reason} — waiting {seconds:.0f}s ({len(embeddings)}/{total} chunks)")

    for start in range(len(embeddings), total, EMBED_BATCH_SIZE):
        batch = [c["text"] for c in chunks[start : start + EMBED_BATCH_SIZE]]
        vecs = embed_texts(client, batch, "RETRIEVAL_DOCUMENT", on_wait=on_wait)
        embeddings = np.vstack([embeddings, vecs])
        _save_checkpoint(fp, embeddings)
        report(frac(), f"Embedded {len(embeddings)}/{total} chunks")

    index = TextbookIndex(chunks=chunks, embeddings=embeddings, source=source)
    save_index(index)
    CHECKPOINT_FILE.unlink(missing_ok=True)
    return index


def save_index(index: TextbookIndex) -> None:
    CHUNKS_FILE.write_text(
        json.dumps({"source": index.source, "chunks": index.chunks}, ensure_ascii=False),
        encoding="utf-8",
    )
    np.save(EMBEDDINGS_FILE, index.embeddings)


def load_index(chunks_file: Path | None = None, embeddings_file: Path | None = None) -> TextbookIndex | None:
    """Load a saved index; by default the local one (paths resolved at call time, so tests can redirect them)."""
    chunks_file, embeddings_file = chunks_file or CHUNKS_FILE, embeddings_file or EMBEDDINGS_FILE
    if not (chunks_file.exists() and embeddings_file.exists()):
        return None
    try:
        data = json.loads(chunks_file.read_text(encoding="utf-8"))
        embeddings = np.load(embeddings_file)
    except (OSError, ValueError):
        return None
    chunks = data.get("chunks", []) if isinstance(data, dict) else data
    if len(chunks) != embeddings.shape[0] or embeddings.shape[1] != EMBED_DIM:
        return None  # stale / mismatched index
    return TextbookIndex(
        chunks=chunks,
        embeddings=embeddings.astype(np.float32),
        source=data.get("source", "unknown") if isinstance(data, dict) else "unknown",
    )


def load_sample_index(sample_dir: Path | None = None) -> TextbookIndex | None:
    """The sample book shipped in sample_book/ (chunks + Gemini vectors) for the hosted demo."""
    sample_dir = sample_dir or SAMPLE_DIR
    return load_index(sample_dir / "textbook_chunks.json", sample_dir / "textbook_embeddings.npy")


def is_navigation_page(text: str) -> bool:
    """Table-of-contents / index text ("Section 8.1: Comments ......... 22").

    Its signature is dot leaders; code never has 10+ dots in a row, so Ruby ranges like 1...10
    and number-heavy examples are kept. Such chunks match almost every query by keyword but
    teach nothing, so they are excluded from retrieval (they stay in the index, so the index
    fingerprint and any saved vectors are unaffected).
    """
    return len(re.findall(r"\.{10,}", text)) >= 2 or text.lower().lstrip().startswith(("contents", "table of contents"))


def navigation_mask(chunks: list[dict]) -> np.ndarray:
    """True for chunks to leave out of retrieval (never all of them, for tiny documents)."""
    mask = np.array([is_navigation_page(c["text"]) for c in chunks], dtype=bool)
    return mask if not mask.all() else np.zeros(len(chunks), dtype=bool)


def search(client: genai.Client, index: TextbookIndex, query: str, top_k: int = 4) -> list[tuple[float, dict]]:
    q = embed_texts(client, [query], "RETRIEVAL_QUERY")[0]
    scores = index.embeddings @ q  # cosine similarity (both sides normalized)
    if "_skip" not in index.__dict__:
        index._skip = navigation_mask(index.chunks)
    scores = np.where(index._skip, -np.inf, scores)
    top_k = min(top_k, int((~index._skip).sum()))
    k = max(1, min(top_k, len(index)))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return [(float(scores[i]), index.chunks[i]) for i in top]
