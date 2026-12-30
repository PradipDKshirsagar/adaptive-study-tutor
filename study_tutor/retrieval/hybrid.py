"""Hybrid retrieval: BM25 (sparse, local) + Gemini embeddings (dense) fused with Reciprocal Rank Fusion.

Pipeline
  1. Sparse:  BM25 over a local inverted index      -> always available, zero API calls
  2. Dense:   cosine similarity over Gemini vectors  -> semantic matches (synonyms, paraphrases)
  3. Fusion:  RRF score = sum(1 / (k + rank_i))      -> robust to differing score scales
If the dense side is unavailable (no vectors yet, or the embedding API is busy),
retrieval degrades gracefully to BM25-only instead of failing.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from google import genai

from study_tutor.config import BASE_DIR, SAMPLE_DIR
from study_tutor.retrieval import rag

LITE_CHUNKS_FILE = BASE_DIR / "lite_chunks.json"
RRF_K = 60
CANDIDATES = 20  # per retriever, before fusion

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set(
    """a an and are as at be been but by can could did do does for from had has have how i if in
into is it its may more most no not of on or other our over so some such than that the their them then
there these they this those to was we were what when where which while who why will with would you your
he his her also each one about after before between both during""".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


class BM25:
    """Okapi BM25 with an inverted index (memory ~ O(total tokens), no dense term matrix)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.n = k1, len(texts)
        postings: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        lengths = np.zeros(max(self.n, 1), dtype=np.float32)
        for i, text in enumerate(texts):
            tf = Counter(tokenize(text))
            lengths[i] = sum(tf.values())
            for term, count in tf.items():
                postings[term][0].append(i)
                postings[term][1].append(count)
        avg = float(lengths.mean()) or 1.0
        self.norm = k1 * (1 - b + b * lengths / avg)
        self.postings = {t: (np.array(ids), np.array(tfs, dtype=np.float32)) for t, (ids, tfs) in postings.items()}
        self.idf = {
            t: math.log(1 + (self.n - len(ids) + 0.5) / (len(ids) + 0.5)) for t, (ids, _) in self.postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for term in set(tokenize(query)):
            if term in self.postings:
                ids, tfs = self.postings[term]
                s[ids] += self.idf[term] * tfs * (self.k1 + 1) / (tfs + self.norm[ids])
        return s


@dataclass
class Hit:
    chunk: dict
    rrf: float
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    cosine: float | None = None
    idx: int = -1  # position in HybridIndex.chunks


@dataclass
class HybridIndex:
    chunks: list[dict]
    source: str
    embeddings: np.ndarray | None = None  # normalized (n, 768) or None => sparse-only
    bm25: BM25 = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.bm25 = BM25([c["text"] for c in self.chunks])
        self.skip = rag.navigation_mask(self.chunks)  # contents/index pages: kept, but never retrieved

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def has_vectors(self) -> bool:
        return self.embeddings is not None

    def rank(
        self,
        query: str,
        query_vec: np.ndarray | None = None,
        top_k: int = 4,
        use_sparse: bool = True,
        use_dense: bool = True,
    ) -> list[Hit]:
        """Pure ranking (no API calls): BM25 and/or cosine candidates fused with RRF.

        `query_vec` must be a normalized RETRIEVAL_QUERY embedding; without it the dense
        side is skipped. Used by `search()` and by the offline evaluation harness.
        """
        hits: dict[int, Hit] = {}

        def add(idx: int, rank: int) -> Hit:
            h = hits.setdefault(idx, Hit(chunk=self.chunks[idx], rrf=0.0, idx=idx))
            h.rrf += 1.0 / (RRF_K + rank)
            return h

        if use_sparse:
            sparse = np.where(self.skip, 0.0, self.bm25.scores(query))
            for rank, i in enumerate(_top(sparse, CANDIDATES), start=1):
                if sparse[i] <= 0:
                    break
                h = add(int(i), rank)
                h.bm25_rank, h.bm25_score = rank, float(sparse[i])

        if use_dense and query_vec is not None and self.has_vectors:
            cos = np.where(self.skip, -np.inf, self.embeddings @ query_vec)
            for rank, i in enumerate(_top(cos, CANDIDATES), start=1):
                if self.skip[i]:
                    break
                h = add(int(i), rank)
                h.dense_rank, h.cosine = rank, float(cos[i])

        return sorted(hits.values(), key=lambda h: -h.rrf)[:top_k]

    def search(self, client: genai.Client | None, query: str, top_k: int = 4) -> tuple[list[Hit], str]:
        """Returns (hits, mode) where mode is 'hybrid' or 'bm25'."""
        q = None
        if self.has_vectors and client is not None:
            try:
                q = rag.embed_texts(client, [query], "RETRIEVAL_QUERY", block=False)[0]
            except Exception:
                q = None  # embedding API busy/quota -> keep the BM25 results
        return self.rank(query, q, top_k), ("hybrid" if q is not None else "bm25")


def _top(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, scores.size)
    if k == 0:
        return np.array([], dtype=int)
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]


# ---------- persistence ----------


def save_chunks(chunks: list[dict], source: str) -> None:
    LITE_CHUNKS_FILE.write_text(json.dumps({"source": source, "chunks": chunks}, ensure_ascii=False), encoding="utf-8")


def load_sample_index(sample_dir: Path | None = None) -> HybridIndex | None:
    """The bundled sample book (chunks + Gemini vectors), or None if it's missing or mismatched."""
    sample_dir = sample_dir or SAMPLE_DIR
    vec = rag.load_index(sample_dir / "textbook_chunks.json", sample_dir / "textbook_embeddings.npy")
    return HybridIndex(chunks=vec.chunks, source=vec.source, embeddings=vec.embeddings) if vec else None


def load_hybrid_index() -> HybridIndex | None:
    """Prefer lite_chunks.json; attach the shared Gemini vector index only if it matches the same chunks."""
    vector_index = rag.load_index()
    if LITE_CHUNKS_FILE.exists():
        try:
            data = json.loads(LITE_CHUNKS_FILE.read_text(encoding="utf-8"))
            chunks, source = data["chunks"], data.get("source", "unknown")
        except (OSError, ValueError, KeyError):
            return None
        vectors = None
        if vector_index and rag.fingerprint(vector_index.chunks) == rag.fingerprint(chunks):
            vectors = vector_index.embeddings
        return HybridIndex(chunks=chunks, source=source, embeddings=vectors)
    if vector_index:  # built by the full app (app.py) — reuse it
        return HybridIndex(chunks=vector_index.chunks, source=vector_index.source, embeddings=vector_index.embeddings)
    return None
