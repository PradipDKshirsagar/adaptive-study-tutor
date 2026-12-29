"""Retrieval evaluation: BM25 vs. dense vectors vs. hybrid (RRF) on the indexed textbook.

    python -m evaluation.run_eval                 # build dataset once (cached), then score
    python -m evaluation.run_eval --n 100 --regenerate

Method
  1. Sample N chunks from the index (fixed seed; very short chunks skipped).
  2. Ask Gemini for ONE question per chunk, phrased the way a student would ask it.
     (Batched: 10 chunks per call. Cached in evaluation/dataset.json.)
  3. Embed the questions with RETRIEVAL_QUERY (cached in evaluation/query_vectors.npy).
  4. For each retriever, rank all chunks with the app's own HybridIndex.rank() and check
     where the source chunk lands: Hit@1/3/5, MRR@10, plus page-level Hit@3
     (the right page in the top 3, since neighbouring chunks overlap).

Everything after dataset creation is local and deterministic.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
from google.genai import types
from pydantic import BaseModel

from study_tutor.agent.lite_tutor import LITE_MODELS
from study_tutor.llm.gemini_client import generate_with_fallback, make_client
from study_tutor.retrieval import hybrid, rag

HERE = Path(__file__).resolve().parent
DATASET_FILE = HERE / "dataset.json"
VECTORS_FILE = HERE / "query_vectors.npy"
RESULTS_MD = HERE / "results.md"
RESULTS_JSON = HERE / "results.json"

MIN_CHUNK_CHARS = 300
GEN_BATCH = 10
K_VALUES = (1, 3, 5)
MRR_DEPTH = 10
MODES = {  # name -> (use_sparse, use_dense)
    "BM25 (sparse)": (True, False),
    "Vectors (dense)": (False, True),
    "Hybrid (RRF)": (True, True),
}


# ---------------- dataset ----------------


class GeneratedQuestion(BaseModel):
    id: int
    question: str


def _generation_prompt(batch: list[tuple[int, dict]]) -> str:
    passages = "\n\n".join(f"[id={i}] {c['text']}" for i, c in batch)
    return f"""You are creating a retrieval test set from a textbook.
For EACH passage below, write ONE question that a student might ask and that this passage answers.
Write it the way a student would naturally ask it, in their own words; do not copy long phrases verbatim.
The question must be answerable from that passage alone. Return one item per id.

{passages}"""


def sample_chunks(index: hybrid.HybridIndex, n: int, seed: int = 42) -> list[int]:
    # contents pages are skipped at retrieval time, so a question sourced from one could never be found
    eligible = [i for i, c in enumerate(index.chunks) if len(c["text"]) >= MIN_CHUNK_CHARS and not index.skip[i]]
    random.Random(seed).shuffle(eligible)
    return sorted(eligible[:n])


def build_dataset(client, index: hybrid.HybridIndex, n: int) -> list[dict]:
    ids = sample_chunks(index, n)
    config = types.GenerateContentConfig(
        temperature=0.4, response_mime_type="application/json", response_schema=list[GeneratedQuestion]
    )
    items: list[dict] = []
    for start in range(0, len(ids), GEN_BATCH):
        batch = [(i, index.chunks[i]) for i in ids[start : start + GEN_BATCH]]
        response, model = generate_with_fallback(client, LITE_MODELS, _generation_prompt(batch), config)
        parsed = response.parsed or [GeneratedQuestion(**q) for q in json.loads(response.text or "[]")]
        wanted = {i for i, _ in batch}
        for q in parsed:
            if q.id in wanted and q.question.strip():
                items.append(
                    {
                        "chunk": q.id,
                        "page": index.chunks[q.id]["page"],
                        "question": q.question.strip(),
                        "generator": model,
                    }
                )
        print(f"  generated {len(items)}/{len(ids)} questions", flush=True)
    return items


def embed_questions(client, questions: list[str]) -> np.ndarray:
    out = []
    for start in range(0, len(questions), rag.EMBED_BATCH_SIZE):
        out.append(
            rag.embed_texts(
                client,
                questions[start : start + rag.EMBED_BATCH_SIZE],
                "RETRIEVAL_QUERY",
                on_wait=lambda s, why: print(f"  {why} — waiting {s:.0f}s", flush=True),
            )
        )
    return np.vstack(out) if out else np.empty((0, rag.EMBED_DIM), np.float32)


def load_or_build(client, index: hybrid.HybridIndex, n: int, regenerate: bool) -> tuple[list[dict], np.ndarray | None]:
    fp = rag.fingerprint(index.chunks)
    if DATASET_FILE.exists() and not regenerate:
        data = json.loads(DATASET_FILE.read_text())
        if data.get("index_fingerprint") == fp:
            vecs = np.load(VECTORS_FILE) if VECTORS_FILE.exists() else None
            if vecs is not None and len(vecs) != len(data["items"]):
                vecs = None
            if vecs is None and index.has_vectors:
                if client is None:
                    print("No GEMINI_API_KEY: skipping dense/hybrid (question vectors not cached yet).")
                else:
                    vecs = embed_questions(client, [it["question"] for it in data["items"]])
                    np.save(VECTORS_FILE, vecs)
            print(f"Using cached dataset: {len(data['items'])} questions")
            return data["items"], vecs
        print("Cached dataset is for a different index — regenerating.")
    if client is None:
        sys.exit("GEMINI_API_KEY is required once to generate the evaluation questions.")
    print(f"Generating {n} questions with {LITE_MODELS[0]} (batched, {GEN_BATCH}/call)…")
    items = build_dataset(client, index, n)
    DATASET_FILE.write_text(
        json.dumps(
            {"source": index.source, "index_fingerprint": fp, "created": date.today().isoformat(), "items": items},
            indent=1,
            ensure_ascii=False,
        )
    )
    vecs = None
    if index.has_vectors:
        print("Embedding questions…")
        vecs = embed_questions(client, [it["question"] for it in items])
        np.save(VECTORS_FILE, vecs)
    return items, vecs


def drop_unreachable(
    index: hybrid.HybridIndex, items: list[dict], vecs: np.ndarray | None
) -> tuple[list[dict], np.ndarray | None, int]:
    """Remove cached questions whose source chunk retrieval always skips (contents pages).
    Datasets built before that filter existed still contain them; their vectors are dropped in step."""
    keep = [i for i, it in enumerate(items) if not index.skip[it["chunk"]]]
    if len(keep) == len(items):
        return items, vecs, 0
    return [items[i] for i in keep], (vecs[keep] if vecs is not None else None), len(items) - len(keep)


# ---------------- scoring ----------------


@dataclass
class Scores:
    hit: dict[int, float]
    mrr: float
    page_hit3: float
    ms_per_query: float
    n: int


def score(
    index: hybrid.HybridIndex, items: list[dict], vecs: np.ndarray | None, use_sparse: bool, use_dense: bool
) -> Scores:
    hits = {k: 0 for k in K_VALUES}
    rr, page3 = 0.0, 0
    t0 = time.perf_counter()
    for i, it in enumerate(items):
        q_vec = vecs[i] if (use_dense and vecs is not None) else None
        ranked = index.rank(it["question"], q_vec, top_k=MRR_DEPTH, use_sparse=use_sparse, use_dense=use_dense)
        ids = [h.idx for h in ranked]
        if it["chunk"] in ids:
            pos = ids.index(it["chunk"]) + 1
            rr += 1.0 / pos
            for k in K_VALUES:
                hits[k] += pos <= k
        page3 += it["page"] in [h.chunk["page"] for h in ranked[:3]]
    n = max(len(items), 1)
    return Scores(
        hit={k: v / n for k, v in hits.items()},
        mrr=rr / n,
        page_hit3=page3 / n,
        ms_per_query=1000 * (time.perf_counter() - t0) / n,
        n=len(items),
    )


def complementarity(index: hybrid.HybridIndex, items: list[dict], vecs: np.ndarray, k: int = 5) -> dict[str, int]:
    """Which retriever alone puts the source chunk in its top k: shows whether fusion has anything to add."""
    out = {"both": 0, "only_bm25": 0, "only_dense": 0, "neither": 0}
    for i, it in enumerate(items):
        sparse = it["chunk"] in [
            h.idx for h in index.rank(it["question"], None, top_k=k, use_sparse=True, use_dense=False)
        ]
        dense = it["chunk"] in [
            h.idx for h in index.rank(it["question"], vecs[i], top_k=k, use_sparse=False, use_dense=True)
        ]
        out["both" if sparse and dense else "only_bm25" if sparse else "only_dense" if dense else "neither"] += 1
    return out


def evaluate(index: hybrid.HybridIndex, items: list[dict], vecs: np.ndarray | None) -> dict[str, Scores]:
    results = {}
    for name, (sparse, dense) in MODES.items():
        if dense and (vecs is None or not index.has_vectors):
            continue
        results[name] = score(index, items, vecs, sparse, dense)
    return results


# ---------------- reporting ----------------


def to_markdown(
    results: dict[str, Scores],
    index: hybrid.HybridIndex,
    items: list[dict],
    comp: dict[str, int] | None = None,
    dropped: int = 0,
) -> str:
    best = {col: max(getattr_or(s, col) for s in results.values()) for col in ("h1", "h3", "h5", "mrr", "p3")}

    def cell(s: Scores, col: str) -> str:
        v = getattr_or(s, col)
        txt = f"{v:.3f}" if col == "mrr" else f"{100 * v:.1f}%"
        return f"**{txt}**" if abs(v - best[col]) < 1e-12 and len(results) > 1 else txt

    rows = "\n".join(
        f"| {name} | {cell(s, 'h1')} | {cell(s, 'h3')} | {cell(s, 'h5')} | "
        f"{cell(s, 'mrr')} | {cell(s, 'p3')} | {s.ms_per_query:.2f} |"
        for name, s in results.items()
    )
    generators = sorted({it.get("generator", "?") for it in items})
    extra = ""
    if comp:
        extra += (
            f"- **Who finds the source chunk (top 5):** both retrievers {comp['both']}, only BM25 {comp['only_bm25']}, "
            f"only vectors {comp['only_dense']}, neither {comp['neither']}. Fusion can only add the "
            f"single-retriever finds, and it can push a find out of the top k when the other retriever ranks it low.\n"
        )
    if dropped:
        extra += (
            f"- {dropped} cached questions were left out because their source is a table-of-contents page, "
            "which retrieval skips.\n"
        )
    return f"""# Retrieval evaluation

**Book:** {index.source} · **Chunks:** {len(index):,} · **Questions:** {len(items)} · **Run:** {date.today().isoformat()}

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@{MRR_DEPTH} | Page Hit@3 | ms/query (local) |
|---|---|---|---|---|---|---|
{rows}

- **Hit@k**: share of questions whose *source chunk* is in the top k results. **MRR**: mean reciprocal rank of the source chunk.
- **Page Hit@3**: the source *page* appears in the top 3 (neighbouring chunks overlap, so this is closer to what a student sees).
- Questions were generated by {", ".join(generators)} from {len(items)} randomly sampled chunks (seed 42, chunks ≥ {MIN_CHUNK_CHARS} chars),
  phrased "the way a student would ask". Dense vectors: `{rag.EMBED_MODEL}` ({rag.EMBED_DIM}-d). Fusion: RRF with k={hybrid.RRF_K}.
{extra}- Caveat: one synthetic question per chunk is a proxy for real student queries; treat differences of a few points as noise.

Reproduce: `python -m evaluation.run_eval`
"""  # noqa: E501 - prompt/report text: its line breaks are part of the output


def getattr_or(s: Scores, col: str) -> float:
    return {"h1": s.hit[1], "h3": s.hit[3], "h5": s.hit[5], "mrr": s.mrr, "p3": s.page_hit3}[col]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=60, help="number of questions to generate (default 60)")
    ap.add_argument("--regenerate", action="store_true", help="ignore the cached dataset")
    args = ap.parse_args(argv)

    index = hybrid.load_hybrid_index()
    if index is None:
        sys.exit("No index found. Index a PDF in the app first.")
    if not index.has_vectors:
        print("Note: this index has no vectors — only BM25 will be evaluated. Add vectors in the app first.")
    client = make_client() if os.environ.get("GEMINI_API_KEY") else None

    items, vecs = load_or_build(client, index, args.n, args.regenerate)
    items, vecs, dropped = drop_unreachable(index, items, vecs)
    if dropped:
        print(f"Left out {dropped} questions sourced from table-of-contents pages (retrieval skips those).")
    results = evaluate(index, items, vecs)
    comp = complementarity(index, items, vecs) if vecs is not None and index.has_vectors else None
    md = to_markdown(results, index, items, comp, dropped)
    RESULTS_MD.write_text(md)
    RESULTS_JSON.write_text(
        json.dumps(
            {
                name: {
                    "hit@1": s.hit[1],
                    "hit@3": s.hit[3],
                    "hit@5": s.hit[5],
                    "mrr@10": s.mrr,
                    "page_hit@3": s.page_hit3,
                    "n": s.n,
                }
                for name, s in results.items()
            },
            indent=2,
        )
    )
    print("\n" + md)
    print(f"Saved {RESULTS_MD.relative_to(Path.cwd()) if RESULTS_MD.is_relative_to(Path.cwd()) else RESULTS_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
