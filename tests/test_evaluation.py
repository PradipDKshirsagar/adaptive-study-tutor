import json

import numpy as np

import hybrid
from evaluation import run_eval
from tests.conftest import CHUNKS, unit


def _index():
    return hybrid.HybridIndex(chunks=CHUNKS, source="bio.pdf", embeddings=np.stack([unit(i) for i in range(4)]))


ITEMS = [
    {"chunk": 0, "page": 10, "question": "what are the phases of mitosis"},     # keyword match
    {"chunk": 1, "page": 22, "question": "how do plants turn sunlight into food"},  # paraphrase: BM25 misses
]
VECS = np.stack([unit(0), unit(1)])


def test_scores_reflect_where_source_chunk_lands():
    res = run_eval.evaluate(_index(), ITEMS, VECS)
    assert res["BM25 (sparse)"].hit[1] == 0.5           # finds the keyword question only
    assert res["Vectors (dense)"].hit[1] == 1.0
    assert res["Hybrid (RRF)"].hit[1] == 1.0
    assert res["Hybrid (RRF)"].mrr == 1.0


def test_dense_modes_skipped_without_vectors():
    idx = hybrid.HybridIndex(chunks=CHUNKS, source="bio.pdf")
    assert list(run_eval.evaluate(idx, ITEMS, None)) == ["BM25 (sparse)"]


def test_markdown_report_bolds_best(tmp_path):
    md = run_eval.to_markdown(run_eval.evaluate(_index(), ITEMS, VECS), _index(), ITEMS)
    assert "| Hybrid (RRF) | **100.0%**" in md and "| BM25 (sparse) | 50.0%" in md


def test_dataset_generation_batches_and_validates_ids(fake_client, monkeypatch):
    monkeypatch.setattr(run_eval, "MIN_CHUNK_CHARS", 10)
    monkeypatch.setattr(run_eval, "GEN_BATCH", 2)
    idx = _index()

    def gen(model, contents, config):
        fake_client.models.gen_calls.append(model)
        ids = [int(part.split("]")[0]) for part in contents.split("[id=")[1:]]
        qs = [run_eval.GeneratedQuestion(id=i, question=f"question about {i}") for i in ids]
        qs.append(run_eval.GeneratedQuestion(id=999, question="hallucinated id"))   # must be dropped
        return type("R", (), {"parsed": qs, "text": json.dumps([q.model_dump() for q in qs])})()
    fake_client.models.generate_content = gen
    items = run_eval.build_dataset(fake_client, idx, n=4)
    assert len(fake_client.models.gen_calls) == 2               # 4 chunks / batch of 2
    assert sorted(it["chunk"] for it in items) == [0, 1, 2, 3]
    assert all(it["page"] == CHUNKS[it["chunk"]]["page"] for it in items)
