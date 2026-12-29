"""PDF extraction, the full indexing pipeline, and saving/reloading both index formats."""

import io

import numpy as np

from study_tutor.retrieval import hybrid
from study_tutor.retrieval import rag
from tests.conftest import CHUNKS, make_pdf, unit


def test_extract_pages_keeps_page_numbers_and_skips_blank_pages():
    calls = []
    pages = rag.extract_pages(io.BytesIO(make_pdf(["Mitosis   has four phases", "", "Meiosis makes gametes"])),
                              on_progress=lambda f, m: calls.append(f))
    assert pages == [(1, "Mitosis has four phases"), (3, "Meiosis makes gametes")]  # whitespace normalised
    assert calls == [1 / 3, 2 / 3, 1.0]


def test_build_index_end_to_end_then_reload_from_disk(fake_client):
    pdf = io.BytesIO(make_pdf(["Mitosis divides one cell into two", "ATP powers the cell"]))
    index = rag.build_index(fake_client, pdf, "bio.pdf")
    assert [c["page"] for c in index.chunks] == [1, 2] and index.source == "bio.pdf"
    assert np.allclose(np.linalg.norm(index.embeddings, axis=1), 1.0)

    loaded = rag.load_index()
    assert loaded.source == "bio.pdf" and loaded.chunks == index.chunks
    assert np.array_equal(loaded.embeddings, index.embeddings)
    assert not rag.CHECKPOINT_FILE.exists()  # checkpoint is cleaned up once indexing completes


def test_load_index_rejects_missing_corrupt_or_mismatched_files():
    assert rag.load_index() is None
    rag.save_index(rag.TextbookIndex(chunks=CHUNKS, embeddings=np.stack([unit(i) for i in range(3)]), source="x"))
    assert rag.load_index() is None  # 4 chunks vs 3 vectors -> stale index
    rag.CHUNKS_FILE.write_text("{not json", encoding="utf-8")
    assert rag.load_index() is None


def _save_vectors(chunks):
    rag.save_index(rag.TextbookIndex(chunks=chunks, embeddings=np.stack([unit(i) for i in range(len(chunks))]),
                                     source="bio.pdf"))


def test_lite_index_alone_is_bm25_only():
    assert hybrid.load_hybrid_index() is None
    hybrid.save_chunks(CHUNKS, "bio.pdf")
    idx = hybrid.load_hybrid_index()
    assert idx.source == "bio.pdf" and len(idx) == 4 and not idx.has_vectors


def test_vectors_attach_only_when_they_match_the_same_chunks():
    hybrid.save_chunks(CHUNKS, "bio.pdf")
    _save_vectors(CHUNKS)
    assert hybrid.load_hybrid_index().has_vectors

    _save_vectors(CHUNKS[::-1])  # same texts, different order -> different fingerprint
    assert not hybrid.load_hybrid_index().has_vectors


def test_full_app_vector_index_is_reused_when_there_is_no_lite_index():
    _save_vectors(CHUNKS)
    idx = hybrid.load_hybrid_index()
    assert idx.has_vectors and idx.source == "bio.pdf"


def test_corrupt_lite_index_returns_none():
    hybrid.LITE_CHUNKS_FILE.write_text('{"source": "x"}', encoding="utf-8")  # no "chunks"
    assert hybrid.load_hybrid_index() is None
