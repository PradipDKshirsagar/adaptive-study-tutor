import numpy as np

from study_tutor.retrieval import rag
from study_tutor.retrieval.hybrid import BM25, RRF_K, HybridIndex, tokenize
from tests.conftest import CHUNKS, api_error, unit


def test_tokenize_drops_stopwords_and_case():
    assert tokenize("The Phases OF Mitosis") == ["phases", "mitosis"]


def test_bm25_ranks_keyword_match_first():
    scores = BM25([c["text"] for c in CHUNKS]).scores("phases of mitosis")
    assert int(np.argmax(scores)) == 0


def test_bm25_zero_for_unknown_terms():
    assert not BM25([c["text"] for c in CHUNKS]).scores("quantum chromodynamics").any()


def test_bm25_rare_terms_weigh_more():
    bm = BM25(["cell cell rare", "cell", "cell", "cell"])
    assert bm.idf["rare"] > bm.idf["cell"]


def test_sparse_only_without_vectors():
    idx = HybridIndex(chunks=CHUNKS, source="bio.pdf")
    hits = idx.rank("mitosis phases", top_k=2)
    assert hits[0].chunk["page"] == 10 and hits[0].dense_rank is None


def test_dense_finds_paraphrase_bm25_misses():
    idx = HybridIndex(chunks=CHUNKS, source="bio.pdf", embeddings=np.stack([unit(i) for i in range(4)]))
    # "sunlight" never appears in the text, so BM25 alone can't find p.22
    assert idx.rank("how plants use sunlight", use_dense=False) == []
    hits = idx.rank("how plants use sunlight", query_vec=unit(1), use_sparse=False)
    assert hits[0].chunk["page"] == 22 and hits[0].cosine == 1.0


def test_rrf_rewards_agreement_between_retrievers():
    idx = HybridIndex(chunks=CHUNKS, source="bio.pdf", embeddings=np.stack([unit(i) for i in range(4)]))
    hits = idx.rank("mitosis", query_vec=unit(0), top_k=4)
    top = hits[0]
    assert top.chunk["page"] == 10 and top.bm25_rank == 1 and top.dense_rank == 1
    assert abs(top.rrf - 2 / (RRF_K + 1)) < 1e-9
    assert all(h.rrf < top.rrf for h in hits[1:])


def test_search_degrades_to_bm25_when_embedding_api_fails(fake_client):
    idx = HybridIndex(chunks=CHUNKS, source="bio.pdf", embeddings=np.stack([unit(i) for i in range(4)]))
    fake_client.models.embed_error = api_error(503)
    hits, mode = idx.search(fake_client, "mitosis phases")
    assert mode == "bm25" and hits[0].chunk["page"] == 10


def test_search_is_hybrid_when_embeddings_work(fake_client):
    idx = HybridIndex(chunks=CHUNKS, source="bio.pdf", embeddings=np.stack([unit(i) for i in range(4)]))
    hits, mode = idx.search(fake_client, "plants and sunlight")
    assert mode == "hybrid" and hits[0].chunk["page"] == 22


TOC = {"page": 2, "text": "Chapter 1: Mitosis phases cells 10 ................................ "
                          "Section 1.1: Mitosis daughter cells 11 ................................ "}


def test_contents_pages_are_never_retrieved():
    from study_tutor.retrieval import hybrid
    chunks = [TOC] + CHUNKS
    idx = hybrid.HybridIndex(chunks=chunks, source="bio.pdf", embeddings=np.stack([unit(0)] + [unit(i) for i in range(4)]))
    hits = idx.rank("mitosis phases daughter cells", unit(0), top_k=5)
    assert hits and all(h.chunk["page"] != 2 for h in hits)  # TOC matches every keyword and the vector


def test_agent_search_skips_contents_pages_too(fake_client):
    index = rag.TextbookIndex(chunks=[TOC] + CHUNKS, embeddings=np.stack([unit(0)] + [unit(i) for i in range(4)]),
                              source="bio.pdf")
    pages = [c["page"] for _, c in rag.search(fake_client, index, "mitosis", top_k=5)]
    assert 2 not in pages and len(pages) == 4


def test_a_document_that_is_all_contents_is_still_searchable():
    from study_tutor.retrieval import hybrid
    idx = hybrid.HybridIndex(chunks=[TOC], source="toc.pdf")
    assert [h.chunk["page"] for h in idx.rank("mitosis")] == [2]
