from study_tutor.config import CHUNK_OVERLAP, CHUNK_SIZE
from study_tutor.retrieval import rag

TEXT = " ".join(f"word{i}" for i in range(1200))


def test_short_text_is_one_chunk():
    assert rag.chunk_text("a short page") == ["a short page"]


def test_chunks_respect_max_size():
    assert all(len(c) <= CHUNK_SIZE for c in rag.chunk_text(TEXT))


def test_consecutive_chunks_overlap():
    chunks = rag.chunk_text(TEXT)
    for a, b in zip(chunks, chunks[1:], strict=False):
        tail = a[-(CHUNK_OVERLAP - 50) :]
        assert tail in b, "expected ~150 chars of overlap between neighbours"


def test_chunks_start_and_end_on_word_boundaries():
    for c in rag.chunk_text(TEXT):
        assert c.startswith("word") and c.split()[-1].startswith("word")


def test_no_words_lost():
    words = set()
    for c in rag.chunk_text(TEXT):
        words.update(c.split())
    assert words == set(TEXT.split())


def test_build_chunks_keeps_page_numbers():
    chunks = rag.build_chunks([(3, "alpha beta"), (7, TEXT)])
    assert chunks[0] == {"page": 3, "text": "alpha beta"}
    assert {c["page"] for c in chunks[1:]} == {7}
