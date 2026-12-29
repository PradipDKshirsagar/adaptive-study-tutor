import json

from study_tutor.learning import progress_store as ps

BOOK = "Ruby Notes.pdf"


def test_concept_moves_between_lists_case_insensitively():
    ps.record_attempt("Hash Defaults", False, book=BOOK)
    ps.record_attempt("hash   defaults", True, book=BOOK)
    data = ps.load_progress(BOOK)
    assert data["weak_concepts"] == [] and data["mastered_concepts"] == ["hash defaults"]
    assert [h["passed"] for h in data["history"]] == [False, True]


def test_users_are_isolated():
    ps.record_attempt("blocks", True, book=BOOK, user="ann@x.com")
    assert ps.load_progress(BOOK, user="bob@x.com")["mastered_concepts"] == []
    assert ps.load_progress(BOOK, user="ann@x.com")["mastered_concepts"] == ["blocks"]


def test_books_are_isolated():
    ps.record_attempt("mitosis", False, book="bio.txt", user="ann@x.com")
    assert ps.load_progress(BOOK, user="ann@x.com")["weak_concepts"] == []


def test_reset_only_affects_one_book():
    ps.record_attempt("a", True, book="one.pdf", user="u")
    ps.record_attempt("b", True, book="two.pdf", user="u")
    ps.reset_progress("one.pdf", user="u")
    assert ps.load_progress("one.pdf", user="u")["history"] == []
    assert ps.load_progress("two.pdf", user="u")["mastered_concepts"] == ["b"]


def test_paths_cannot_escape_progress_dir():
    path = ps.progress_path("../../etc/passwd", user="../../root")
    assert path.resolve().is_relative_to(ps.PROGRESS_DIR.resolve())


def test_corrupt_file_reads_as_empty():
    path = ps.progress_path(BOOK)
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    assert ps.load_progress(BOOK) == {"weak_concepts": [], "mastered_concepts": [], "history": []}


def test_legacy_progress_claimed_once_by_first_user():
    ps.record_attempt("legacy", True, book=BOOK)  # pre-login file at top level
    assert ps.claim_legacy_progress("first@x.com") == 1
    assert ps.load_progress(BOOK, user="first@x.com")["mastered_concepts"] == ["legacy"]
    assert ps.claim_legacy_progress("second@x.com") == 0  # user folders now exist
    assert ps.load_progress(BOOK)["mastered_concepts"] == ["legacy"]  # CLI copy untouched


def test_writes_are_valid_json():
    ps.record_attempt("x", True, book=BOOK, user="u")
    json.loads(ps.progress_path(BOOK, user="u").read_text())
