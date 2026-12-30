"""Hosted-demo support: the bundled sample book and the STUDY_TUTOR_DEMO switch."""

from __future__ import annotations

import pytest

from study_tutor import config
from study_tutor.retrieval import hybrid


def test_the_bundled_sample_book_loads_with_matching_vectors():
    index = hybrid.load_sample_index()  # the real files in sample_book/, as the hosted demo loads them
    assert index is not None and index.source == "RubyNotesForProfessionals.pdf"
    assert len(index) == 481 and index.has_vectors and index.embeddings.shape == (481, config.EMBED_DIM)
    assert (config.SAMPLE_DIR / "README.md").read_text().count("BY-SA") >= 1  # attribution ships with it


def test_a_missing_sample_book_is_none_not_a_crash(tmp_path):
    assert hybrid.load_sample_index(tmp_path) is None


@pytest.mark.parametrize(("value", "on"), [("1", True), ("true", True), (" Yes ", True), ("0", False), ("", False)])
def test_demo_mode_switch(monkeypatch, value, on):
    monkeypatch.setenv("STUDY_TUTOR_DEMO", value)
    assert config.demo_mode() is on


def test_demo_mode_is_off_by_default(monkeypatch):
    monkeypatch.delenv("STUDY_TUTOR_DEMO", raising=False)
    assert config.demo_mode() is False
