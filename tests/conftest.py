"""Shared fixtures. No test touches the network or the real progress/ or index files."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from google.genai import errors

import progress_store
import rag

DIM = 768

CHUNKS = [
    {"page": 10, "text": "Mitosis is cell division producing two identical daughter cells in four phases."},
    {"page": 22, "text": "Photosynthesis converts light energy into chemical energy inside chloroplasts."},
    {"page": 31, "text": "Meiosis produces four genetically distinct gametes through two rounds of division."},
    {"page": 45, "text": "Mitochondria generate ATP through cellular respiration, powering the cell."},
]


def unit(i: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    return v


def api_error(code: int, message: str = "busy", details: list | None = None) -> errors.APIError:
    body = {"error": {"code": code, "message": message, "status": "X"}}
    if details:
        body["error"]["details"] = details
    return errors.APIError(code, body)


@pytest.fixture(autouse=True)
def isolated_files(tmp_path, monkeypatch):
    """Redirect every on-disk artifact to a temp dir."""
    monkeypatch.setattr(progress_store, "PROGRESS_DIR", tmp_path / "progress")
    monkeypatch.setattr(rag, "CHUNKS_FILE", tmp_path / "chunks.json")
    monkeypatch.setattr(rag, "EMBEDDINGS_FILE", tmp_path / "emb.npy")
    monkeypatch.setattr(rag, "CHECKPOINT_FILE", tmp_path / "ckpt.npz")
    monkeypatch.setattr(rag, "_LIMITER", rag.RateLimiter(10_000))
    return tmp_path


class FakeModels:
    """Stand-in for client.models: embeds by keyword, generates canned replies, can fail on demand."""

    def __init__(self, embed_map: dict[str, int] | None = None):
        self.embed_map = embed_map or {}
        self.embed_error: Exception | None = None
        self.gen_errors: dict[str, Exception] = {}
        self.gen_calls: list[str] = []
        self.reply = None

    def embed_content(self, model, contents, config):
        if self.embed_error:
            raise self.embed_error
        out = []
        for text in contents:
            idx = next((i for k, i in self.embed_map.items() if k in text.lower()), DIM - 1)
            out.append(SimpleNamespace(values=unit(idx).tolist()))
        return SimpleNamespace(embeddings=out)

    def generate_content(self, model, contents, config):
        self.gen_calls.append(model)
        if model in self.gen_errors:
            raise self.gen_errors[model]
        return SimpleNamespace(parsed=self.reply, text=self.reply.model_dump_json() if self.reply else "")


@pytest.fixture
def fake_client():
    return SimpleNamespace(models=FakeModels({"mitosis": 0, "sunlight": 1, "photosynthesis": 1, "gamete": 2, "atp": 3}))
