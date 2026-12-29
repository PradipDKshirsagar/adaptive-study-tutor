"""Shared fixtures. No test touches the network or the real progress/ or index files."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from google.genai import errors

from study_tutor.retrieval import hybrid
from study_tutor.learning import progress_store
from study_tutor.retrieval import rag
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
    monkeypatch.setattr(hybrid, "LITE_CHUNKS_FILE", tmp_path / "lite_chunks.json")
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


def make_pdf(pages: list[str]) -> bytes:
    """Tiny valid PDF with one line of Helvetica text per page ("" = blank page). No parentheses in text."""
    n = len(pages)
    objs = ["<< /Type /Catalog /Pages 2 0 R >>",
            f"<< /Type /Pages /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(n))}] /Count {n} >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else ""
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>")
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{off:010d} 00000 n \n".encode() for off in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


def model_turn(calls=None, text=None, usage=None):
    """A fake GenerateContentResponse: either function calls [(name, args), ...] or final text."""
    fcs = [SimpleNamespace(name=n, args=a, id=f"call-{i}") for i, (n, a) in enumerate(calls or [])]
    return SimpleNamespace(function_calls=fcs or None, text=text, usage_metadata=usage)


class ScriptedChat:
    """Plays the real function-calling protocol: each send_message returns the next scripted turn.

    `script` items are lists of (tool_name, args) to request, or a str for the final reply.
    Function responses sent back by the app are kept in `responses` for assertions.
    """

    def __init__(self, script, usage=None):
        self.script, self.usage, self.sent, self.responses = list(script), usage, [], []

    def send_message(self, message):
        self.sent.append(message)
        if isinstance(message, list):
            self.responses += [p.function_response.response for p in message]
        step = self.script.pop(0) if self.script else "(done)"
        return model_turn(text=step, usage=self.usage) if isinstance(step, str) else model_turn(calls=step)

    def get_history(self):
        return ["history"]
