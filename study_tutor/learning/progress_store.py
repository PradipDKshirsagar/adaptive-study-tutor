"""Persistent learner progress, stored per user and per textbook.

Layout:
  progress/<user-slug>/<book-slug>.json   signed-in users (Streamlit apps)
  progress/<book-slug>.json               no user (CLI: python -m study_tutor.cli)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

from study_tutor.learning import scheduler
from study_tutor.config import PROGRESS_DIR

_LOCK = threading.Lock()


def _empty() -> dict:
    return {"weak_concepts": [], "mastered_concepts": [], "history": []}


def _slug(text: str | None) -> str:
    # Only [a-z0-9-] survives, so user/book names can never escape PROGRESS_DIR.
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-") or "default"


def progress_path(book: str | None, user: str | None = None) -> Path:
    """e.g. ('Ruby Notes.pdf', 'ann@x.com') -> progress/ann-x-com/ruby-notes-pdf.json."""
    base = PROGRESS_DIR / _slug(user) if user else PROGRESS_DIR
    return base / f"{_slug(book)}.json"


def claim_legacy_progress(user: str) -> int:
    """First sign-in ever: copy pre-login progress files into this user's folder.

    Copies (doesn't move) so the CLI keeps working on its own files. Runs only
    while no user folder exists yet. Returns the number of files copied.
    """
    if not PROGRESS_DIR.exists() or any(p.is_dir() for p in PROGRESS_DIR.iterdir()):
        return 0
    legacy = [p for p in PROGRESS_DIR.glob("*.json") if p.is_file()]
    if not legacy:
        return 0
    target = PROGRESS_DIR / _slug(user)
    target.mkdir(parents=True, exist_ok=True)
    for p in legacy:
        shutil.copy2(p, target / p.name)
    return len(legacy)


def load_progress(book: str | None = None, path: Path | None = None, user: str | None = None) -> dict:
    path = path or progress_path(book, user)
    if not path.exists():
        return _empty()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return _empty()
    base = _empty()
    for key in base:
        if isinstance(data.get(key), list):
            base[key] = data[key]
    return base


def save_progress(data: dict, book: str | None = None, path: Path | None = None, user: str | None = None) -> None:
    """Atomic write so a crash mid-save never corrupts progress."""
    path = path or progress_path(book, user)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".progress-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def reset_progress(book: str | None = None, path: Path | None = None, user: str | None = None) -> None:
    (path or progress_path(book, user)).unlink(missing_ok=True)


def _remove_ci(items: list[str], concept: str) -> list[str]:
    key = concept.casefold()
    return [c for c in items if c.casefold() != key]


def record_attempt(concept: str, passed: bool, book: str | None = None, path: Path | None = None,
                   user: str | None = None) -> str:
    concept = " ".join(str(concept).split())
    if not concept:
        return "Error: concept must be a non-empty string."
    path = path or progress_path(book, user)
    with _LOCK:
        data = load_progress(path=path)
        data["weak_concepts"] = _remove_ci(data["weak_concepts"], concept)
        data["mastered_concepts"] = _remove_ci(data["mastered_concepts"], concept)
        data["mastered_concepts" if passed else "weak_concepts"].append(concept)
        data["history"].append(
            {
                "concept": concept,
                "passed": bool(passed),
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        save_progress(data, path=path)
    status = "MASTERED" if passed else "NEEDS REVIEW"
    return f"Logged '{concept}' as {status}. Next review: {scheduler.next_review(data, concept)}."
