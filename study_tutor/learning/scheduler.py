"""Spaced repetition (SM-2) derived from the attempt history.

The schedule is never stored: it is replayed from progress["history"] on demand, so old
progress files get a schedule for free, nothing can drift out of sync, and "reset" just
works. Each graded answer is an SM-2 review with quality 4 (correct) or 2 (incorrect):

  correct:   reps += 1; interval = 1 day, then 6 days, then interval × ease
  incorrect: reps = 0; interval = 0 (due again today); ease drops (never below 1.3)

Dates are the server's local calendar dates (timestamps are stored in UTC).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

DEFAULT_EASE = 2.5
MIN_EASE = 1.3
QUALITY_PASS, QUALITY_FAIL = 4, 2
MINUTES_PER_REVIEW = 3


@dataclass
class Card:
    concept: str
    ease: float = DEFAULT_EASE
    interval: int = 0  # days until the next review
    reps: int = 0  # correct answers in a row
    lapses: int = 0  # times forgotten
    last: date | None = None
    due: date | None = None
    seq: int = -1  # position of the last review in the history (tie-breaker)


def review(card: Card, passed: bool, on: date, seq: int = -1) -> Card:
    q = QUALITY_PASS if passed else QUALITY_FAIL
    if passed:
        reps = card.reps + 1
        interval = 1 if reps == 1 else 6 if reps == 2 else max(1, round(card.interval * card.ease))
        lapses = card.lapses
    else:
        reps, interval, lapses = 0, 0, card.lapses + 1
    ease = max(MIN_EASE, card.ease + 0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
    return Card(card.concept, round(ease, 3), interval, reps, lapses, on, on + timedelta(days=interval), seq)


def _day(timestamp: str | None, fallback: date) -> date:
    try:
        return datetime.fromisoformat(timestamp).astimezone().date()  # UTC -> local calendar day
    except (TypeError, ValueError):
        return fallback


def build(history: list[dict], today: date | None = None) -> dict[str, Card]:
    """Replay every graded attempt, oldest first. Keys are case-folded concept names."""
    today = today or date.today()
    cards: dict[str, Card] = {}
    for seq, h in enumerate(history):
        name = " ".join(str(h.get("concept") or "").split())
        if not name:
            continue
        key = name.casefold()
        card = cards.get(key) or Card(name)
        card.concept = name  # keep the latest spelling
        cards[key] = review(card, bool(h.get("passed")), _day(h.get("timestamp"), today), seq)
    return cards


def describe(due: date, today: date) -> str:
    days = (due - today).days
    if days < 0:
        return f"overdue {-days} day{'s' * (days != -1)}"
    return "due today" if days == 0 else "due tomorrow" if days == 1 else f"in {days} days"


def queue(progress: dict, today: date | None = None) -> list[dict]:
    """Concepts due now, most overdue first (then hardest, then least recently practised).

    Weak concepts with no dated history (e.g. from older files) count as due today.
    """
    today = today or date.today()
    cards = build(progress.get("history", []), today)
    for c in progress.get("weak_concepts", []):
        cards.setdefault(c.casefold(), Card(c, due=today))
    due = [c for c in cards.values() if c.due <= today]
    due.sort(key=lambda c: (c.due, c.ease, c.seq))
    return [
        {
            "concept": c.concept,
            "label": describe(c.due, today),
            "overdue_days": (today - c.due).days,
            "interval": c.interval,
            "ease": c.ease,
            "reps": c.reps,
            "lapses": c.lapses,
        }
        for c in due
    ]


def upcoming(progress: dict, today: date | None = None, days: int = 7) -> list[tuple[date, int]]:
    """How many reviews fall due on each of the next `days` days (excluding today)."""
    today = today or date.today()
    counts = {today + timedelta(days=d): 0 for d in range(1, days + 1)}
    for c in build(progress.get("history", []), today).values():
        if c.due in counts:
            counts[c.due] += 1
    return sorted(counts.items())


def next_review(progress: dict, concept: str, today: date | None = None) -> str | None:
    """'in 6 days' etc. for one concept, or None if it has never been graded."""
    today = today or date.today()
    card = build(progress.get("history", []), today).get(" ".join(concept.split()).casefold())
    return describe(card.due, today) if card else None


def plan(progress: dict, minutes: int = 15, today: date | None = None) -> list[dict]:
    """A study session: due reviews first, then new material, about MINUTES_PER_REVIEW minutes each."""
    slots = max(1, int(minutes) // MINUTES_PER_REVIEW)
    items = [{"concept": q["concept"], "kind": "review", "why": q["label"]} for q in queue(progress, today)][:slots]
    items += [{"concept": None, "kind": "new", "why": "new material from the textbook"}] * (slots - len(items))
    return items


def plan_text(progress: dict, minutes: int = 15, today: date | None = None) -> str:
    items = plan(progress, minutes, today)
    due = queue(progress, today)
    lines = [f"Study plan for {minutes} minutes ({len(due)} concept{'s' * (len(due) != 1)} due for review):"]
    for i, it in enumerate(items, 1):
        lines.append(
            f"{i}. Review '{it['concept']}' ({it['why']})"
            if it["kind"] == "review"
            else f"{i}. New material: pick an important concept the student hasn't practised yet"
        )
    return "\n".join(lines)
