"""Spaced repetition (SM-2) replayed from the attempt history."""

import time
from datetime import date

import pytest

from study_tutor.agent import lite_tutor, tutor
from study_tutor.learning import progress_store as ps
from study_tutor.learning import scheduler
from study_tutor.learning.scheduler import Card, review
from study_tutor.retrieval.hybrid import HybridIndex
from tests.conftest import CHUNKS

D = date(2026, 3, 1)


def h(concept, passed, day):
    return {"concept": concept, "passed": passed, "timestamp": f"{day.isoformat()}T12:00:00"}  # naive = local


def prog(history, weak=(), mastered=()):
    return {"weak_concepts": list(weak), "mastered_concepts": list(mastered), "history": history}


# ---------- SM-2 ----------


def test_correct_answers_grow_the_interval():
    c = Card("mitosis")
    intervals = []
    for _ in range(4):
        c = review(c, True, D)
        intervals.append(c.interval)
    assert intervals == [1, 6, 15, 38] and c.ease == 2.5  # quality 4 keeps ease unchanged


def test_a_wrong_answer_resets_and_lowers_ease():
    c = review(review(Card("x"), True, D), False, D)
    assert (c.reps, c.interval, c.lapses, c.due, c.ease) == (0, 0, 1, D, 2.18)


def test_ease_never_drops_below_the_floor():
    c = Card("x")
    for _ in range(10):
        c = review(c, False, D)
    assert c.ease == scheduler.MIN_EASE


def test_build_replays_history_case_insensitively_keeping_latest_spelling():
    cards = scheduler.build([h("Mitosis", True, D), h("mitosis ", True, date(2026, 3, 2)), h("", True, D)])
    assert list(cards) == ["mitosis"]
    c = cards["mitosis"]
    assert c.concept == "mitosis" and c.reps == 2 and c.due == date(2026, 3, 8)


def test_utc_timestamps_are_scheduled_on_the_local_calendar_day(monkeypatch):
    if not hasattr(time, "tzset"):
        pytest.skip("needs time.tzset")
    monkeypatch.setenv("TZ", "America/Denver")
    time.tzset()
    try:
        # 03:00 UTC on Mar 10 is still the evening of Mar 9 in Denver.
        cards = scheduler.build([{"concept": "x", "passed": True, "timestamp": "2026-03-10T03:00:00+00:00"}])
        assert cards["x"].last == date(2026, 3, 9) and cards["x"].due == date(2026, 3, 10)
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()


# ---------- queue, upcoming, plan ----------


def test_queue_orders_most_overdue_first_and_skips_future_reviews():
    history = [
        h("a", True, date(2026, 2, 20)),  # due Feb 21 -> overdue 8 days
        h("b", False, date(2026, 3, 1)),  # due today
        h("c", True, date(2026, 2, 27)),  # due Feb 28 -> overdue 1 day
        h("d", True, date(2026, 3, 1)),
    ]  # due tomorrow
    q = scheduler.queue(prog(history), today=D)
    assert [x["concept"] for x in q] == ["a", "c", "b"]
    assert [x["label"] for x in q] == ["overdue 8 days", "overdue 1 day", "due today"]


def test_queue_tie_breaks_by_ease_then_least_recently_practised():
    history = [h("b", False, D), h("a", False, D), h("a", False, D)]  # 'a' failed twice -> lower ease
    assert [x["concept"] for x in scheduler.queue(prog(history), today=D)] == ["a", "b"]
    history = [h("b", False, D), h("a", False, D)]
    assert [x["concept"] for x in scheduler.queue(prog(history), today=D)] == ["b", "a"]


def test_weak_concepts_without_history_are_due_today():
    assert scheduler.queue(prog([], weak=["osmosis"]), today=D)[0] == {
        "concept": "osmosis",
        "label": "due today",
        "overdue_days": 0,
        "interval": 0,
        "ease": 2.5,
        "reps": 0,
        "lapses": 0,
    }


def test_upcoming_counts_the_next_seven_days():
    history = [h("a", True, D), h("b", True, D), h("c", True, date(2026, 2, 28)), h("c", True, D)]
    week = dict(scheduler.upcoming(prog(history), today=D))
    assert len(week) == 7 and week[date(2026, 3, 2)] == 2 and week[date(2026, 3, 7)] == 1


def test_describe():
    assert [scheduler.describe(date(2026, 3, d), D) for d in (1, 2, 5)] == ["due today", "due tomorrow", "in 4 days"]


def test_plan_puts_reviews_first_then_new_material():
    history = [h("a", False, D), h("b", False, D)]
    items = scheduler.plan(prog(history), minutes=12, today=D)
    assert [i["kind"] for i in items] == ["review", "review", "new", "new"]
    text = scheduler.plan_text(prog(history), minutes=12, today=D)
    assert "2 concepts due" in text and "1. Review 'a' (due today)" in text and "3. New material" in text


def test_record_attempt_reports_the_next_review():
    assert ps.record_attempt("mitosis", True, book="bio.pdf").endswith("Next review: due tomorrow.")
    assert ps.record_attempt("mitosis", False, book="bio.pdf").endswith("Next review: due today.")


# ---------- tutors ----------


def test_lite_focus_is_the_most_overdue_concept():
    history = [h("meiosis", True, date(2026, 1, 1)), h("mitosis", False, date.today())]
    assert lite_tutor.pick_focus(prog(history, weak=["mitosis"]), HybridIndex(CHUNKS, "bio.pdf")) == "meiosis"


def test_lite_prompt_lists_due_reviews():
    p = prog([h("mitosis", False, date.today())], weak=["mitosis"])
    prompt = lite_tutor.build_prompt(p, "bio.pdf", [], "hi", [], [], "mitosis")
    assert "Due for review today (spaced repetition, most overdue first): mitosis (due today)" in prompt


def test_agent_has_a_study_plan_tool_and_is_told_to_use_it(fake_client):
    ps.record_attempt("mitosis", False, book="bio.pdf")
    idx = HybridIndex(CHUNKS, "bio.pdf")
    plan_tool = {t.__name__: t for t in tutor.make_tools(fake_client, lambda: idx)}["get_study_plan"]
    out = plan_tool(minutes=6)
    assert "1 concept due" in out and "1. Review 'mitosis' (due today)" in out and "2. New material" in out
    prompt = tutor.build_system_prompt(ps.load_progress("bio.pdf"), "bio.pdf")
    assert "mitosis (due today)" in prompt and "call get_study_plan()" in prompt
