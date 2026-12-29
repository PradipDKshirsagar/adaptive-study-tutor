"""Reusable UI components ("Aurora" design) shared by app_lite.py and app.py.

Rule: any text that comes from the textbook or the user is html.escape()d before
going into raw HTML. LLM replies are rendered as normal Markdown (never raw HTML),
with citations turned into native Streamlit badges.
"""

from __future__ import annotations

import html
import re
import uuid
from collections.abc import Sequence
from datetime import datetime

import streamlit as st


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _ring(pct: float, size: int = 52, label: str | None = None) -> str:
    """SVG progress ring with a violet→pink gradient (r=15.915 → circumference 100)."""
    pct = max(0.0, min(100.0, pct))
    gid = f"g{uuid.uuid4().hex[:8]}"
    text = html.escape(label if label is not None else f"{round(pct)}%")
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 36 36" aria-label="{text}">'
        f'<defs><linearGradient id="{gid}" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="#6D5EF5"/><stop offset="100%" stop-color="#EC4899"/></linearGradient></defs>'
        f'<circle cx="18" cy="18" r="15.915" fill="none" stroke="rgba(140,140,170,0.22)" stroke-width="3.4"/>'
        f'<circle cx="18" cy="18" r="15.915" fill="none" stroke="url(#{gid})" stroke-width="3.4" '
        f'stroke-linecap="round" stroke-dasharray="{pct:.1f} 100" transform="rotate(-90 18 18)"/>'
        f'<text x="18" y="21" text-anchor="middle" font-size="8.5" font-weight="800" fill="currentColor">{text}</text></svg>'
    )


# ---------------- sidebar ----------------

def brand(name: str, sub: str) -> None:
    _html(f'<div class="ast-brand"><div class="ast-brand-mark">🎓</div><div>'
          f'<div class="ast-brand-name">{html.escape(name)}</div>'
          f'<div class="ast-brand-sub">{html.escape(sub)}</div></div></div>')


def section(label: str) -> None:
    _html(f'<div class="ast-section">{html.escape(label)}</div>')


def book_card(name: str, chunks: int, pages: int, kind: str, mode: str) -> None:
    """kind: 'hybrid' | 'sparse' | 'dense' (chip color)."""
    _html(f'<div class="ast-glass ast-book"><b>📘 {html.escape(name)}</b>'
          f'<span class="ast-muted">{chunks:,} chunks · {pages:,} pages</span><br>'
          f'<span class="ast-chip {html.escape(kind)}">{html.escape(mode)}</span></div>')


def concept_groups(progress: dict) -> None:
    weak, mastered = progress["weak_concepts"], progress["mastered_concepts"]
    total = len(weak) + len(mastered)
    pct = 100 * len(mastered) / total if total else 0
    _html(f'<div class="ast-glass ast-mastery">{_ring(pct, 56)}<div class="ast-mastery-text">'
          f'<b>Mastery</b><br><span class="ast-dot" style="background:#10B981"></span>{len(mastered)} mastered<br>'
          f'<span class="ast-dot" style="background:#F43F5E"></span>{len(weak)} to review</div></div>')
    for label, items, kind, icon in (("Needs review", weak, "weak", "↻"), ("Mastered", mastered, "mastered", "✓")):
        pills = "".join(f'<span class="ast-pill {kind}"><i aria-hidden="true">{icon}</i>{html.escape(c)}</span>' for c in items)
        _html(f'<div class="ast-group-label">{label}</div>'
              + (f'<div class="ast-pills">{pills}</div>' if items else '<div class="ast-empty">Nothing yet.</div>'))


# ---------------- header ----------------

def _greeting(first_name: str | None) -> str:
    hour = datetime.now().hour
    part = "morning" if 5 <= hour < 12 else "afternoon" if hour < 17 else "evening"
    return f"Good {part}{', ' + first_name if first_name else ''} 👋"


def header(title: str, accent: str, tagline: str, steps: Sequence[tuple[str, str, bool]],
           first_name: str | None = None) -> None:
    """steps: [(icon, label, active)] rendered as a connected pipeline."""
    nodes = []
    for i, (icon, label, on) in enumerate(steps):
        if i:
            nodes.append(f'<span class="ast-link{"" if on else " off"}"></span>')
        nodes.append(f'<span class="ast-node {"on" if on else "off"}">{icon} {html.escape(label)}</span>')
    _html(
        f'<div class="ast-greet">{html.escape(_greeting(first_name))}</div>'
        f'<div class="ast-title">{html.escape(title)} <span class="ast-grad-text">{html.escape(accent)}</span></div>'
        f'<div class="ast-tagline">{html.escape(tagline)}</div>'
        f'<div class="ast-pipeline">{"".join(nodes)}</div>'
    )


# ---------------- stats ----------------

def progress_stats(progress: dict) -> dict:
    history = progress["history"]
    passed = sum(1 for h in history if h.get("passed"))
    streak = 0
    for h in reversed(history):
        if not h.get("passed"):
            break
        streak += 1
    return {
        "mastered": len(progress["mastered_concepts"]),
        "weak": len(progress["weak_concepts"]),
        "attempts": len(history),
        "accuracy": round(100 * passed / len(history)) if history else None,
        "streak": streak,
    }


def stat_cards(progress: dict) -> None:
    s = progress_stats(progress)
    acc_ring = _ring(s["accuracy"] or 0, 46, "🎯")
    acc = "—" if s["accuracy"] is None else f'{s["accuracy"]}%'

    def tile(icon_html: str, value, label: str) -> str:
        return (f'<div class="ast-glass ast-stat">{icon_html}<div><div class="ast-stat-value">{value}</div>'
                f'<div class="ast-stat-label">{label}</div></div></div>')

    _html('<div class="ast-stats">'
          + tile('<div class="ast-icon emerald">✅</div>', s["mastered"], "Mastered concepts")
          + tile('<div class="ast-icon rose">🔁</div>', s["weak"], "Need review")
          + tile(acc_ring, acc, f'Accuracy · {s["attempts"]} answers')
          + tile('<div class="ast-icon amber">🔥</div>', s["streak"], "Correct in a row")
          + '</div>')


# ---------------- empty state ----------------

def hero(has_index: bool, weak: Sequence[str]) -> str | None:
    """Welcome card + quick-start cards. Returns the chosen prompt, if any."""
    if not has_index:
        _html('<div class="ast-glass ast-hero"><h3>Let’s get you set up</h3><p>Upload a PDF textbook in the sidebar and '
              'click <b>Index PDF</b>. Your tutor will quiz you from it, cite pages, and remember what you struggle with.</p></div>')
        return None
    # Kept to one line so the header, stats and quick-starts all fit above the fold.
    _html('<div class="ast-eyebrow">Ready when you are</div><div class="ast-home-lead">Pick a start below or type '
          'in the box — every answer is grounded in your textbook, with page citations you can check.</div>')
    cards = [("🎯", "Quiz me", "A question on an important concept.", "Quiz me on an important concept from the textbook.")]
    if weak:
        cards.append(("🔁", "Drill a weak spot", f"Review “{weak[0][:40]}”, then a question.",
                      f"Help me review '{weak[0]}' and then quiz me on it."))
    cards.append(("💡", "Explain a key idea", "Simple explanation, then a check.",
                  "Explain one key idea from the textbook in simple terms, then quiz me."))
    chosen = None
    for i, (col, (icon, title, desc, prompt)) in enumerate(zip(st.columns(len(cards)), cards)):
        with col, st.container(key=f"qs_card_{i}"):
            _html(f'<div class="ast-qs-icon">{icon}</div><div class="ast-qs-title">{html.escape(title)}</div>'
                  f'<div class="ast-qs-desc">{html.escape(desc)}</div>')
            if st.button("Start →", key=f"qs_{i}", width="stretch"):
                chosen = prompt
    return chosen


def scroll_to_top() -> None:
    """With a chat input on the page, Streamlit sticks the main area to the bottom, which
    pushes the header off-screen on the empty home view. Pin it back to the top."""
    st.html(
        "<script>(() => { const top = () => document.querySelectorAll("
        "'[data-testid=\"stAppScrollToBottomContainer\"], [data-testid=\"stMain\"]')"
        ".forEach(el => { el.scrollTop = 0; });"
        " [0, 120, 400, 900].forEach(ms => setTimeout(top, ms)); })();</script>",
        unsafe_allow_javascript=True,
    )


def compact_header(title: str, accent: str, kind: str, mode: str, progress: dict | None) -> None:
    """Slim one-line header shown once a conversation has started."""
    mini = ""
    if progress is not None:
        s = progress_stats(progress)
        acc = "—" if s["accuracy"] is None else f'{s["accuracy"]}%'
        mini = (f'<div class="ast-mini" aria-label="Progress"><span>✅ {s["mastered"]} mastered</span>'
                f'<span>🔁 {s["weak"]} to review</span><span>🎯 {acc}</span><span>🔥 {s["streak"]}</span></div>')
    _html(f'<div class="ast-glass ast-compact"><div class="ast-compact-title">{html.escape(title)} '
          f'<span class="ast-grad-text">{html.escape(accent)}</span>'
          f'<span class="ast-chip {html.escape(kind)}">{html.escape(mode)}</span></div>{mini}</div>')


# ---------------- chat ----------------

def result_banner(passed: bool, concept: str) -> None:
    """Big, unmissable verdict at the top of a graded reply."""
    c = html.escape(concept)
    if passed:
        _html(f'<div class="ast-result pass" role="status"><div class="ico" aria-hidden="true">✓</div><div>'
              f'<b>Correct</b><span class="sub">“{c}” moved to Mastered</span></div></div>')
    else:
        _html(f'<div class="ast-result fail" role="status"><div class="ico" aria-hidden="true">↻</div><div>'
              f'<b>Not quite</b><span class="sub">“{c}” added to Needs review — you’ll see it again</span></div></div>')


def user_bubble(text: str, initials: str, picture: str | None = None) -> None:
    avatar = (f'<img class="ast-avatar-sm" src="{html.escape(picture, quote=True)}" alt="" referrerpolicy="no-referrer">'
              if picture else f'<div class="ast-avatar-sm">{html.escape(initials)}</div>')
    body = html.escape(text).replace("\n", "<br>")
    _html(f'<div class="ast-row"><div class="ast-bubble">{body}</div>{avatar}</div>')


_CITE = re.compile(r"\((?:p\.|pp\.|page|pages)\s*(\d+(?:\s*[-–,]\s*\d+)*)\)|\[Page\s+(\d+)\]", re.IGNORECASE)


def _badge_citations(md: str) -> str:
    """'(p. 42)' / '[Page 42]' -> native violet badge; leaves fenced code untouched."""
    segments = md.split("```")
    for i in range(0, len(segments), 2):
        segments[i] = _CITE.sub(lambda m: f":violet-badge[📄 p. {m.group(1) or m.group(2)}]", segments[i])
    return "```".join(segments)


def _split_question(md: str) -> tuple[str, str]:
    """Separate the trailing question (last paragraph containing '?') from the feedback."""
    if md.count("```") % 2:  # unbalanced fences: don't risk splitting
        return md, ""
    paras = re.split(r"\n\s*\n", md.strip())
    in_code = False
    last_q = -1
    for i, p in enumerate(paras):
        if p.count("```") % 2:
            in_code = not in_code
        if not in_code and "?" in p and "```" not in p:
            last_q = i
    if last_q == -1 or last_q < len(paras) - 2:  # no question, or it isn't near the end
        return md, ""
    if last_q == 0 and len(paras[0]) > 400:      # one long block: don't box the whole reply
        return md, ""
    return "\n\n".join(paras[:last_q]), "\n\n".join(paras[last_q:])


def tutor_reply(md: str, key: str) -> None:
    body, question = _split_question(md)
    if body:
        st.markdown(_badge_citations(body))
    if question:
        with st.container(key=f"qcard_{key}"):
            _html('<div class="ast-qlabel"><span class="ast-pulse"></span><span class="ast-grad-text">Your turn</span></div>')
            st.markdown(_badge_citations(question))


def meta_badges(items: Sequence[tuple[str, str]]) -> None:
    """items: [(color, text)] -> one line of native badges."""
    safe = [(c, re.sub(r"[\[\]]", "", t)) for c, t in items if t]
    st.markdown(" ".join(f":{c}-badge[{t}]" for c, t in safe))


# ---------------- retrieval panel ----------------

def _bar(kind: str, frac: float | None) -> str:
    width = 0 if frac is None else max(3, min(100, round(frac * 100)))
    return f'<div class="ast-bar {kind}"><span style="width:{width}%"></span></div>'


def _mix(hits: Sequence[dict]) -> str:
    """How many chunks came from keyword only, vectors only, or both retrievers."""
    s = sum(1 for h in hits if h["bm25_rank"] and not h["dense_rank"])
    d = sum(1 for h in hits if h["dense_rank"] and not h["bm25_rank"])
    b = sum(1 for h in hits if h["bm25_rank"] and h["dense_rank"])
    n = max(len(hits), 1)
    return (f'<div class="ast-eyebrow">Where the context came from</div><div class="ast-mix">'
            f'<span class="b" style="width:{100*b/n}%"></span><span class="s" style="width:{100*s/n}%"></span>'
            f'<span class="d" style="width:{100*d/n}%"></span></div><div class="ast-legend">'
            f'<span>🟣 both retrievers · {b}</span><span>🟠 keyword (BM25) only · {s}</span>'
            f'<span>🔵 vectors only · {d}</span></div>')


def chunk_cards(hits: Sequence[dict]) -> None:
    if not hits:
        st.caption("No passages retrieved.")
        return
    max_bm25 = max((h["bm25_score"] or 0) for h in hits) or 1.0
    max_rrf = max(h["rrf"] for h in hits) or 1.0
    for h in hits:
        tags = []
        if h["bm25_rank"]:
            tags.append(f'<span class="ast-tag s">BM25 #{h["bm25_rank"]}</span>')
        if h["dense_rank"]:
            tags.append(f'<span class="ast-tag d">Vector #{h["dense_rank"]}</span>')
        bm = f'{h["bm25_score"]:.2f}' if h["bm25_score"] is not None else "—"
        cos = f'{h["cosine"]:.3f}' if h["cosine"] is not None else "—"
        scores = (
            f'<span>BM25</span>{_bar("bm25", (h["bm25_score"] or 0) / max_bm25 if h["bm25_score"] else None)}<span>{bm}</span>'
            f'<span>Cosine</span>{_bar("dense", h["cosine"])}<span>{cos}</span>'
            f'<span>RRF</span>{_bar("rrf", h["rrf"] / max_rrf)}<span>{h["rrf"]:.4f}</span>'
        )
        _html(
            f'<div class="ast-chunk"><div class="ast-chunk-head"><span class="ast-page">Page {int(h["page"])}</span>'
            f'{"".join(tags)}</div><div class="ast-scores">{scores}</div>'
            f'<div class="ast-snippet">{html.escape(h["text"])}</div></div>'
        )


def retrieval_panel(hits: Sequence[dict], n_answer: int | None = None) -> None:
    with st.expander(f"🔎 Retrieved context · {len(hits)} chunks"):
        if hits:
            _html(_mix(hits))
        if n_answer is None or n_answer >= len(hits) or n_answer == 0:
            chunk_cards(hits)
            return
        a, b = st.tabs([f"For your answer ({n_answer})", f"For the next question ({len(hits) - n_answer})"])
        with a:
            chunk_cards(hits[:n_answer])
        with b:
            chunk_cards(hits[n_answer:])
