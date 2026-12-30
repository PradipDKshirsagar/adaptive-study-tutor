"""Global CSS — "Aurora" design system for the Study Tutor apps.

- Translucent tints (rgba) so every surface reads well on both the light and the
  dark palette from .streamlit/config.toml.
- Custom classes are prefixed `ast-`; Streamlit widgets are targeted through their
  stable `data-testid` attributes or the `st-key-<key>` class Streamlit adds to
  keyed elements.
- No web fonts, images or CDNs: everything renders offline.
"""

import streamlit as st

CSS = """
<style>
:root {
  --ast-indigo: #6D5EF5; --ast-violet: #8B5CF6; --ast-fuchsia: #D946EF; --ast-cyan: #22D3EE;
  --ast-emerald: #10B981; --ast-rose: #F43F5E; --ast-amber: #F59E0B; --ast-sky: #3B82F6;
  --ast-grad: linear-gradient(120deg, #6D5EF5 0%, #A855F7 45%, #EC4899 100%);
  --ast-glass: rgba(140,140,170,0.075);
  --ast-glass-strong: rgba(140,140,170,0.12);
  --ast-line: rgba(140,140,170,0.20);
  --ast-shadow: 0 1px 2px rgba(15,15,40,0.05), 0 8px 24px -12px rgba(30,20,90,0.18);
  --ast-display: ui-sans-serif, -apple-system, "SF Pro Display", "Segoe UI", Inter, Roboto, sans-serif;
}

/* ---------- canvas ---------- */
.stApp {
  background-image:
    radial-gradient(900px 520px at 8% -8%, rgba(109,94,245,0.20), transparent 62%),
    radial-gradient(760px 460px at 102% 2%, rgba(217,70,239,0.13), transparent 60%),
    radial-gradient(900px 600px at 55% 115%, rgba(34,211,238,0.10), transparent 60%);
  background-attachment: fixed;
}
[data-testid="stHeader"] { background: rgba(140,140,170,0.06); backdrop-filter: blur(14px) saturate(1.4);
  -webkit-backdrop-filter: blur(14px) saturate(1.4); border-bottom: 1px solid rgba(140,140,170,0.12); }
.block-container { padding-top: 4.2rem; padding-bottom: 7rem; max-width: 1120px; }
[data-testid="stSidebar"] { border-right: 1px solid var(--ast-line); }
[data-testid="stSidebar"] > div:first-child {
  background-image: linear-gradient(180deg, rgba(109,94,245,0.10), transparent 38%);
}
[data-testid="stSidebar"] .block-container { padding-top: 0.2rem; }
/* sidebar toggles: keep Streamlit's header height so the « button isn't clipped, and make
   both « (collapse) and » (expand) always visible, round and on-brand */
[data-testid="stSidebarHeader"] { padding: 0.9rem 0.9rem 0 1.25rem; height: auto; min-height: 2.6rem;
  justify-content: flex-end; }
[data-testid="stSidebarCollapseButton"] { visibility: visible !important; display: block !important; }
[data-testid="stSidebarCollapseButton"] button, [data-testid="stExpandSidebarButton"] {
  width: 34px; height: 34px; border-radius: 11px !important; display: grid; place-items: center;
  background: var(--ast-glass-strong) !important; border: 1px solid var(--ast-line) !important;
  transition: background .15s ease, border-color .15s ease; }
[data-testid="stSidebarCollapseButton"] button:hover, [data-testid="stExpandSidebarButton"]:hover {
  background: rgba(139,92,246,0.16) !important; border-color: rgba(139,92,246,0.5) !important; }
hr { margin: 0.9rem 0 !important; opacity: 0.6; }

/* ---------- shared ---------- */
.ast-glass {
  background: var(--ast-glass); border: 1px solid var(--ast-line); border-radius: 18px;
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); box-shadow: var(--ast-shadow);
}
.ast-grad-text { background: var(--ast-grad); -webkit-background-clip: text; background-clip: text; color: transparent; }
.ast-eyebrow { font-size: 0.72rem; font-weight: 750; letter-spacing: 0.14em; text-transform: uppercase; opacity: 0.7; }
.ast-muted { opacity: 0.7; }

/* ---------- brand (sidebar) ---------- */
.ast-brand { display: flex; align-items: center; gap: 0.6rem; margin: 0.1rem 0 0.9rem; }
.ast-brand-mark {
  width: 36px; height: 36px; border-radius: 11px; display: grid; place-items: center; font-size: 1.15rem;
  background: var(--ast-grad); box-shadow: 0 6px 18px -6px rgba(139,92,246,0.7);
}
.ast-brand-name { font-family: var(--ast-display); font-weight: 800; font-size: 1.02rem; letter-spacing: -0.01em; line-height: 1.1; }
.ast-brand-sub { font-size: 0.7rem; opacity: 0.7; letter-spacing: 0.04em; }
.ast-section { font-size: 0.7rem; font-weight: 750; letter-spacing: 0.14em; text-transform: uppercase;
  opacity: 0.7; margin: 0.2rem 0 0.55rem; }

/* ---------- user card ---------- */
.ast-user { display: flex; align-items: center; gap: 0.65rem; padding: 0.6rem 0.75rem; margin-bottom: 0.55rem; }
.ast-avatar { width: 36px; height: 36px; border-radius: 50%; object-fit: cover; flex: none;
  box-shadow: 0 0 0 2px rgba(139,92,246,0.45); }
.ast-initials { display: grid; place-items: center; font-size: 0.8rem; font-weight: 800; color: #fff; background: var(--ast-grad); }
.ast-user-text { display: flex; flex-direction: column; min-width: 0; font-size: 0.86rem; line-height: 1.25; }
.ast-user-text span { opacity: 0.7; font-size: 0.74rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

/* ---------- book card ---------- */
.ast-book { position: relative; padding: 0.75rem 0.85rem 0.75rem 1.05rem; margin: 0.5rem 0 0.4rem; overflow: hidden; font-size: 0.84rem; }
.ast-book::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--ast-grad); }
.ast-book b { display: block; font-size: 0.9rem; margin-bottom: 0.2rem; word-break: break-word; }
.ast-chip { display: inline-flex; align-items: center; gap: 0.3rem; font-size: 0.7rem; font-weight: 650;
  padding: 0.12rem 0.5rem; border-radius: 999px; margin-top: 0.35rem; border: 1px solid; }
.ast-chip.hybrid { border-color: rgba(139,92,246,0.4); background: rgba(139,92,246,0.1); }
.ast-chip.sparse { border-color: rgba(245,158,11,0.4); background: rgba(245,158,11,0.1); }
.ast-chip.dense  { border-color: rgba(59,130,246,0.4); background: rgba(59,130,246,0.1); }

/* ---------- mastery ring + pills (sidebar) ---------- */
.ast-mastery { display: flex; align-items: center; gap: 0.85rem; padding: 0.7rem 0.8rem; margin-bottom: 0.6rem; }
.ast-mastery-text { font-size: 0.8rem; line-height: 1.5; }
.ast-mastery-text b { font-size: 0.92rem; }
.ast-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 0.35rem; }
.ast-group-label { font-size: 0.78rem; font-weight: 700; margin: 0.65rem 0 0.4rem; opacity: 0.85; }
.ast-pills { display: flex; flex-wrap: wrap; gap: 0.32rem; }
.ast-pill { font-size: 0.76rem; font-weight: 550; padding: 0.18rem 0.6rem; border-radius: 999px; border: 1px solid; line-height: 1.5; }
.ast-pill.weak     { border-color: rgba(244,63,94,0.38); background: rgba(244,63,94,0.10); }
.ast-pill i { font-style: normal; font-weight: 800; margin-right: 0.15rem; }
.ast-pill.weak i { color: #F43F5E; } .ast-pill.mastered i { color: #10B981; }
.ast-pill.mastered { border-color: rgba(16,185,129,0.38); background: rgba(16,185,129,0.10); }
.ast-empty { font-size: 0.78rem; opacity: 0.68; }
.ast-pill.due { border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.12); }
.ast-pill small { margin-left: 0.35rem; font-size: 0.66rem; font-weight: 650; opacity: 0.75; }
.ast-review { padding: 0.7rem 0.8rem; margin-bottom: 0.6rem; font-size: 0.8rem; }
.ast-review-head { display: flex; justify-content: space-between; align-items: baseline; gap: 0.5rem; margin-bottom: 0.45rem; }
.ast-review-head b { font-size: 0.92rem; } .ast-review-head span { font-size: 0.68rem; }
.ast-week { margin-top: 0.55rem; font-size: 0.76rem; opacity: 0.85; }

/* ---------- header ---------- */
.ast-greet { font-size: 0.95rem; font-weight: 600; opacity: 0.7; margin-bottom: 0.15rem; }
.ast-title { font-family: var(--ast-display); font-size: 2.55rem !important; font-weight: 850; letter-spacing: -0.035em;
  line-height: 1.08; margin: 0; }
.ast-title .ast-grad-text { background-size: 200% auto; animation: ast-shine 8s linear infinite; }
@keyframes ast-shine { to { background-position: 200% center; } }
.ast-tagline { opacity: 0.66; margin: 0.45rem 0 1rem; font-size: 1rem; }

/* pipeline nodes */
.ast-pipeline { display: flex; flex-wrap: wrap; align-items: center; gap: 0; margin-bottom: 1.2rem; }
.ast-node { display: inline-flex; align-items: center; gap: 0.35rem; font-size: 0.76rem; font-weight: 650;
  padding: 0.32rem 0.7rem; border-radius: 999px; border: 1px solid var(--ast-line); background: var(--ast-glass); }
.ast-node.on { border-color: rgba(139,92,246,0.5); background: rgba(139,92,246,0.12);
  box-shadow: 0 0 0 3px rgba(139,92,246,0.08), 0 4px 14px -6px rgba(139,92,246,0.55); }
.ast-node.off { opacity: 0.55; border-style: dashed; }
.ast-link { width: 18px; height: 2px; background: var(--ast-grad); opacity: 0.55; }
.ast-link.off { background: var(--ast-line); }

/* ---------- stat tiles ---------- */
.ast-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.8rem; margin: 0 0 1.3rem; }
.ast-stat { display: flex; align-items: center; gap: 0.8rem; padding: 0.85rem 1rem; }
.ast-icon { width: 42px; height: 42px; flex: none; border-radius: 13px; display: grid; place-items: center; font-size: 1.15rem; }
.ast-icon.emerald { background: linear-gradient(135deg, rgba(16,185,129,0.25), rgba(16,185,129,0.08)); }
.ast-icon.rose    { background: linear-gradient(135deg, rgba(244,63,94,0.25), rgba(244,63,94,0.08)); }
.ast-icon.amber   { background: linear-gradient(135deg, rgba(245,158,11,0.28), rgba(245,158,11,0.08)); }
.ast-stat-value { font-family: var(--ast-display); font-size: 1.6rem; font-weight: 800; line-height: 1.05; letter-spacing: -0.02em; }
.ast-stat-label { font-size: 0.74rem; opacity: 0.72; margin-top: 0.1rem; }
.ast-ring-label { font-size: 0.72rem; font-weight: 800; }
@media (max-width: 820px) { .ast-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); } .ast-title { font-size: 2rem !important; } }

/* ---------- empty state ---------- */
.ast-hero { padding: 1.4rem 1.5rem; margin-bottom: 0.9rem; position: relative; overflow: hidden; }
.ast-hero::after { content: ""; position: absolute; right: -60px; top: -60px; width: 220px; height: 220px; border-radius: 50%;
  background: radial-gradient(circle, rgba(217,70,239,0.22), transparent 70%); }
.ast-hero h3 { margin: 0 0 0.35rem; font-family: var(--ast-display); font-size: 1.35rem; font-weight: 800; letter-spacing: -0.02em; }
.ast-hero p { margin: 0; opacity: 0.72; font-size: 0.94rem; max-width: 640px; }
[class*="st-key-qs_card_"] { background: var(--ast-glass); border: 1px solid var(--ast-line); border-radius: 18px;
  padding: 1rem 1rem 0.85rem; box-shadow: var(--ast-shadow); transition: transform .15s ease, border-color .15s ease; height: 100%; }
[class*="st-key-qs_card_"]:hover { transform: translateY(-2px); border-color: rgba(139,92,246,0.5); }
.ast-qs-icon { font-size: 1.5rem; }
.ast-qs-title { font-weight: 750; font-size: 0.98rem; margin-top: 0.3rem; }
.ast-qs-desc { font-size: 0.8rem; opacity: 0.72; margin: 0.15rem 0 0.2rem; min-height: 2.4em; }

/* ---------- chat ---------- */
.ast-row { display: flex; justify-content: flex-end; align-items: flex-end; gap: 0.55rem; margin: 0.9rem 0 0.4rem; }
.ast-bubble { max-width: 72%; padding: 0.7rem 1rem; border-radius: 18px 18px 4px 18px; color: #fff; font-size: 0.95rem;
  line-height: 1.5; background: var(--ast-grad); box-shadow: 0 10px 24px -14px rgba(139,92,246,0.9); word-wrap: break-word; }
.ast-avatar-sm { width: 30px; height: 30px; border-radius: 50%; flex: none; display: grid; place-items: center;
  font-size: 0.7rem; font-weight: 800; color: #fff; background: var(--ast-grad); object-fit: cover; }
[class*="st-key-tutor_"] [data-testid="stChatMessage"], [class*="st-key-pending"] [data-testid="stChatMessage"] {
  background: var(--ast-glass); border: 1px solid var(--ast-line); border-radius: 4px 20px 20px 20px;
  padding: 0.95rem 1.1rem; box-shadow: var(--ast-shadow); backdrop-filter: blur(12px); }
[data-testid="stChatMessage"] > div[aria-hidden="true"]:first-child {
  background: var(--ast-grad) !important; border-radius: 11px !important; color: #fff;
  box-shadow: 0 6px 16px -8px rgba(139,92,246,0.9); }
[data-testid="stChatInput"] { border-radius: 18px !important; box-shadow: 0 10px 30px -18px rgba(109,94,245,0.7); }
[data-testid="stBottomBlockContainer"] { background: transparent; }

/* "Your turn" question card */
[class*="st-key-qcard"] { position: relative; border-radius: 16px; padding: 0.85rem 1.05rem 0.3rem 1.25rem; margin-top: 0.5rem;
  background: linear-gradient(135deg, rgba(109,94,245,0.16), rgba(236,72,153,0.07));
  border: 1px solid rgba(139,92,246,0.45); overflow: hidden; }
[class*="st-key-qcard"]::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--ast-grad); }
.ast-qlabel { display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.68rem; font-weight: 800;
  letter-spacing: 0.14em; text-transform: uppercase; }
.ast-pulse { width: 7px; height: 7px; border-radius: 50%; background: var(--ast-fuchsia); box-shadow: 0 0 0 0 rgba(217,70,239,0.6);
  animation: ast-pulse 1.8s infinite; }
@keyframes ast-pulse { 70% { box-shadow: 0 0 0 8px rgba(217,70,239,0); } 100% { box-shadow: 0 0 0 0 rgba(217,70,239,0); } }

/* ---------- retrieval panel ---------- */
[data-testid="stExpander"] details { border-radius: 14px !important; border: 1px solid var(--ast-line) !important;
  background: rgba(140,140,170,0.04); }
.ast-mix { display: flex; height: 8px; border-radius: 99px; overflow: hidden; margin: 0.2rem 0 0.35rem; background: var(--ast-line); }
.ast-mix span.s { background: var(--ast-amber); } .ast-mix span.d { background: var(--ast-sky); } .ast-mix span.b { background: var(--ast-violet); }
.ast-legend { font-size: 0.72rem; opacity: 0.75; display: flex; gap: 0.9rem; flex-wrap: wrap; margin-bottom: 0.7rem; }
.ast-chunk { padding: 0.7rem 0.85rem; margin-bottom: 0.6rem; border-radius: 14px; border: 1px solid var(--ast-line);
  background: rgba(140,140,170,0.05); }
.ast-chunk-head { display: flex; align-items: center; gap: 0.45rem; flex-wrap: wrap; margin-bottom: 0.45rem; }
.ast-page { font-size: 0.72rem; font-weight: 800; padding: 0.14rem 0.55rem; border-radius: 8px; color: #fff; background: var(--ast-grad); }
.ast-tag { font-size: 0.68rem; font-weight: 650; border-radius: 7px; padding: 0.08rem 0.42rem; border: 1px solid var(--ast-line); }
.ast-tag.s { background: rgba(245,158,11,0.12); border-color: rgba(245,158,11,0.4); }
.ast-tag.d { background: rgba(59,130,246,0.12); border-color: rgba(59,130,246,0.4); }
.ast-scores { display: grid; grid-template-columns: 3.4rem minmax(0, 240px) 3.6rem; gap: 0.2rem 0.55rem; align-items: center;
  font-size: 0.7rem; margin-bottom: 0.45rem; max-width: 400px; }
.ast-bar { height: 6px; border-radius: 99px; background: rgba(140,140,170,0.18); overflow: hidden; }
.ast-bar > span { display: block; height: 100%; border-radius: 99px; }
.ast-bar.bm25 > span  { background: linear-gradient(90deg, #FBBF24, #F59E0B); }
.ast-bar.dense > span { background: linear-gradient(90deg, #60A5FA, #3B82F6); }
.ast-bar.rrf > span   { background: linear-gradient(90deg, #A78BFA, #8B5CF6); }
.ast-snippet { font-size: 0.8rem; opacity: 0.76; line-height: 1.5;
  display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }

/* ---------- login ---------- */
.ast-login-hero { padding: 7vh 0.5rem 0 0; }
.ast-login-hero h1 { font-family: var(--ast-display); font-size: 3.1rem !important; font-weight: 880; letter-spacing: -0.04em;
  line-height: 1.04; margin: 0.6rem 0 0.8rem; padding: 0; }
.ast-login-hero p.lead { font-size: 1.08rem; opacity: 0.7; max-width: 520px; margin: 0 0 1.4rem; }
.ast-features { display: grid; grid-template-columns: 1fr 1fr; gap: 0.7rem; max-width: 560px; }
.ast-feature { padding: 0.8rem 0.9rem; font-size: 0.84rem; }
.ast-feature b { display: block; font-size: 0.9rem; margin: 0.25rem 0 0.1rem; }
.ast-preview { margin-top: 1.3rem; max-width: 560px; padding: 0.9rem 1rem; font-size: 0.84rem; }
.ast-preview .q { display: flex; justify-content: flex-end; margin-bottom: 0.55rem; }
.ast-preview .q span { background: var(--ast-grad); color: #fff; padding: 0.4rem 0.75rem; border-radius: 14px 14px 4px 14px; }
.ast-preview .a { padding: 0.55rem 0.75rem; border-radius: 4px 14px 14px 14px; background: var(--ast-glass-strong); line-height: 1.5; }
.ast-tools { display: flex; flex-wrap: wrap; align-items: center; gap: 0.3rem; margin-top: 0.6rem; font-size: 0.74rem; }
.ast-tools span { padding: 0.15rem 0.5rem; border-radius: 999px; border: 1px solid var(--ast-line); font-family: ui-monospace, Menlo, monospace; }
.ast-tools i { opacity: 0.5; font-style: normal; }
.ast-cite { white-space: nowrap; font-size: 0.7rem; font-weight: 750; padding: 0.05rem 0.4rem; border-radius: 6px;
  background: rgba(139,92,246,0.16); border: 1px solid rgba(139,92,246,0.35); }
.ast-signin { margin-top: 12vh; padding: 1.8rem 1.6rem 1.3rem; text-align: center; }
.ast-signin .ast-brand-mark { width: 54px; height: 54px; border-radius: 16px; font-size: 1.6rem; margin: 0 auto 0.8rem; }
.ast-signin h3 { font-family: var(--ast-display); font-weight: 820; font-size: 1.45rem; letter-spacing: -0.02em; margin: 0 0 0.25rem; }
.ast-signin p { font-size: 0.88rem; opacity: 0.72; margin: 0; }
.st-key-login_btn button { height: 3rem; font-weight: 700; font-size: 0.98rem; border: none;
  background: var(--ast-grad) !important; box-shadow: 0 12px 28px -14px rgba(139,92,246,0.95); }
@media (max-width: 900px) { .ast-login-hero h1 { font-size: 2.3rem !important; } .ast-signin { margin-top: 1rem; } }
/* ---------- graded-answer banner ---------- */
.ast-result { display: flex; align-items: center; gap: 0.7rem; padding: 0.6rem 0.85rem; margin: 0 0 0.7rem;
  border-radius: 13px; border: 1px solid; font-size: 0.9rem; line-height: 1.35; }
.ast-result .ico { width: 30px; height: 30px; flex: none; border-radius: 50%; display: grid; place-items: center;
  font-weight: 900; color: #fff; font-size: 0.95rem; }
.ast-result b { display: block; font-size: 0.98rem; }
.ast-result span.sub { opacity: 0.78; font-size: 0.82rem; }
.ast-result.pass { background: rgba(16,185,129,0.12); border-color: rgba(16,185,129,0.45); }
.ast-result.pass .ico { background: #10B981; }
.ast-result.fail { background: rgba(244,63,94,0.10); border-color: rgba(244,63,94,0.42); }
.ast-result.fail .ico { background: #F43F5E; }

/* ---------- compact header (once a chat has started) ---------- */
.ast-compact { display: flex; align-items: center; justify-content: space-between; gap: 0.8rem; flex-wrap: wrap;
  padding: 0.55rem 0.9rem; margin: 0 0 0.9rem; border-radius: 14px; }
.ast-compact-title { font-family: var(--ast-display); font-weight: 850; font-size: 1.15rem; letter-spacing: -0.02em; }
.ast-compact-title .ast-chip { margin: 0 0 0 0.5rem; vertical-align: middle; }
.ast-mini { display: flex; gap: 0.45rem; flex-wrap: wrap; }
.ast-mini span { font-size: 0.78rem; font-weight: 650; padding: 0.18rem 0.6rem; border-radius: 999px;
  background: var(--ast-glass-strong); border: 1px solid var(--ast-line); white-space: nowrap; }
.ast-home-lead { font-size: 0.9rem; opacity: 0.75; margin: -0.3rem 0 0.7rem; }

/* ---------- agent trace ---------- */
.ast-trace-sum { margin-bottom: 0.7rem; }
.ast-trace { display: flex; flex-direction: column; gap: 0.4rem; }
.ast-trace-row { display: grid; grid-template-columns: 1.3rem 1.8rem minmax(0, 1fr) 170px; gap: 0.5rem; align-items: start;
  padding: 0.55rem 0.7rem; border-radius: 12px; border: 1px solid var(--ast-line); background: rgba(140,140,170,0.05);
  border-left: 3px solid var(--ast-line); }
.ast-trace-row.llm { border-left-color: #8B5CF6; } .ast-trace-row.tool { border-left-color: #10B981; }
.ast-trace-row.retrieve { border-left-color: #3B82F6; } .ast-trace-row.augment { border-left-color: #F59E0B; }
.ast-trace-row.fallback, .ast-trace-row.bad { border-left-color: #F43F5E; background: rgba(244,63,94,0.06); }
.ast-trace-n { font-size: 0.7rem; font-weight: 800; opacity: 0.6; padding-top: 0.15rem; text-align: right; }
.ast-trace-ico { font-size: 1rem; line-height: 1.3; }
.ast-trace-title { font-weight: 750; font-size: 0.85rem; word-break: break-word; }
.ast-trace-kind { margin-left: 0.45rem; font-size: 0.64rem; font-weight: 750; letter-spacing: 0.08em; text-transform: uppercase;
  opacity: 0.7; }
.ast-trace-line { font-size: 0.78rem; opacity: 0.85; line-height: 1.45; word-break: break-word; margin-top: 0.1rem; }
.ast-trace-line code { font-size: 0.74rem; white-space: pre-wrap; }
.ast-trace-err { color: inherit; font-weight: 700; }
.ast-trace-time { display: flex; flex-direction: column; gap: 0.25rem; align-items: flex-end; font-size: 0.72rem;
  font-variant-numeric: tabular-nums; padding-top: 0.2rem; }
.ast-wf { position: relative; width: 100%; height: 6px; border-radius: 99px; background: rgba(140,140,170,0.16); }
.ast-wf > span { position: absolute; top: 0; bottom: 0; border-radius: 99px; background: var(--ast-grad); }
@media (max-width: 640px) { .ast-trace-row { grid-template-columns: 1.1rem 1.5rem minmax(0, 1fr); }
  .ast-trace-time { grid-column: 3; align-items: stretch; } }

/* ---------- accessibility: honour reduced-motion ---------- */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.001ms !important; animation-iteration-count: 1 !important;
    transition-duration: 0.001ms !important; scroll-behavior: auto !important; }
  [class*="st-key-qs_card_"]:hover { transform: none; }
}
@media (max-width: 640px) { .ast-bubble { max-width: 86%; } .ast-stat-value { font-size: 1.3rem; } }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
