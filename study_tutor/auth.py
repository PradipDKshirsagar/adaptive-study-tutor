"""Google sign-in via Streamlit's built-in OpenID Connect (st.login / st.user / st.logout).

Flow: browser -> Google consent (prompt=select_account) -> /oauth2callback -> Streamlit
validates the ID token and sets a signed identity cookie -> st.user is populated.
Credentials live in .streamlit/secrets.toml (git-ignored); see secrets.toml.example.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

import streamlit as st

from study_tutor.learning.progress_store import claim_legacy_progress

_REQUIRED = ("redirect_uri", "cookie_secret", "client_id", "client_secret", "server_metadata_url")
_PLACEHOLDER_MARKERS = ("YOUR_", "PASTE_")
REPO_URL = "https://github.com/PradipDKshirsagar/adaptive-study-tutor"


@dataclass(frozen=True)
class CurrentUser:
    email: str
    name: str
    picture: str | None = None

    @property
    def initials(self) -> str:
        parts = [p for p in self.name.split() if p]
        return ("".join(p[0] for p in parts[:2]) or self.email[:1]).upper()

    @property
    def first_name(self) -> str:
        return (self.name.split() or [self.email.split("@")[0]])[0]


def auth_status() -> tuple[bool, list[str]]:
    """(configured, missing_or_placeholder_keys) for the [auth] section of secrets.toml."""
    try:
        section = st.secrets.get("auth")
    except Exception:  # no secrets.toml at all
        section = None
    if not section:
        return False, list(_REQUIRED)
    missing = [
        k for k in _REQUIRED if not section.get(k) or any(m in str(section.get(k)) for m in _PLACEHOLDER_MARKERS)
    ]
    return not missing, missing


def _identity() -> CurrentUser | None:
    """Read the signed-in identity from st.user (separate function so tests can patch it)."""
    if not st.user.is_logged_in:
        return None
    email = str(st.user.get("email") or st.user.get("sub") or "")
    name = str(st.user.get("name") or email.split("@")[0])
    return CurrentUser(email=email, name=name, picture=st.user.get("picture"))


def require_user(app_name: str) -> CurrentUser:
    """Gate the page: render setup or sign-in screens and stop until a user is signed in."""
    configured, missing = auth_status()
    if not configured:
        _setup_screen(missing)
        st.stop()
    user = _identity()
    if user is None:
        _login_screen(app_name)
        st.stop()
    if not st.session_state.get("_legacy_claimed"):
        st.session_state["_legacy_claimed"] = True
        if claim_legacy_progress(user.email):
            st.toast("Your earlier progress was added to this account.", icon="📦")
    return user


def user_card(user: CurrentUser) -> None:
    """Sidebar identity card + log-out (Google then offers the account chooser on next sign-in)."""
    avatar = (
        f'<img class="ast-avatar" src="{html.escape(user.picture, quote=True)}" alt="" referrerpolicy="no-referrer">'
        if user.picture
        else f'<div class="ast-avatar ast-initials">{html.escape(user.initials)}</div>'
    )
    st.markdown(
        f'<div class="ast-glass ast-user">{avatar}<div class="ast-user-text">'
        f"<b>{html.escape(user.name)}</b><span>{html.escape(user.email)}</span></div></div>",
        unsafe_allow_html=True,
    )
    st.button("Log out / switch account", icon="🚪", width="stretch", on_click=st.logout, key="logout_btn")


# ---------------- screens ----------------


def _login_screen(app_name: str) -> None:
    left, _, right = st.columns([1.35, 0.08, 0.9])
    with left:
        st.markdown(
            '<div class="ast-login-hero"><div class="ast-eyebrow">AI agent · RAG · Gemini</div>'
            '<h1>Learn faster from<br><span class="ast-grad-text">any textbook.</span></h1>'
            '<p class="lead">Upload a PDF and get a tutor that quizzes you, cites the exact page, '
            "and keeps drilling the concepts you miss until they stick.</p>"
            '<div class="ast-features">'
            '<div class="ast-glass ast-feature">📄<b>Grounded answers</b>'
            '<span class="ast-muted">Hybrid BM25 + vector search with page citations</span></div>'
            '<div class="ast-glass ast-feature">🧠<b>Adaptive memory</b>'
            '<span class="ast-muted">Tracks weak &amp; mastered concepts per book</span></div>'
            '<div class="ast-glass ast-feature">🤖<b>An AI agent you can watch</b>'
            '<span class="ast-muted">Gemini decides when to search, grade and plan; each tool call is traced</span>'
            "</div>"
            '<div class="ast-glass ast-feature">🔐<b>Private by account</b>'
            '<span class="ast-muted">Google sign-in, separate progress per user</span></div>'
            "</div>"
            '<div class="ast-glass ast-preview"><div class="q"><span>What does Hash.new(0) do?</span></div>'
            '<div class="a">It sets a <b>default value</b> returned for missing keys '
            '<span class="ast-cite">p. 79</span>, '
            'without storing the key <span class="ast-cite">p. 81</span>. <b>Your turn:</b> how is that different from '
            "<code>Hash.new { |h, k| h[k] = [] }</code>?</div>"
            '<div class="ast-tools"><span>🤖 Gemini</span><i>→</i><span>🔎 search_textbook("Hash default")</span>'
            "<i>→</i><span>📝 log_attempt(passed=True)</span><i>→</i><span>🗓️ review tomorrow</span></div>"
            "</div></div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f'<div class="ast-glass ast-signin"><div class="ast-brand-mark">🎓</div>'
            f"<h3>Welcome to {html.escape(app_name)}</h3><p>Sign in to pick up where you left off.</p></div>",
            unsafe_allow_html=True,
        )
        st.write("")
        st.button(
            "Continue with Google",
            type="primary",
            icon=":material/login:",
            width="stretch",
            on_click=st.login,
            key="login_btn",
        )
        st.caption("You'll choose a Google account. We only read your name, email and profile photo.")
        st.caption(f"[Source code, architecture and evaluation on GitHub ↗]({REPO_URL})")


def _setup_screen(missing: list[str]) -> None:
    st.markdown(
        '<div class="ast-title">🔐 Set up Google sign-in</div>'
        '<p class="ast-tagline">One-time setup (~5 minutes). The app stays locked until this is done.</p>',
        unsafe_allow_html=True,
    )
    st.warning(
        "Missing or placeholder values in `.streamlit/secrets.toml` → `[auth]`: " + ", ".join(f"`{k}`" for k in missing)
    )
    st.markdown("""
1. Open **Google Cloud Console → APIs & Services → OAuth consent screen** (Google Auth Platform)
   and create an **External** app. Add your Google accounts under **Audience → Test users**
   (only these can sign in while the app is in *Testing*).
2. Go to **Clients → Create client → Web application** and add this
   **Authorized redirect URI**: `http://localhost:8501/oauth2callback`
3. Copy the **Client ID** and **Client secret** into `.streamlit/secrets.toml`
   (template: `.streamlit/secrets.toml.example`).
4. Restart: `streamlit run app_lite.py`
""")
