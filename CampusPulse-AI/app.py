"""
app.py — CampusPulse AI
========================
Main Streamlit entry point.

Run with:
    streamlit run app.py

Theme & visual design are anchored natively via `.streamlit/config.toml`
(light neutral palette, single academic navy accent `#1E3A5F`, muted semantic
tones) so every native Streamlit widget matches custom surfaces consistently.

All user data (uploaded PDFs, retrieval index, chat history, cached summaries
and deadlines, and the Gemini API client) lives inside st.session_state, which
is isolated per user browser session. No shared global mutable state is used
for user documents or API clients.
"""

import html as _html
import os
import sys
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Page config — MUST be the first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CampusPulse AI",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Local imports (after page_config)
# ---------------------------------------------------------------------------
from src.pdf_processor import (
    MAX_FILE_SIZE_BYTES,
    MAX_PDF_PAGES,
    MAX_UPLOAD_FILES,
    process_multiple_pdfs,
)
from src.retrieval import (
    build_chunk_index,
    get_document_full_text,
    retrieve_relevant_chunks,
)
from src.gemini_service import (
    GEMINI_MODEL,
    SUPPORTED_LANGUAGES,
    answer_question,
    create_gemini_client,
    extract_deadlines,
    is_fatal_api_error,
    summarize_document,
)
from src.ocr_processor import (
    get_ocr_instructions,
    get_ocr_status,
    is_ocr_available,
)

# Maximum chat messages kept in session memory
CHAT_HISTORY_MAX = 40  # 20 user + 20 assistant turns

# Navigation pages: (id, label, material_icon)
PAGES = [
    ("Home", "Home", ":material/home:"),
    ("Upload Documents", "Upload Documents", ":material/upload_file:"),
    ("Ask Questions", "Ask Questions", ":material/chat_bubble:"),
    ("Summaries", "Summaries", ":material/description:"),
    ("Deadlines", "Deadlines", ":material/calendar_today:"),
    ("About", "About", ":material/info:"),
]

# ---------------------------------------------------------------------------
# Minimal, cohesive CSS — complements `.streamlit/config.toml`
# Neutral canvas + single academic navy accent (#1E3A5F).
# NEVER overrides Streamlit's icon fonts (`[class*="css"]`).
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
:root {
    --cp-bg: #FFFFFF;
    --cp-surface: #F6F7F9;
    --cp-surface-hover: #ECEEF2;
    --cp-border: #E5E7EB;
    --cp-border-strong: #D1D5DB;
    --cp-text: #111827;
    --cp-text-secondary: #4B5563;
    --cp-text-muted: #6B7280;
    --cp-accent: #1E3A5F;
    --cp-accent-hover: #162B47;
    --cp-ok: #2E6F4E;
    --cp-ok-bg: #F2F8F5;
    --cp-ok-border: #CBE6D5;
    --cp-warn: #755110;
    --cp-warn-bg: #FCF8EE;
    --cp-warn-border: #EFE0BA;
    --cp-err: #7F2323;
    --cp-err-bg: #FCF3F3;
    --cp-err-border: #F2CCCC;
    --cp-info: #334155;
    --cp-info-bg: #F6F7F9;
    --cp-info-border: #E5E7EB;
    --cp-radius: 10px;
}

/* Clean transparent top header bar — removes double-header seam */
header[data-testid="stHeader"] {
    background-color: transparent;
}

/* Main page container — generous breathing room */
.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1020px;
}

/* ---- Sidebar ---- */
[data-testid="stSidebar"] {
    border-right: 1px solid var(--cp-border);
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.25rem;
}
.cp-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0 0.15rem 1rem 0.15rem;
    border-bottom: 1px solid var(--cp-border);
    margin-bottom: 1rem;
}
.cp-brand-mark {
    width: 34px;
    height: 34px;
    border-radius: 8px;
    background: var(--cp-accent);
    color: #FFFFFF;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    flex-shrink: 0;
}
.cp-brand-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--cp-text);
    line-height: 1.2;
}
.cp-brand-sub {
    font-size: 0.74rem;
    color: var(--cp-text-muted);
    margin-top: 1px;
}
.cp-side-section {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--cp-text-muted);
    margin: 1rem 0 0.45rem 0.15rem;
}
.cp-side-divider {
    border: none;
    border-top: 1px solid var(--cp-border);
    margin: 0.95rem 0 0.15rem 0;
}
.cp-side-doc {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.82rem;
    color: var(--cp-text-secondary);
    padding: 0.28rem 0.4rem;
    border-radius: 6px;
    word-break: break-word;
    line-height: 1.35;
}
.cp-side-empty {
    font-size: 0.81rem;
    color: var(--cp-text-muted);
    padding: 0.15rem 0.15rem;
}
.cp-dot {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    display: inline-block;
    flex-shrink: 0;
}
.cp-dot-ok { background: var(--cp-ok); }
.cp-dot-warn { background: #B7791F; }
.cp-dot-err { background: #B83232; }

.cp-conn-box {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.55rem 0.7rem;
    border-radius: 8px;
    background: var(--cp-bg);
    border: 1px solid var(--cp-border);
    font-size: 0.8rem;
    font-weight: 500;
    color: var(--cp-text);
    margin-top: 0.25rem;
}
.cp-conn-meta {
    font-size: 0.72rem;
    color: var(--cp-text-muted);
    margin-top: 0.3rem;
    padding-left: 0.15rem;
}

/* Sidebar nav buttons — crisp aligned list, subtle active pill */
[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start !important;
    text-align: left !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 0.7rem !important;
    min-height: 2.3rem !important;
    border-radius: 7px !important;
    box-shadow: none !important;
}
[data-testid="stSidebar"] .stButton > button p {
    margin: 0 !important;
}

/* Compact spacing between sidebar nav items */
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div {
    gap: 0.25rem;
}

/* ---- Page Header ---- */
.cp-header {
    padding-bottom: 1.1rem;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid var(--cp-border);
}
.cp-page-title {
    font-size: 1.65rem;
    font-weight: 700;
    color: var(--cp-text);
    letter-spacing: -0.02em;
    line-height: 1.25;
    margin: 0;
}
.cp-page-subtitle {
    font-size: 0.94rem;
    color: var(--cp-text-secondary);
    margin: 0.35rem 0 0 0;
    line-height: 1.5;
}

/* ---- Equal-height metric grid (Home) ---- */
.cp-stats-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.25rem 0 1.35rem 0;
}
.cp-stat {
    background: var(--cp-bg);
    border: 1px solid var(--cp-border);
    border-radius: var(--cp-radius);
    padding: 0.9rem 1rem;
}
.cp-stat-label {
    font-size: 0.73rem;
    font-weight: 500;
    color: var(--cp-text-muted);
    margin-bottom: 0.2rem;
}
.cp-stat-value {
    font-size: 1.2rem;
    font-weight: 650;
    color: var(--cp-text);
    letter-spacing: -0.01em;
}

/* ---- Equal-height feature grid (Home) ---- */
.cp-feat-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 1.15rem 0 1rem 0;
}
.cp-feat {
    background: var(--cp-surface);
    border: 1px solid var(--cp-border);
    border-radius: var(--cp-radius);
    padding: 1.05rem 1rem;
    display: flex;
    flex-direction: column;
}
.cp-feat-num {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: var(--cp-text-muted);
    margin-bottom: 0.45rem;
}
.cp-feat h4 {
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--cp-text);
    margin: 0 0 0.3rem 0;
}
.cp-feat p {
    font-size: 0.82rem;
    color: var(--cp-text-secondary);
    line-height: 1.48;
    margin: 0;
}

/* ---- General cards ---- */
.cp-panel {
    background: var(--cp-bg);
    border: 1px solid var(--cp-border);
    border-radius: var(--cp-radius);
    padding: 1.15rem 1.25rem;
    margin-bottom: 0.85rem;
}
.cp-panel h3 {
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--cp-text);
    margin: 0 0 0.55rem 0;
}
.cp-panel p, .cp-panel li {
    font-size: 0.88rem;
    color: var(--cp-text-secondary);
    line-height: 1.58;
}
.cp-panel ol, .cp-panel ul {
    margin: 0;
    padding-left: 1.15rem;
}
.cp-panel li {
    margin-bottom: 0.35rem;
}
.cp-panel li:last-child {
    margin-bottom: 0;
}

/* ---- Subtle restrained callouts (no loud 4px rainbow stripes) ---- */
.cp-note {
    border-radius: 8px;
    padding: 0.72rem 0.95rem;
    font-size: 0.86rem;
    line-height: 1.5;
    border: 1px solid var(--cp-info-border);
    background: var(--cp-info-bg);
    color: var(--cp-info);
    margin-bottom: 0.85rem;
}
.cp-note-warning {
    background: var(--cp-warn-bg);
    border-color: var(--cp-warn-border);
    color: var(--cp-warn);
}
.cp-note-error {
    background: var(--cp-err-bg);
    border-color: var(--cp-err-border);
    color: var(--cp-err);
}
.cp-note-success {
    background: var(--cp-ok-bg);
    border-color: var(--cp-ok-border);
    color: var(--cp-ok);
}

/* ---- Empty state ---- */
.cp-empty {
    background: var(--cp-surface);
    border: 1px dashed var(--cp-border-strong);
    border-radius: var(--cp-radius);
    padding: 2rem 1.25rem;
    text-align: center;
    margin-top: 0.75rem;
}
.cp-empty h3 {
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--cp-text);
    margin: 0 0 0.25rem 0;
}
.cp-empty p {
    font-size: 0.85rem;
    color: var(--cp-text-muted);
    margin: 0;
}

/* ---- Chips / Pills (monochrome neutral) ---- */
.cp-chip {
    display: inline-block;
    background: var(--cp-surface);
    color: var(--cp-text-secondary);
    border: 1px solid var(--cp-border);
    border-radius: 999px;
    padding: 0.16rem 0.62rem;
    font-size: 0.76rem;
    font-weight: 500;
    margin: 0.1rem 0.28rem 0.1rem 0;
}
.cp-chip-ok {
    background: var(--cp-ok-bg);
    color: var(--cp-ok);
    border-color: var(--cp-ok-border);
}
.cp-chip-warn {
    background: var(--cp-warn-bg);
    color: var(--cp-warn);
    border-color: var(--cp-warn-border);
}
.cp-chip-err {
    background: var(--cp-err-bg);
    color: var(--cp-err);
    border-color: var(--cp-err-border);
}

/* ---- Chat thread ---- */
.cp-chat-row-user {
    display: flex;
    justify-content: flex-end;
    margin: 0.7rem 0;
}
.cp-chat-row-ai {
    display: flex;
    justify-content: flex-start;
    margin: 0.7rem 0;
}
.cp-bubble-user {
    background: var(--cp-accent);
    color: #FFFFFF;
    border-radius: 12px 12px 3px 12px;
    padding: 0.72rem 1rem;
    max-width: 78%;
    font-size: 0.92rem;
    line-height: 1.5;
    word-break: break-word;
}
.cp-bubble-ai {
    background: var(--cp-bg);
    color: var(--cp-text);
    border: 1px solid var(--cp-border);
    border-radius: 12px 12px 12px 3px;
    padding: 0.85rem 1.05rem;
    max-width: 84%;
    font-size: 0.92rem;
    line-height: 1.62;
    word-break: break-word;
}
.cp-bubble-err {
    background: var(--cp-err-bg);
    color: var(--cp-err);
    border: 1px solid var(--cp-err-border);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    max-width: 84%;
    font-size: 0.9rem;
    line-height: 1.5;
}
.cp-bubble-role {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.25rem;
    opacity: 0.72;
}
.cp-citations {
    margin-top: 0.65rem;
    padding-top: 0.5rem;
    border-top: 1px solid var(--cp-border);
    font-size: 0.77rem;
    color: var(--cp-text-muted);
}

/* ---- Result section header ---- */
.cp-result-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    padding: 0.6rem 0.95rem;
    background: var(--cp-surface);
    border: 1px solid var(--cp-border);
    border-radius: 8px;
    margin-bottom: 0.75rem;
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--cp-text);
}

/* ---- Footer footnote ---- */
.cp-footnote {
    font-size: 0.78rem;
    color: var(--cp-text-muted);
    border-top: 1px solid var(--cp-border);
    padding-top: 0.85rem;
    margin-top: 1.25rem;
    line-height: 1.5;
}

/* ---- Native file uploader clean polish ---- */
[data-testid="stFileUploaderDropzone"] {
    border-radius: var(--cp-radius);
    border-color: var(--cp-border-strong);
    background-color: var(--cp-surface);
}

/* ---- Responsive breakpoints ---- */
@media (max-width: 1024px) {
    .cp-stats-grid,
    .cp-feat-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .cp-bubble-user,
    .cp-bubble-ai,
    .cp-bubble-err {
        max-width: 92%;
    }
}
@media (max-width: 640px) {
    .main .block-container {
        padding-top: 1.2rem;
        padding-left: 0.85rem;
        padding-right: 0.85rem;
    }
    .cp-page-title {
        font-size: 1.38rem;
    }
    .cp-stats-grid,
    .cp-feat-grid {
        grid-template-columns: 1fr;
    }
    .cp-bubble-user,
    .cp-bubble-ai,
    .cp-bubble-err {
        max-width: 98%;
    }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# UI helpers (every dynamic string is HTML-escaped)
# ---------------------------------------------------------------------------

def render_header(title: str, subtitle: str):
    st.markdown(
        f"<div class='cp-header'>"
        f"<h1 class='cp-page-title'>{_html.escape(title)}</h1>"
        f"<p class='cp-page-subtitle'>{_html.escape(subtitle)}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_note(message: str, kind: str = "info", label: str = ""):
    valid_kinds = {"info", "warning", "error", "success"}
    suffix = f" cp-note-{kind}" if kind in valid_kinds and kind != "info" else ""
    prefix = f"<strong>{_html.escape(label)}</strong> " if label else ""
    st.markdown(
        f"<div class='cp-note{suffix}' role='status'>"
        f"{prefix}{_html.escape(message)}</div>",
        unsafe_allow_html=True,
    )


def render_empty(title: str, subtitle: str):
    st.markdown(
        f"<div class='cp-empty'>"
        f"<h3>{_html.escape(title)}</h3>"
        f"<p>{_html.escape(subtitle)}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _resolve_api_key() -> str:
    """Resolve GEMINI_API_KEY from env (.env) first, then Streamlit secrets."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if isinstance(secret_key, str) and secret_key.strip():
            return secret_key.strip()
    except Exception:
        pass
    return ""


def _resolve_model_override() -> str:
    """Read optional GEMINI_MODEL override from env or Streamlit secrets."""
    env_model = os.environ.get("GEMINI_MODEL", "").strip()
    if env_model:
        return env_model
    try:
        secret_model = st.secrets.get("GEMINI_MODEL", "")
        if isinstance(secret_model, str) and secret_model.strip():
            return secret_model.strip()
    except Exception:
        pass
    return GEMINI_MODEL


def _submit_chat_question(question_text: str):
    """Execute retrieval + grounded Gemini QA and append turn to session history."""
    clean_q = (question_text or "").strip()
    if not clean_q:
        st.warning("Please enter a question before submitting.")
        return

    lang = st.session_state.language
    with st.spinner("Searching documents and generating answer..."):
        chunks = retrieve_relevant_chunks(
            st.session_state.chunk_index,
            clean_q,
            top_k=5,
        )
        result = answer_question(
            chunks,
            clean_q,
            language=lang,
            client=st.session_state.gemini_client,
            model=st.session_state.gemini_model,
        )

    st.session_state.chat_history.append(
        {"role": "user", "content": clean_q, "sources": [], "fabricated": [], "is_error": False}
    )

    if result["success"]:
        if result.get("model"):
            st.session_state.gemini_model = result["model"]
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", []),
                "fabricated": result.get("fabricated_labels", []),
                "is_error": False,
            }
        )
    else:
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": result["error"],
                "sources": [],
                "fabricated": [],
                "is_error": True,
            }
        )

    if len(st.session_state.chat_history) > CHAT_HISTORY_MAX:
        st.session_state.chat_history = st.session_state.chat_history[-CHAT_HISTORY_MAX:]


def _navigate_to(target_page: str):
    st.session_state.current_page = target_page
    st.rerun()


# ---------------------------------------------------------------------------
# Session state initialisation (isolated per browser session)
# ---------------------------------------------------------------------------

def init_session_state():
    defaults = {
        "pdf_results": [],
        "chunk_index": None,
        "chat_history": [],
        "summaries_cache": {},
        "deadlines_cache": {},
        "gemini_client": None,
        "gemini_model": GEMINI_MODEL,
        "gemini_ok": False,
        "gemini_error": "",
        "language": "English",
        "current_page": "Home",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()

# Normalise any legacy page name stored in an existing browser session
_valid_page_ids = {p[0] for p in PAGES}
if st.session_state.current_page not in _valid_page_ids:
    st.session_state.current_page = "Home"

# Initialise per-session Gemini client when not yet connected
if not st.session_state.gemini_ok:
    api_key = _resolve_api_key()
    model_override = _resolve_model_override()
    ok, client_obj, msg = create_gemini_client(api_key=api_key, model=model_override)
    st.session_state.gemini_ok = ok
    st.session_state.gemini_client = client_obj
    if ok:
        st.session_state.gemini_model = msg
        st.session_state.gemini_error = ""
    else:
        st.session_state.gemini_error = msg


# ---------------------------------------------------------------------------
# Derived counts
# ---------------------------------------------------------------------------

_readable_docs = [r for r in st.session_state.pdf_results if r.get("has_text")]
_chunk_count = (
    len(st.session_state.chunk_index.chunks)
    if st.session_state.chunk_index and not st.session_state.chunk_index.is_empty
    else 0
)
_max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div class='cp-brand'>
            <span class='cp-brand-mark'>CP</span>
            <div>
                <div class='cp-brand-title'>CampusPulse AI</div>
                <div class='cp-brand-sub'>Academic Assistant</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div class='cp-side-section'>Workspace</div>", unsafe_allow_html=True)

    for page_id, page_label, page_icon in PAGES:
        is_active = st.session_state.current_page == page_id
        if st.button(
            page_label,
            key=f"nav_{page_id}",
            icon=page_icon,
            type="primary" if is_active else "tertiary",
            use_container_width=True,
        ):
            st.session_state.current_page = page_id
            st.rerun()

    st.markdown("<hr class='cp-side-divider'>", unsafe_allow_html=True)
    st.markdown("<div class='cp-side-section'>Response Language</div>", unsafe_allow_html=True)

    lang_keys = list(SUPPORTED_LANGUAGES.keys())
    lang_choice = st.selectbox(
        "Response language",
        options=lang_keys,
        index=lang_keys.index(st.session_state.language),
        format_func=lambda k: SUPPORTED_LANGUAGES[k],
        key="lang_select",
        label_visibility="collapsed",
    )
    if lang_choice != st.session_state.language:
        st.session_state.language = lang_choice

    st.markdown("<hr class='cp-side-divider'>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='cp-side-section'>Documents ({len(_readable_docs)})</div>",
        unsafe_allow_html=True,
    )
    if not st.session_state.pdf_results:
        st.markdown("<div class='cp-side-empty'>No files uploaded yet.</div>", unsafe_allow_html=True)
    else:
        for r in st.session_state.pdf_results:
            dot_cls = "cp-dot-ok" if r.get("has_text") else "cp-dot-warn"
            st.markdown(
                f"<div class='cp-side-doc'><span class='cp-dot {dot_cls}'></span>"
                f"<span>{_html.escape(r['filename'])}</span></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<hr class='cp-side-divider'>", unsafe_allow_html=True)
    if st.session_state.gemini_ok:
        st.markdown(
            f"<div class='cp-conn-box'>"
            f"<span class='cp-dot cp-dot-ok'></span>"
            f"<span>Gemini connected</span></div>"
            f"<div class='cp-conn-meta'>{_html.escape(st.session_state.gemini_model)}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='cp-conn-box'>"
            "<span class='cp-dot cp-dot-err'></span>"
            "<span>API key required</span></div>"
            "<div class='cp-conn-meta'>Set GEMINI_API_KEY in .env or secrets</div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# PAGES
# ---------------------------------------------------------------------------

page = st.session_state.current_page

# ============================================================
# HOME
# ============================================================
if page == "Home":
    render_header(
        title="CampusPulse AI",
        subtitle="Upload college notices, circulars, and exam PDFs to get source-cited answers, summaries, and deadlines.",
    )

    if not st.session_state.gemini_ok:
        render_note(
            f"{st.session_state.gemini_error} Local PDF upload and indexing still work, "
            "but AI answers, summaries, and deadline extraction require a valid key.",
            kind="warning",
            label="Gemini AI not connected.",
        )

    # 4-up equal-height workspace metrics
    ai_label = "Connected" if st.session_state.gemini_ok else "Disconnected"
    st.markdown(
        f"<div class='cp-stats-grid'>"
        f"<div class='cp-stat'><div class='cp-stat-label'>Documents Ready</div>"
        f"<div class='cp-stat-value'>{len(_readable_docs)}</div></div>"
        f"<div class='cp-stat'><div class='cp-stat-label'>Indexed Chunks</div>"
        f"<div class='cp-stat-value'>{_chunk_count}</div></div>"
        f"<div class='cp-stat'><div class='cp-stat-label'>Language</div>"
        f"<div class='cp-stat-value'>{_html.escape(st.session_state.language)}</div></div>"
        f"<div class='cp-stat'><div class='cp-stat-label'>AI Status</div>"
        f"<div class='cp-stat-value'>{ai_label}</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Clean 2-column quick start + primary action
    col_steps, col_cta = st.columns([3, 1.4], vertical_alignment="center")
    with col_steps:
        st.markdown(
            """
            <div class='cp-panel' style='margin-bottom:0;'>
                <h3>Getting started</h3>
                <ol>
                    <li><strong>Upload Documents</strong> — Add one or more college PDFs (notices, syllabi, timetables).</li>
                    <li><strong>Ask Questions</strong> — Query your files and verify exact source pages.</li>
                    <li><strong>Summaries &amp; Deadlines</strong> — Condense circulars and list explicit dates.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_cta:
        if st.button(
            "Upload Documents",
            type="primary",
            icon=":material/upload_file:",
            use_container_width=True,
        ):
            _navigate_to("Upload Documents")
        if st.button(
            "Ask Questions",
            type="secondary",
            icon=":material/chat_bubble:",
            use_container_width=True,
        ):
            _navigate_to("Ask Questions")

    # 4-up equal-height capabilities grid
    st.markdown(
        """
        <div class='cp-feat-grid'>
            <div class='cp-feat'>
                <div class='cp-feat-num'>01</div>
                <h4>Source-cited Q&amp;A</h4>
                <p>Answers come strictly from retrieved PDF excerpts with verified page references.</p>
            </div>
            <div class='cp-feat'>
                <div class='cp-feat-num'>02</div>
                <h4>Structured summaries</h4>
                <p>Long circulars condensed into clear bullet points preserving exact dates and rules.</p>
            </div>
            <div class='cp-feat'>
                <div class='cp-feat-num'>03</div>
                <h4>Deadline extraction</h4>
                <p>Pulls explicitly stated dates into a table without guessing missing years.</p>
            </div>
            <div class='cp-feat'>
                <div class='cp-feat-num'>04</div>
                <h4>Multilingual output</h4>
                <p>Responds in English, Hindi, or Gujarati from the sidebar selector.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='cp-footnote'>"
        "<strong>Privacy:</strong> Uploaded PDFs stay in your browser session memory only and "
        "are never written to disk or shared with other users. Relevant text excerpts are sent "
        "to Google's Gemini API when you invoke AI features."
        "</div>",
        unsafe_allow_html=True,
    )


# ============================================================
# UPLOAD DOCUMENTS
# ============================================================
elif page == "Upload Documents":
    render_header(
        title="Upload Documents",
        subtitle=f"Add up to {MAX_UPLOAD_FILES} college PDFs per batch (maximum {_max_mb} MB and {MAX_PDF_PAGES} pages each).",
    )

    ocr_status_text = (
        "Optional OCR is active — scanned pages are processed automatically."
        if is_ocr_available()
        else "Password-protected PDFs cannot be read. Scanned PDFs require optional Tesseract OCR (see About)."
    )
    render_note(
        f"{ocr_status_text} Relevant excerpts are sent to Google's Gemini API during Q&A, "
        "summaries, or deadline scans. Do not upload confidential personal documents.",
        kind="info",
        label="Notice:",
    )

    uploaded_files = st.file_uploader(
        "Select PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Up to {MAX_UPLOAD_FILES} .pdf files ({_max_mb} MB max each).",
    )

    if uploaded_files:
        c_btn, c_info = st.columns([1.4, 3.6], vertical_alignment="center")
        with c_btn:
            process_btn = st.button(
                "Process Documents",
                type="primary",
                icon=":material/arrow_forward:",
                use_container_width=True,
            )
        with c_info:
            st.caption(
                f"{len(uploaded_files)} file(s) selected. Processing replaces the current session documents."
            )

        if process_btn:
            with st.spinner("Validating and extracting text from PDFs..."):
                results = process_multiple_pdfs(
                    uploaded_files,
                    ocr_language=st.session_state.language,
                )
                st.session_state.pdf_results = results
                st.session_state.chunk_index = build_chunk_index(results)
                st.session_state.chat_history = []
                st.session_state.summaries_cache = {}
                st.session_state.deadlines_cache = {}
            st.rerun()

    if st.session_state.pdf_results:
        st.markdown("<hr class='cp-side-divider' style='margin:1.25rem 0 1rem 0;'>", unsafe_allow_html=True)
        st.subheader("Processed files")

        ok_count = len(_readable_docs)
        err_count = sum(1 for r in st.session_state.pdf_results if r.get("error"))
        if ok_count > 0 and err_count == 0:
            render_note(
                f"{ok_count} document(s) indexed into {_chunk_count} searchable chunks.",
                kind="success",
                label="Ready:",
            )
        elif ok_count > 0:
            render_note(
                f"{ok_count} document(s) ready ({_chunk_count} chunks); {err_count} file(s) failed validation.",
                kind="warning",
                label="Partial success:",
            )
        else:
            render_note(
                "No readable text could be extracted from the uploaded files.",
                kind="error",
                label="Action needed:",
            )

        for result in st.session_state.pdf_results:
            if result.get("error"):
                status_tag = "Error"
                chip_cls = "cp-chip-err"
            elif result.get("has_text"):
                status_tag = "Readable · OCR" if result.get("ocr_applied") else "Readable"
                chip_cls = "cp-chip-ok"
            else:
                status_tag = "No text"
                chip_cls = "cp-chip-warn"

            with st.expander(result["filename"], expanded=bool(result.get("error"))):
                st.markdown(
                    f"<span class='cp-chip {chip_cls}'>{_html.escape(status_tag)}</span>",
                    unsafe_allow_html=True,
                )
                if result.get("error"):
                    render_note(result["error"], kind="error")
                else:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total pages", int(result["total_pages"]))
                    m2.metric("Readable pages", int(len(result["pages"])))
                    m3.metric("OCR used", "Yes" if result.get("ocr_applied") else "No")

                for warning in result.get("warnings", []):
                    render_note(warning, kind="warning")

        a1, a2, _ = st.columns([1.4, 1.4, 3.2])
        with a1:
            if _chunk_count > 0 and st.button(
                "Ask Questions",
                type="primary",
                icon=":material/chat_bubble:",
                use_container_width=True,
            ):
                _navigate_to("Ask Questions")
        with a2:
            if st.button(
                "Clear All",
                type="secondary",
                icon=":material/delete:",
                use_container_width=True,
            ):
                st.session_state.pdf_results = []
                st.session_state.chunk_index = None
                st.session_state.chat_history = []
                st.session_state.summaries_cache = {}
                st.session_state.deadlines_cache = {}
                st.rerun()
    else:
        render_empty(
            "No documents uploaded yet",
            "Choose one or more PDF files above, then click Process Documents.",
        )


# ============================================================
# ASK QUESTIONS
# ============================================================
elif page == "Ask Questions":
    render_header(
        title="Ask Questions",
        subtitle="Query your uploaded PDFs in natural language and inspect verified page citations.",
    )

    if not st.session_state.pdf_results:
        render_note(
            "Upload one or more PDFs before asking questions.",
            kind="warning",
            label="No documents:",
        )
        if st.button("Go to Upload Documents", type="primary", icon=":material/upload_file:"):
            _navigate_to("Upload Documents")
        st.stop()

    if not st.session_state.chunk_index or st.session_state.chunk_index.is_empty:
        render_note(
            "No searchable text was found in your uploaded documents. They may be scanned or empty.",
            kind="warning",
            label="No index:",
        )
        st.stop()

    if not st.session_state.gemini_ok:
        render_note(
            st.session_state.gemini_error,
            kind="error",
            label="Gemini AI not connected.",
        )
        st.stop()

    chips = " ".join(
        f"<span class='cp-chip'>{_html.escape(r['filename'])}</span>"
        for r in _readable_docs
    )
    st.markdown(
        f"<div style='margin-bottom:0.85rem; font-size:0.82rem; color:#6B7280;'>"
        f"Searching across &nbsp;{chips}</div>",
        unsafe_allow_html=True,
    )

    lang = st.session_state.language

    if st.session_state.chat_history:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(
                    f"<div class='cp-chat-row-user'>"
                    f"<div class='cp-bubble-user'>"
                    f"<div class='cp-bubble-role'>You</div>"
                    f"{_html.escape(msg['content'])}"
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
            elif msg.get("is_error"):
                st.markdown(
                    f"<div class='cp-chat-row-ai'>"
                    f"<div class='cp-bubble-err'>"
                    f"<div class='cp-bubble-role'>Request failed</div>"
                    f"{_html.escape(msg['content'])}"
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
            else:
                answer_html = _html.escape(msg["content"]).replace("\n", "<br>")
                sources_html = ""
                if msg.get("sources"):
                    pills = " ".join(
                        f"<span class='cp-chip'>"
                        f"{_html.escape(s['filename'])} · p.{int(s['page_number'])}"
                        f"</span>"
                        for s in msg["sources"]
                    )
                    sources_html = f"<div class='cp-citations'>Verified sources: {pills}</div>"
                fab_html = ""
                if msg.get("fabricated"):
                    fab_html = (
                        "<div class='cp-note cp-note-warning' "
                        "style='margin:0.6rem 0 0 0; font-size:0.8rem;'>"
                        "Some citation labels could not be matched to retrieved excerpts "
                        "and were excluded from Verified sources."
                        "</div>"
                    )
                st.markdown(
                    f"<div class='cp-chat-row-ai'>"
                    f"<div class='cp-bubble-ai'>"
                    f"<div class='cp-bubble-role'>CampusPulse AI</div>"
                    f"{answer_html}{sources_html}{fab_html}"
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
    else:
        render_empty(
            "Ask your first question",
            "Type a question below or start with one of the suggested prompts.",
        )
        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        starters = [
            "What is the main topic of these documents?",
            "What are the important deadlines and dates?",
            "What instructions must students follow?",
        ]
        sp_cols = st.columns(3)
        for col, starter in zip(sp_cols, starters):
            with col:
                if st.button(starter, use_container_width=True, key=f"starter_{starter}"):
                    _submit_chat_question(starter)
                    st.rerun()

    st.markdown("<hr class='cp-side-divider' style='margin:1.25rem 0 1rem 0;'>", unsafe_allow_html=True)

    with st.form("chat_form", clear_on_submit=True):
        question = st.text_input(
            "Ask a question",
            placeholder="e.g. What is the last date to submit the assignment?",
            label_visibility="collapsed",
        )
        c_ask, c_clr, c_lang = st.columns([1.3, 1.0, 3.7], vertical_alignment="center")
        with c_ask:
            submitted = st.form_submit_button(
                "Ask Question",
                type="primary",
                icon=":material/search:",
                use_container_width=True,
            )
        with c_clr:
            clear_chat = st.form_submit_button("Clear Chat", use_container_width=True)
        with c_lang:
            st.caption(f"Responding in {SUPPORTED_LANGUAGES.get(lang, lang)}")

    if clear_chat:
        st.session_state.chat_history = []
        st.rerun()

    if submitted:
        if question.strip():
            _submit_chat_question(question)
            st.rerun()
        else:
            st.warning("Please enter a question before submitting.")


# ============================================================
# SUMMARIES
# ============================================================
elif page == "Summaries":
    render_header(
        title="Summaries",
        subtitle="Generate concise, structured summaries preserving exact dates, names, and page references.",
    )

    if not st.session_state.pdf_results:
        render_note("Upload one or more PDFs before generating summaries.", kind="warning", label="No documents:")
        if st.button("Go to Upload Documents", type="primary", icon=":material/upload_file:"):
            _navigate_to("Upload Documents")
        st.stop()

    if not st.session_state.gemini_ok:
        render_note(st.session_state.gemini_error, kind="error", label="Gemini AI not connected.")
        st.stop()

    if not _readable_docs:
        render_note("None of the uploaded documents contain extractable text.", kind="warning")
        st.stop()

    doc_names = [r["filename"] for r in _readable_docs]
    lang = st.session_state.language

    c_sel, c_btn = st.columns([3.5, 1.5], vertical_alignment="bottom")
    with c_sel:
        selected_doc = st.selectbox("Document", doc_names)
    with c_btn:
        gen_summary = st.button(
            "Generate Summary",
            type="primary",
            icon=":material/description:",
            use_container_width=True,
        )

    cache_key = (selected_doc, lang)

    if gen_summary:
        doc_text = get_document_full_text(st.session_state.pdf_results, selected_doc)
        if not doc_text:
            render_note("Could not retrieve text for this document.", kind="error")
        else:
            with st.spinner(f"Summarising {selected_doc}..."):
                result = summarize_document(
                    doc_text,
                    selected_doc,
                    language=lang,
                    client=st.session_state.gemini_client,
                    model=st.session_state.gemini_model,
                )
            st.session_state.summaries_cache[cache_key] = result
            if result.get("success") and result.get("model"):
                st.session_state.gemini_model = result["model"]

    cached = st.session_state.summaries_cache.get(cache_key)
    if cached:
        if cached["success"]:
            st.markdown(
                f"<div class='cp-result-bar'>"
                f"<span>{_html.escape(selected_doc)}</span>"
                f"<span class='cp-chip'>{_html.escape(lang)}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if cached.get("truncated"):
                render_note(
                    "This document exceeded the character limit for single-pass summarisation. "
                    "Only the beginning was analysed.",
                    kind="warning",
                    label="Truncated:",
                )
            with st.container(border=True):
                st.markdown(cached["summary"])
            st.download_button(
                label="Download Summary (.md)",
                icon=":material/download:",
                data=f"# Summary: {selected_doc}\n\n{cached['summary']}\n",
                file_name=f"{os.path.splitext(selected_doc)[0]}_summary.md",
                mime="text/markdown",
            )
        else:
            render_note(cached["error"], kind="error")
    else:
        render_empty(
            "No summary yet",
            "Select a document above and click Generate Summary.",
        )


# ============================================================
# DEADLINES
# ============================================================
elif page == "Deadlines":
    render_header(
        title="Deadlines",
        subtitle="Extract explicit submission dates, schedules, and time-sensitive instructions.",
    )

    if not st.session_state.pdf_results:
        render_note("Upload one or more PDFs before extracting deadlines.", kind="warning", label="No documents:")
        if st.button("Go to Upload Documents", type="primary", icon=":material/upload_file:"):
            _navigate_to("Upload Documents")
        st.stop()

    if not st.session_state.gemini_ok:
        render_note(st.session_state.gemini_error, kind="error", label="Gemini AI not connected.")
        st.stop()

    if not _readable_docs:
        render_note("No extractable text found in uploaded documents.", kind="warning")
        st.stop()

    lang = st.session_state.language
    doc_names = [r["filename"] for r in _readable_docs]

    render_note(
        "Only dates explicitly written in the document are listed. Missing years are never guessed.",
        kind="info",
        label="Accuracy policy:",
    )

    scan_mode = st.radio(
        "Scope",
        ["All uploaded documents", "Single document"],
        horizontal=True,
    )

    if scan_mode == "Single document":
        c_sel, c_btn = st.columns([3.5, 1.5], vertical_alignment="bottom")
        with c_sel:
            selected_docs = [st.selectbox("Document", doc_names)]
        with c_btn:
            run_scan = st.button(
                "Extract Deadlines",
                type="primary",
                icon=":material/calendar_today:",
                use_container_width=True,
            )
    else:
        selected_docs = doc_names
        run_scan = st.button(
            "Extract Deadlines",
            type="primary",
            icon=":material/calendar_today:",
        )

    if run_scan:
        for doc_name in selected_docs:
            doc_text = get_document_full_text(st.session_state.pdf_results, doc_name)
            if not doc_text:
                continue
            with st.spinner(f"Extracting dates from {doc_name}..."):
                result = extract_deadlines(
                    doc_text,
                    doc_name,
                    language=lang,
                    client=st.session_state.gemini_client,
                    model=st.session_state.gemini_model,
                )
            st.session_state.deadlines_cache[(doc_name, lang)] = result
            if result.get("success") and result.get("model"):
                st.session_state.gemini_model = result["model"]
            if not result["success"] and is_fatal_api_error(result.get("error", "")):
                render_note(
                    "Stopped scanning remaining documents to avoid unnecessary API errors.",
                    kind="warning",
                    label="Batch stopped:",
                )
                break

    any_shown = False
    combined_export = []
    for doc_name in selected_docs:
        cached = st.session_state.deadlines_cache.get((doc_name, lang))
        if not cached:
            continue
        any_shown = True
        st.markdown(
            f"<div class='cp-result-bar'><span>{_html.escape(doc_name)}</span>"
            f"<span class='cp-chip'>{_html.escape(lang)}</span></div>",
            unsafe_allow_html=True,
        )
        if cached["success"]:
            if cached.get("truncated"):
                render_note(
                    "This document exceeded the character limit. Later pages may contain additional deadlines.",
                    kind="warning",
                    label="Truncated:",
                )
            with st.container(border=True):
                st.markdown(cached["deadlines"])
            combined_export.append(f"## {doc_name}\n\n{cached['deadlines']}")
        else:
            render_note(cached["error"], kind="error")

    if combined_export:
        st.download_button(
            label="Download Deadlines (.md)",
            icon=":material/download:",
            data="# Extracted Deadlines\n\n" + "\n\n---\n\n".join(combined_export) + "\n",
            file_name="campuspulse_deadlines.md",
            mime="text/markdown",
        )
    elif not any_shown:
        render_empty(
            "No deadlines extracted yet",
            "Click Extract Deadlines to scan your selected document(s).",
        )


# ============================================================
# ABOUT
# ============================================================
elif page == "About":
    render_header(
        title="About",
        subtitle="System stack, privacy posture, and known limitations.",
    )

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    ocr_status = get_ocr_status()
    ocr_line = (
        "Scanned PDFs: OCR active."
        if ocr_status["available"]
        else "Scanned PDFs: OCR not installed (optional)."
    )

    st.markdown(
        """
        <div class='cp-panel'>
            <h3>Project overview</h3>
            <p>
                CampusPulse AI helps students understand college notices, circulars, syllabi,
                assignment instructions, and exam schedules. Documents are indexed locally with
                Unicode-aware TF-IDF retrieval, and Google Gemini generates grounded answers,
                summaries, and deadline tables with validated source citations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class='cp-panel'>
                <h3>Technology stack</h3>
                <ul>
                    <li><strong>Python {_html.escape(py_ver)}</strong> — Runtime</li>
                    <li><strong>Streamlit</strong> — Web interface</li>
                    <li><strong>Google Gemini ({_html.escape(st.session_state.gemini_model)})</strong> — AI generation</li>
                    <li><strong>PyMuPDF</strong> — PDF text extraction</li>
                    <li><strong>NumPy</strong> — TF-IDF vector math</li>
                    <li><strong>python-dotenv</strong> — Local configuration</li>
                    <li><strong>pytesseract + Pillow</strong> — Optional OCR</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class='cp-panel'>
                <h3>Known limitations</h3>
                <ul>
                    <li>{_html.escape(ocr_line)}</li>
                    <li>TF-IDF retrieval is keyword-based, not semantic embeddings.</li>
                    <li>Cross-language queries may not match lexically across scripts.</li>
                    <li>Session-only storage; refreshing clears uploaded PDFs.</li>
                    <li>Limits: {_max_mb} MB, {MAX_PDF_PAGES} pages per PDF, {MAX_UPLOAD_FILES} files per batch.</li>
                    <li>Not load-tested for high-concurrency production traffic.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class='cp-panel'>
            <h3>Privacy &amp; security</h3>
            <p>
                Uploaded PDFs remain in your browser session memory (<code>st.session_state</code>)
                with per-session Gemini client isolation. Files are not written to disk or shared
                between sessions. On the Gemini API free tier, Google may use submitted prompts
                to improve its products — avoid uploading confidential or sensitive documents.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("OCR setup for scanned PDFs", expanded=False):
        if ocr_status["available"]:
            st.success(f"OCR is available. {ocr_status['message']}")
        else:
            st.warning(f"OCR is not available. {ocr_status['message']}")
            st.markdown(get_ocr_instructions())
