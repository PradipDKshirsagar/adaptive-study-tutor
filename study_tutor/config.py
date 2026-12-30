"""Central configuration for the Adaptive Study Tutor."""

import os
from pathlib import Path

# Local data (index files, progress/) lives in the project root by default; override with
# STUDY_TUTOR_DATA_DIR to keep it elsewhere.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = Path(os.environ.get("STUDY_TUTOR_DATA_DIR", PROJECT_ROOT)).expanduser()

CHAT_MODEL = "gemini-3.5-flash"
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
EMBED_BATCH_SIZE = 50
# Free tier counts EACH text in a batch as one request: 100/min. Raise this on a paid plan.
EMBED_REQUESTS_PER_MINUTE = int(os.environ.get("EMBED_RPM", "95"))
EMBED_MAX_RETRIES = 8

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

CHUNKS_FILE = BASE_DIR / "textbook_chunks.json"
# Pre-built index of a CC BY-SA textbook, shipped with the repo for the hosted demo (see sample_book/).
SAMPLE_DIR = PROJECT_ROOT / "sample_book"
EMBEDDINGS_FILE = BASE_DIR / "textbook_embeddings.npy"
PROGRESS_DIR = BASE_DIR / "progress"  # one JSON file per textbook
CHECKPOINT_FILE = BASE_DIR / ".index_checkpoint.npz"  # resumable partial embeddings

MAX_TOOL_CALLS_PER_TURN = 10

# The hosted public demos (Streamlit Community Cloud); each links to the other.
AGENT_DEMO_URL = "https://adaptive-study-tutor.streamlit.app/"
LITE_DEMO_URL = "https://adaptive-study-tutor-lite.streamlit.app/"


def demo_mode() -> bool:
    """Public-demo mode (STUDY_TUTOR_DEMO=1): sample book preloaded, uploads kept to the visitor's session.

    Read on every call (not at import) so a hosted deployment's secrets, which Streamlit exposes as
    environment variables, and tests can switch it.
    """
    return os.environ.get("STUDY_TUTOR_DEMO", "").strip().lower() in {"1", "true", "yes"}
