"""Terminal tutor over a notes file: python -m study_tutor.cli (or the `study-tutor` command)."""

from google.genai import errors, types

from study_tutor.config import PROJECT_ROOT
from study_tutor.learning.progress_store import load_progress, progress_path, record_attempt
from study_tutor.llm.gemini_client import friendly_error, make_client, send_with_fallback

# --- CONFIGURATION ---
NOTES_FILE = PROJECT_ROOT / "notes" / "biology_notes.txt"  # Works with .pdf, .txt, or .md
BOOK = NOTES_FILE.name  # progress is stored per study material


# --- MEMORY HELPERS ---
def load_memory() -> dict:
    return load_progress(BOOK)


# --- AGENT TOOL: PERSISTENT MEMORY ---
def log_attempt(concept: str, passed: bool) -> str:
    """Records whether the student answered a concept correctly and updates weak/mastered lists."""
    result = record_attempt(concept, passed, book=BOOK)
    print(f"  [Memory Updated] {result}")
    return result


# --- RUN THE TUTOR ---
CHAT_MODEL = "gemini-3.5-flash"


def send(client, config, history, message):
    """One resilient turn: SDK retries + model fallback. Returns (text, history) or (None, history)."""
    try:
        response, history, model = send_with_fallback(
            client,
            CHAT_MODEL,
            config,
            history,
            message,
            on_fallback=lambda cur, nxt, e: print(f"  [{cur} unavailable ({e.code}) - trying {nxt}]"),
            tools=config.tools,  # our own loop: an invented tool name can't crash the session
        )
        return response.text, history
    except errors.APIError as e:
        print(f"\n  [!] {friendly_error(e)}\n")
        return None, history  # history unchanged: safe to resend


def run_tutor():
    if not NOTES_FILE.exists():
        print(f"Error: Put your study notes at {NOTES_FILE} first.")
        return

    client = make_client()
    memory = load_memory()

    # Upload the PDF or text notes so Gemini can reference them directly
    print(f"Loading study material: {NOTES_FILE.name}...")
    uploaded_notes = client.files.upload(file=str(NOTES_FILE))

    system_prompt = f"""
    You are an adaptive study tutor. Quiz the student strictly based on the attached study notes.

    Current Student Memory:
    - Weak concepts (prioritize these): {memory["weak_concepts"]}
    - Mastered concepts: {memory["mastered_concepts"]}

    Rules:
    1. Ask ONE concise question at a time.
    2. After the student answers, briefly explain why they were right or wrong.
    3. ALWAYS call log_attempt(concept, passed) after evaluating an answer.
    4. If the student misses a concept, follow up later with a different angle on that same concept until they master it.
    """  # noqa: E501 - prompt/report text: its line breaks are part of the output

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=[log_attempt],
        temperature=0.3,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    history = []

    # Start the session by passing the uploaded notes (retry until it works or the user quits)
    opener = [uploaded_notes, "Start the study session with my first question."]
    while True:
        text, history = send(client, config, history, opener)
        if text is not None:
            print(f"\nTutor: {text}\n")
            break
        if input("Press Enter to retry (or type 'quit'): ").strip().lower() in {"quit", "exit"}:
            return

    # Interactive study loop
    while True:
        user_answer = input("You (or type 'quit'): ").strip()
        if user_answer.lower() in {"quit", "exit"}:
            print(f"\nSession saved to progress/{progress_path(BOOK).name}. Good work!")
            break
        if not user_answer:
            continue

        text, history = send(client, config, history, user_answer)
        if text is None:
            print("  (Your answer wasn't sent - type it again to retry.)\n")
            continue
        print(f"\nTutor: {text}\n")


def main() -> None:
    run_tutor()


if __name__ == "__main__":
    main()
