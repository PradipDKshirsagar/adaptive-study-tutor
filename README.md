# 🎓 Adaptive Study Tutor

**Upload a PDF textbook and get an AI tutor that quizzes you, cites the exact page, and keeps drilling the concepts you miss.**

Hybrid retrieval-augmented generation (BM25 + Gemini embeddings fused with Reciprocal Rank Fusion), per-user adaptive memory, Google sign-in, and an architecture built to keep working when the LLM API is rate-limited or overloaded.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.46+-FF4B4B?logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Google_Gemini-API-8E75B2?logo=googlegemini&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

![Tutor conversation with page citations and retrieval details](docs/screenshots/chat.png)

| Sign-in | Dashboard | Retrieval transparency |
|---|---|---|
| ![Sign-in](docs/screenshots/signin.png) | ![Home](docs/screenshots/home.png) | ![Retrieved context](docs/screenshots/retrieval.png) |

---

## Features

- **Textbook RAG at book scale.** Page-aware chunking (≈1,000 chars, 150 overlap) of 300+ page PDFs, so every answer cites real page numbers.
- **Hybrid retrieval.** BM25 (implemented from scratch on an inverted index) and dense vector search (`gemini-embedding-001`, 768-d, NumPy cosine) are fused with **Reciprocal Rank Fusion**. Each reply shows which retriever found each chunk, with scores.
- **Adaptive tutoring.** The tutor grades each answer, logs the concept as *mastered* or *needs review*, and steers the next question toward the least-recently-practised weak concept.
- **Two architectures, side by side:**
  - `app.py`: an **agent** using Gemini function calling (`search_textbook`, `log_attempt`).
  - `app_lite.py`: an explicit **retrieve → augment → generate** pipeline that makes **one LLM call per turn**, with Pydantic-validated structured output.
- **Resilient to a busy API.** Client-side rate pacing, honouring the server's `retryDelay`, resumable checkpointed indexing, multi-model fallback, and graceful degradation to BM25-only retrieval.
- **Spaced-repetition planner (SM-2).** Every graded answer schedules the concept's next review: correct answers push it out (1 day, 6 days, then interval × ease), and mistakes bring it back today and lower its ease.
  - The lite tutor's next question always targets the most overdue concept.
  - The agentic tutor calls a `get_study_plan(minutes)` tool to plan a session.
  - The sidebar shows what's due now and what's coming up this week.
- **Grounding checks against hallucination.**
  - *Corrective retrieval:* when the best passage barely covers the question, the lite tutor rewrites it into the book's terminology and searches again. The agentic tutor gets a `LOW CONFIDENCE` signal from its search tool and re-queries itself. If coverage stays weak, the tutor is told to say the book doesn't cover it instead of answering from general knowledge.
  - *Citation verification:* every `(p. N)` in a reply is checked against the pages actually retrieved in the conversation. Unsupported pages are flagged in red as "not in sources".
- **Agent trace (observability).** Every reply has a step-by-step trace on a shared timeline: each Gemini round-trip and what it decided, each tool call with its arguments and result, retrievals with the pages they returned, model fallbacks, latency per step and token usage.
- **Google OAuth 2.0 / OpenID Connect** sign-in, with progress isolated per user and per book.
- **Measured, not guessed.** A retrieval evaluation harness compares BM25, dense, and hybrid retrieval (Hit@k, MRR), and a pytest suite covers the core logic.

## Architecture

### Lite pipeline (`app_lite.py`): one LLM call per turn

```mermaid
flowchart LR
    PDF[📄 PDF] --> X[pypdf<br/>page text] --> C[Chunker<br/>1000 chars / 150 overlap]
    C --> BM[(BM25<br/>inverted index)]
    C -. optional, paced .-> E[gemini-embedding-001] --> V[(768-d vectors<br/>.npy)]

    Q[Student message +<br/>tutor's last question] --> BM
    Q -. RETRIEVAL_QUERY .-> V
    BM --> F{{Reciprocal<br/>Rank Fusion}}
    V --> F
    F --> P[Prompt: passages with page tags<br/>+ weak / mastered concepts]
    P --> G[Gemini flash-lite<br/>→ flash fallback]
    G --> J[Structured JSON<br/>message · concept · passed]
    J --> UI[Chat UI + citations]
    J --> M[(Per-user progress<br/>progress/&lt;user&gt;/&lt;book&gt;.json)]
    M --> P
```

### Agentic version (`app.py`): Gemini decides when to use tools

```mermaid
sequenceDiagram
    participant S as Student
    participant A as Gemini agent
    participant T as search_textbook()
    participant L as log_attempt()
    S->>A: "My answer is …"
    A->>T: query = concept being tested
    T-->>A: [Page 79] … [Page 81] …
    A->>L: concept="hash defaults", passed=false
    L-->>A: Logged as NEEDS REVIEW
    A-->>S: Feedback citing (p. 79) + ONE new question
```

## Design decisions

| Decision | Why |
|---|---|
| **Hybrid BM25 + vectors with RRF** | BM25 is exact on code identifiers and jargon (`Hash.new`, `popen3`); embeddings catch paraphrases ("energy from sunlight" → photosynthesis). RRF fuses rankings without calibrating two incompatible score scales. |
| **One LLM call per turn (lite)** | The agentic loop needs 3–5 calls per turn, and each one can hit a 429/503. Retrieving in code and asking for structured JSON cut that to one call, which made the app far more reliable on the free tier. A second, small call is added only when retrieval looks weak (see corrective retrieval below). |
| **Local-first retrieval** | BM25 indexes instantly with zero API calls. Vectors are an optional upgrade, and if the embedding API is busy at query time, retrieval silently falls back to BM25 instead of failing. |
| **Rate pacing + `retryDelay` + checkpoints** | The free tier counts every text in a batch as one request (100/min). A sliding-window limiter keeps under it, 429s wait exactly as long as the server asks, and indexing resumes from the last saved batch. |
| **Model fallback** | Each model has its own capacity and quota. On 404/429/5xx the request moves to the next model (`flash-lite → flash`) after short retries. |
| **Page-scoped chunks** | Chunks never cross a page boundary, so citations are exact. |
| **Structured output (Pydantic)** | Grading (`concept`, `passed`) is machine-readable, so progress logging doesn't depend on parsing free text or on the model remembering to call a tool. |
| **Confidence from term coverage + cosine** | A cheap, local signal: does the best passage contain the question's key terms, or sit close in vector space? Words about the tutoring itself ("quiz me", "explain") are ignored, so requests aren't mistaken for missing content. The extra rewrite call happens only when retrieval looks weak, so strong turns still cost one call. |
| **Flag citations, don't silently fix them** | A second "repair" call would double the cost of every slip. Showing an unverified page in red is cheap, honest, and visible in the trace. |
| **Schedule replayed from history, not stored** | The SM-2 state is a pure function of the attempt log. Old progress files get a schedule with no migration, it can't drift out of sync, and reset needs no extra code. Replaying a few hundred attempts takes microseconds. |
| **Own tool-calling loop instead of the SDK's automatic one** | The agent evaluation caught Gemini calling a tool that doesn't exist (`log_attribute` instead of `log_attempt`). The SDK's automatic function calling raised `KeyError` and the whole turn failed. Retrying would be unsafe because `log_attempt` may already have written progress. The app now runs the loop itself: unknown names and failing tools go back to the model as errors listing the valid tools, so it corrects itself. A regression test replays the exact failure. |
| **Tracing by wrapping tools** | Each tool is wrapped with `functools.wraps` (the SDK still builds the same declaration, which a test checks), and the gaps between tool calls are the model's own round-trips. |
| **OIDC via `st.login`** | Real identity (Google), signed session cookie, account chooser on every sign-in; secrets stay in a git-ignored `secrets.toml`. |

## Evaluation

`python -m evaluation.run_eval` samples chunks from the indexed book, has Gemini write one student-style question per chunk (cached, about 6 API calls), and measures where each retriever ranks the source chunk.

**Results** (RubyNotesForProfessionals.pdf, 16 cases: 8 correct answers, 8 wrong). Full tables, including every misgraded case, are in `evaluation/agent_results.md`.

| Metric | Lite (1 structured call) | Agentic (function calling) |
|---|---|---|
| Grading accuracy | 88% | 100% |
| False passes (wrong → “correct”) | 12% (1 case) | 0% |
| False fails (correct → “wrong”) | 12% (1 case) | 0% |
| Citations to retrieved pages | 100% | 100% |
| Logged exactly once (agent) | – | 100% |
| Searched before grading (agent) | – | 100% |
| Model calls / turn | 1.0 | 4.2 |
| Latency / turn (median) | 4.9 s | 13.7 s |

How the numbers moved, one change at a time:

| Run | Change | Lite accuracy | Lite false passes / fails | Agent accuracy |
|---|---|---|---|---|
| 1 | Baseline | 81% | 0 / 3 | 93% |
| 2 | Grading rubric in the lite prompt; ambiguous case 213 reworded; contents pages skipped in retrieval | 81% | 1 / 2 | 100% |
| 3 | Lite reply schema asks for its reasoning (`check`) before the verdict | 88% | 1 / 1 | – (cached) |

What the misgraded cases showed:
- **Retrieval wasn't the cause.** The source passage was retrieved in every misgraded case. The errors came from the grading step.
- **The verdict contradicted the explanation.** In run 2, the lite replies to two correct answers restated what the student said and still began "That is incorrect." Gemini fills JSON fields in schema order, and `passed` came before any reasoning, so the model committed to a verdict first. Adding a `check` field ahead of `passed` lifted accuracy from 81% to 88%. The trace panel shows the `check` sentence for each graded answer.
- **The rubric alone only moved errors around.** It cut false fails but caused a false pass, which is worse.
- **What remains is model capacity.** Both remaining lite errors still contradict their own explanation. In 14 of its 16 cases the agentic tutor fell back to the same `gemini-3.5-flash-lite` model, yet it graded all 16 correctly. It makes 4 calls instead of 1 and has to search before grading. That's the trade: about 3× the latency for no misgrades on this set.
- **The dataset had one bad case.** Case 213 was worded in a way that could be read two ways, so both tutors failed it in run 1. It was reworded by hand (marked `human-edited` in the dataset).
- **Small set.** 16 cases is enough to catch the contradictions above, but too few to treat one case's difference as significant.

## Project structure

```
app_lite.py          Streamlit UI: hybrid RAG, one LLM call per turn
app.py               Streamlit UI: agentic version (Gemini function calling)
tutor_agent.py       Original CLI tutor
auth.py              Google OIDC sign-in gate, user card, setup guide
hybrid.py            BM25 inverted index, RRF fusion, HybridIndex.rank()/search()
rag.py               PDF extraction, chunking, embeddings, rate limiter, checkpoints
lite_tutor.py        Retrieve → augment → generate turn with structured output
tutor.py             Agent tools + system prompt for app.py
gemini_client.py     Client with retries, model fallback, friendly errors
scheduler.py         SM-2 spaced repetition: review queue, weekly outlook, session plans
grounding.py         Retrieval confidence, query rewriting, citation verification
agent_trace.py       Per-turn tracing: spans, wrapped tools, model-call gaps, token usage
progress_store.py    Per-user / per-book progress (atomic JSON writes)
ui/                  Design system (CSS) and reusable components
evaluation/          Retrieval evaluation (run_eval.py) and agent evaluation (agent_eval.py)
tests/               pytest suite (offline, no API calls)
```

## Getting started

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export GEMINI_API_KEY="your-key"          # https://aistudio.google.com/apikey
# Developed and tested on Python 3.15; requires 3.10+.
```

**Google sign-in (one time):**
1. In Google Cloud Console, create an OAuth consent screen (External) and add your accounts as test users.
2. Create an OAuth client of type *Web application* with the redirect URI `http://localhost:8501/oauth2callback`.
3. `cp .streamlit/secrets.toml.example .streamlit/secrets.toml` and fill in `client_id`, `client_secret`, and a random `cookie_secret`.

```bash
streamlit run app_lite.py      # recommended
streamlit run app.py           # agentic version
pytest                         # run the test suite
python -m evaluation.run_eval  # retrieval benchmark
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest                                   # 170 tests, offline, ~3 s
coverage run -m pytest && coverage report  # fails below 88% (currently 90%)
```

Every test runs offline: Gemini is replaced by fakes, and all data files go to a per-test temp folder.

- **Both apps, end to end** (`tests/test_apps.py`, Streamlit's headless `AppTest`):
  - the sign-in gates: missing API key, setup guide, login screen, claiming earlier progress;
  - the home view and quick-starts;
  - graded turns with the result banner, compact header, retrieval and trace panels;
  - fallback badges, failures that keep the conversation clean, new chat and reset.
- **Retrieval:** chunk sizes, overlap and word boundaries; BM25, dense and RRF fusion; BM25 fallback when embeddings fail.
- **Indexing and storage:** PDF extraction from generated PDFs; the full index build; save and reload; stale or corrupt index files; vectors attaching only to matching chunks.
- **Progress:** per-user and per-book isolation, path-traversal safety, migration of earlier progress.
- **Resilience:** rate limiting, `retryDelay` parsing, resumable indexing, model fallback, user-facing error messages.
- **Spaced repetition:** SM-2 intervals and ease, review order, UTC to local-day scheduling (tested in America/Denver), session plans, the agent's planning tool, and the review UI.
- **Grounding:** confidence scoring, query rewriting and retry, the "don't guess" instruction, citation parsing and flagging, the agent's `LOW CONFIDENCE` signal.
- **Agent:** one call per turn when retrieval is strong; the manual tool loop (unknown or failing tools, call IDs, the call budget); the trace (step order, tool arguments, fallbacks, token usage); unchanged tool declarations after wrapping.
- **Evaluation harnesses:**
  - retrieval metrics;
  - agent-eval case generation, one real turn per tutor (with progress isolated), the grading and tool-use metrics, the report, and resuming after errors.
- **Security and UI:** HTML escaping of textbook text in the UI; sign-in placeholder detection.

Not covered, by design (see `.coveragerc`):
- `tutor_agent.py`, the interactive terminal tutor;
- `ui/theme.py`, which is pure CSS;
- the `main()` of both evaluation scripts, which need a real API key (everything they call is tested);
- the PDF upload button, which `AppTest` can't drive (the extraction and indexing it calls are tested directly).

## Limitations & roadmap

- Storage is local JSON files and NumPy arrays, which suits a single machine. A multi-user deployment would move progress to a database and vectors to a vector store.
- Scanned PDFs need OCR, which isn't supported yet.
- Possible next steps:
  - misconception memory (recurring mistakes per concept);
  - tuning the confidence thresholds per book with the evaluation harness;
  - hand-labelled cases from real student answers to complement the synthetic agent-eval set.

## Tech stack

Python · Streamlit · Google Gemini (`google-genai`) · NumPy · pypdf · Pydantic · Authlib (OIDC) · pytest
