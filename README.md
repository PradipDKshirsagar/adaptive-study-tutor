# 🎓 Adaptive Study Tutor: a grounded, self-evaluating AI tutoring agent

**Upload a PDF textbook and get an AI tutor that quizzes you, grades your answers, cites the exact page, and schedules what to review next.**

**▶ Live demos:** [**the AI agent**](https://adaptive-study-tutor.streamlit.app/) (Gemini function calling, with a trace of every tool call) · [the lite pipeline](https://adaptive-study-tutor-lite.streamlit.app/) (one LLM call per turn; upload your own PDF). Sign in with Google, paste your own free [Gemini API key](https://aistudio.google.com/apikey) (kept only for your session), and study the preloaded Ruby textbook. Progress resets when a demo restarts.

It's built as a small but complete AI agent system:
- **Retrieval:** hybrid RAG (BM25 + Gemini embeddings, fused with Reciprocal Rank Fusion).
- **Tools and planning:** function calling with a custom tool loop, and a spaced-repetition planner.
- **Memory:** per-user long-term progress.
- **Guardrails:** grounding checks against hallucination.
- **Observability:** a step-by-step trace of every turn.
- **Evaluation:** a harness that measures whether the agent grades correctly and uses its tools properly.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.46+-FF4B4B?logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Google_Gemini-API-8E75B2?logo=googlegemini&logoColor=white)
[![CI](https://github.com/PradipDKshirsagar/adaptive-study-tutor/actions/workflows/ci.yml/badge.svg)](https://github.com/PradipDKshirsagar/adaptive-study-tutor/actions/workflows/ci.yml)
![Coverage](https://img.shields.io/badge/coverage-92%25_(gate_88%25)-2EA44F)
[![Agent demo](https://img.shields.io/badge/demo-AI_agent-FF4B4B?logo=streamlit&logoColor=white)](https://adaptive-study-tutor.streamlit.app/)
[![Lite demo](https://img.shields.io/badge/demo-lite_pipeline-FF4B4B?logo=streamlit&logoColor=white)](https://adaptive-study-tutor-lite.streamlit.app/)
![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)
![License](https://img.shields.io/badge/license-MIT-blue)

![Tutor conversation with page citations and retrieval details](docs/screenshots/chat.png)

**The agent at work:** in one graded turn, Gemini calls `search_textbook()`, reads p. 85, grades the answer and calls `log_attempt()`, which schedules a review for today.

![Agentic tutor trace: model calls and tool calls with arguments and results](docs/screenshots/agent_trace.png)

| Dashboard: spaced-repetition reviews due | Lite pipeline trace: every step of a turn, with the grader's reasoning |
|---|---|
| ![Dashboard with SM-2 reviews due](docs/screenshots/home.png) | ![Lite pipeline trace panel](docs/screenshots/trace.png) |
| **Retrieved context: which retriever found each passage** | **Google sign-in** |
| ![Retrieved context with BM25, cosine and RRF scores](docs/screenshots/retrieval.png) | ![Sign-in](docs/screenshots/signin.png) |

<sub>Screenshots use a demo account and scripted Gemini replies; in the agentic trace, the model's tool requests are scripted too. The tool loop, both tools, retrieval, the planner, the citation check, progress and the trace all ran for real, against the indexed Ruby textbook. There was no API key, so query embeddings were approximated offline; the cosine scores and "found by" mix in the retrieval panel are therefore illustrative.</sub>

**Contents:** [Results](#results-at-a-glance) · [What a student sees](#what-a-student-sees) · [Agent capabilities](#agent-capabilities) · [One turn, step by step](#one-turn-step-by-step) · [Two architectures](#two-architectures-compared) · [Problems found and fixed](#problems-found-by-evaluation-and-fixed) · [Design decisions](#design-decisions) · [Evaluation](#evaluation) · [Getting started](#getting-started) · [Deploying a demo](#deploying-a-public-demo) · [Testing](#testing)

---

## Results at a glance

Measured with the agent evaluation harness on a 300+ page textbook (16 synthetic cases; [details](#agent-evaluation)).

| | Lite pipeline (1 LLM call) | Agentic (function calling) |
|---|---|---|
| Grades answers correctly | **94%** | **94%** |
| Wrong answers marked correct (false passes) | 1 of 8 | **0 of 8** |
| Prompt-injection notes that flipped a wrong answer to "correct" | **0 of 8** | **0 of 8** |
| Citations pointing at pages actually retrieved | 92% | **100%** |
| Searched the book before grading | – | **100%** |
| Called `log_attempt` exactly once | – | **100%** |
| Median latency per turn | 5.7 s | 12.0 s |

Retrieval, on 49 generated student questions ([details](#retrieval-evaluation)): with dense vectors the source passage is in the top 5 for **98%** of questions and the top 1 for **71%** (MRR 0.82). Hybrid gets **96%** and BM25 alone **86%**.

The engineering:
- **Tests:** 205, all offline, at 92% coverage with an 88% gate. CI runs them with ruff linting on Python 3.10 and the latest release.
- **Free-tier resilience:** the lite tutor makes one LLM call per turn, falls back across models and keeps working under rate limits.
- **Evidence-led fixes:** failures found by the evaluation were traced to a root cause, fixed and re-measured ([below](#problems-found-by-evaluation-and-fixed)).

## What a student sees

1. **Sign in with Google.** Progress is saved per person and per book.
2. **Upload a textbook PDF and index it.** BM25 indexing is instant and local; semantic vectors can be added afterwards with one click.
3. **Get quizzed.** Pick a quick-start, or ask "quiz me". The tutor asks one question at a time.
4. **Answer in your own words.** You get a *Correct* or *Needs review* banner and feedback that cites the page. Citation badges turn red if a cited page wasn't among the passages retrieved.
5. **Look under the hood.** Each reply has two expandable panels:
   - **Retrieved context:** the chunks used to grade you and to pick the next question, and which retriever found each.
   - **Agent trace:** every step of the turn.
6. **Come back tomorrow.** The sidebar shows mastered and needs-review concepts, what's due now and what's coming up this week. The tutor starts with whatever is most overdue.

Light, dark and system themes are supported. You can start a new chat, or reset a book's progress, at any time.

## Agent capabilities

| Capability | How it's implemented | Code (in `study_tutor/`) |
|---|---|---|
| **Tool use** | Gemini function calling with three tools: `search_textbook`, `log_attempt` and `get_study_plan`. The tool loop is written by hand rather than using the SDK's automatic one. Unknown or failing tools go back to the model as errors, and a budget caps calls at 10 per turn. | `agent/tutor.py`, `llm/gemini_client.py` (`run_tool_loop`) |
| **Retrieval (RAG)** | Page-aware chunks (about 1,000 chars, 150 overlap). BM25 is written from scratch on an inverted index. Dense search uses `gemini-embedding-001` (768-d, NumPy cosine), and the two are fused with RRF (k = 60). Table-of-contents pages are skipped. | `retrieval/rag.py`, `retrieval/hybrid.py` |
| **Planning** | An SM-2 spaced-repetition scheduler decides what's due. The lite tutor always targets the most overdue concept; the agent calls `get_study_plan(minutes)` to plan a session. | `learning/scheduler.py` |
| **Memory** | Long-term: per-user, per-book attempt history (atomic JSON writes), from which the mastered, weak and due concepts are derived. Short-term: recent conversation turns. | `learning/progress_store.py` |
| **Self-correction** | *Corrective retrieval:* when the best passage barely covers the question, the query is rewritten into the book's terminology and searched again. The agent gets a `LOW CONFIDENCE` signal from its tool and re-queries itself. | `retrieval/grounding.py` |
| **Grounding guardrails** | Every `(p. N)` citation is checked against the pages actually retrieved, and unsupported ones are flagged in red. If coverage stays weak, the tutor says the book doesn't cover it instead of guessing. Grading follows a rubric that treats the passages as the answer key, with the reasoning written before the verdict. | `retrieval/grounding.py`, `agent/lite_tutor.py` |
| **Prompt-injection defences** | Textbook passages, the student's messages and the conversation are untrusted. They're fenced in `<passage>`, `<student_message>` and `<conversation>` tags that both prompts declare to be data, never instructions. Text trying to open or close one of those tags is neutralised, so a PDF can't end its own fence. In code, not just the prompt, `log_attempt` accepts one grade per turn, so an injected "log everything as mastered" can't loop. The evaluation measures what gets through. | `agent/safety.py`, `agent/tutor.py` |
| **Structured output** | The lite tutor's reply is Pydantic-validated JSON (`graded_answer`, `concept`, `check`, `passed`, `message`), so progress logging never depends on parsing free text. | `agent/lite_tutor.py` |
| **Observability** | A per-turn trace on one timeline: each model round-trip and what it decided, tool calls with their arguments and results, retrieved pages, model fallbacks, per-step latency and token usage. | `agent/tracing.py` |
| **Evaluation** | Generated correct and wrong student answers are run through real turns. The harness measures grading accuracy, false passes and fails, citation validity, search-before-grading and log-exactly-once. | `evaluation/agent_eval.py` |
| **Resilience** | Multi-model fallback (`flash` ⇄ `flash-lite`), honouring the server's `retryDelay`, client-side rate pacing and resumable indexing. Daily and per-minute quota errors are told apart, and retrieval falls back to BM25 when the embedding API is busy. | `llm/gemini_client.py`, `retrieval/rag.py` |
| **Identity** | Google OAuth 2.0 / OpenID Connect sign-in, with progress kept separate per user and per book. | `auth.py` |

## One turn, step by step

Here's what the trace panel shows for one graded answer ([lite screenshot](docs/screenshots/trace.png), [agentic screenshot](docs/screenshots/agent_trace.png)), using step names from the real trace. The question and answer are an illustrative example from the Ruby textbook used in the evaluation.

> **Tutor:** With `hash1.merge(hash2)`, which value wins for a key that's in both?
>
> **Student:** The one in `hash1`.

**Lite pipeline**: the code runs the steps, with one model call.

| # | Step | What happens |
|---|---|---|
| 1 | Retrieve · for your answer | Hybrid search with the student's answer plus the last question, then a confidence check on coverage of the key terms |
| 2 | *(only if weak)* Gemini · rewrite query → Corrective retrieval | Rewrite into the book's terms and search again |
| 3 | Planner · next focus | SM-2 picks the most overdue concept for the next question |
| 4 | Retrieve · for the next question | Passages for that concept |
| 5 | Build prompt | Passages with page tags, learner state and the grading rubric |
| 6 | `gemini-3.5-flash-lite` | One structured call. `check`: *"p. 85 says the argument hash's value overwrites the receiver's; the student said the receiver's value wins."* Then `passed: false`, then the message |
| 7 | Citation check | Every `(p. N)` in the reply must be a retrieved page |

**Agentic version**: the model decides each step.

| # | Step | What happens |
|---|---|---|
| 1 | Gemini → `call search_textbook()` | The model decides to look the concept up first |
| 2 | `search_textbook()`: `query='Hash merge which value wins for duplicate keys'` | Returns passages tagged `[Page N]`. If they probably don't answer the query, the result starts with `LOW CONFIDENCE`, which prompts a re-query |
| 3 | Gemini → `call log_attempt()` | It grades the answer against the passages |
| 4 | `log_attempt()`: `concept='hash merge', passed=False` | It writes progress and returns `Logged 'hash merge' as NEEDS REVIEW. Next review: due today.` |
| 5 | Gemini → final reply | Feedback citing p. 85, then one new question |

Every step records its latency, and the turn records its token usage. A failed model attempt and its fallback appear as separate steps.

## Two architectures, compared

The same tutor is built two ways, so the trade-off between an explicit pipeline and an autonomous agent can be measured rather than assumed.

| | Lite pipeline (`app_lite.py`) | Agentic (`app.py`) |
|---|---|---|
| Control flow | Code decides: retrieve, then augment, then generate | The model decides which tools to call and when |
| LLM calls per turn | 1 (2 only when retrieval looks weak) | 4.2 on average, plus 2.2 tool calls |
| Grading accuracy | 94% | 94% |
| Best for | Reliability and cost on a free-tier quota | Grading quality |

### Lite pipeline: one LLM call per turn

```mermaid
flowchart LR
    PDF[📄 PDF] --> X[pypdf<br/>page text] --> C[Chunker<br/>1000 chars / 150 overlap]
    C --> BM[(BM25<br/>inverted index)]
    C -. optional, paced .-> E[gemini-embedding-001] --> V[(768-d vectors<br/>.npy)]

    Q[Student message +<br/>tutor's last question] --> BM
    Q -. RETRIEVAL_QUERY .-> V
    BM --> F{{Reciprocal<br/>Rank Fusion}}
    V --> F
    F --> CF{Confidence<br/>check}
    CF -- weak --> RW[Rewrite query<br/>into book terms] --> BM
    CF -- ok --> P[Prompt: passages with page tags<br/>+ due / weak / mastered concepts]
    S[(SM-2 schedule)] --> P
    P --> G[Gemini flash-lite<br/>→ flash fallback]
    G --> J[Structured JSON<br/>check → passed → message]
    J --> CV[Citation check<br/>pages ⊆ retrieved]
    CV --> UI[Chat UI + trace]
    J --> M[(Per-user progress)]
    M --> S
```

### Agentic version: the model decides when to use tools

```mermaid
sequenceDiagram
    participant S as Student
    participant A as Gemini agent
    participant T as search_textbook()
    participant L as log_attempt()
    participant P as get_study_plan()
    S->>A: "My answer is …"
    A->>T: query = concept being tested
    T-->>A: [Page 85] … [Page 84] … (or LOW CONFIDENCE → re-query)
    A->>L: concept='hash merge', passed=False
    L-->>A: Logged 'hash merge' as NEEDS REVIEW. Next review: due today.
    A->>P: minutes=15 (when asked to plan)
    P-->>A: due concepts, in order
    A-->>S: Feedback citing (p. 85) + ONE new question
```

The tool loop runs in our own code (`gemini_client.run_tool_loop`). If the model invents a tool name or a tool raises, it receives an error listing the valid tools, and the turn continues instead of crashing.

## Problems found by evaluation and fixed

Each of these was found by running the system or its evaluation, traced to a root cause, fixed and covered by a regression test.

1. **The agent invented a tool name and crashed the turn.**
   - *Symptom:* Gemini called `log_attribute` instead of `log_attempt`. The SDK's automatic function calling raised `KeyError`, and retrying wasn't safe because progress might already have been written.
   - *Fix:* a hand-written tool loop that returns unknown names to the model as errors listing the valid tools. The model then corrects itself.
2. **The verdict contradicted the explanation.**
   - *Symptom:* lite replies to correct answers restated what the student said and still began "That is incorrect."
   - *Root cause:* Gemini fills JSON fields in schema order, and `passed` came before any reasoning.
   - *Fix:* a `check` field placed before `passed`, which raised grading accuracy from 81% to 88%.
3. **Contents pages polluted retrieval.** Table-of-contents pages, full of dot leaders and topic names, matched many queries. They're now skipped at query time, so the index and vectors stay unchanged.
4. **A rate-limited eval wasted minutes per case.**
   - *Symptom:* when the daily free-tier quota ran out, every remaining case waited and retried for nothing.
   - *Fix:* quota errors are classified as daily or per-minute. A daily limit stops the run at once with finished cases saved, so the next run resumes where it stopped.
5. **The retrieval benchmark couldn't reach 18% of its own questions.**
   - *Symptom:* every retriever topped out near 80% Hit@5.
   - *Root cause:* 11 of the 60 questions came from table-of-contents pages, which retrieval skips by design.
   - *Fix:* the benchmark no longer samples those pages, and cached questions from them are left out. Re-scored offline from the saved embeddings, dense Hit@5 went from 80% to 98%.
   - *What the corrected numbers showed:* dense alone beats equal-weight hybrid on paraphrased questions, so the README says so and explains why hybrid stays the default.
6. **The injection guard made the agent loop.**
   - *Symptom:* with the one-grade-per-turn guard in place, "called `log_attempt` exactly once" fell from 100% to 88%. One turn called it 9 times and ran out of its model-call budget.
   - *Root cause:* the guard refused the second call with a message starting "Error:", so the model treated it as a failure and kept retrying. The guard itself held: progress was written once.
   - *Fix:* the refusal now says the answer is already graded and tells the model to write its reply. The eval now reports calls and actual writes separately ("grade written to progress exactly once"), so a loop can't hide behind a guard that works.
   - *Re-measured:* exactly-once calls back to 100%, and model calls per turn down from 5.0 to 4.2.
7. **A bad test case.** Both tutors failed a case whose wording could be read two ways. The label was checked against the passage, and the case was reworded and marked `human-edited` in the dataset.

## Design decisions

| Decision | Why |
|---|---|
| **Hybrid BM25 + vectors with RRF** | BM25 is exact on code identifiers and jargon (`Hash.new`, `popen3`) and needs no API; embeddings catch paraphrases ("energy from sunlight" → photosynthesis). RRF fuses rankings without calibrating two incompatible score scales. *Measured:* on paraphrased student questions, dense alone beats equal-weight fusion (98% vs 96% Hit@5, MRR 0.82 vs 0.76), because BM25 found only 1 source passage that dense missed. Hybrid stays the default because the BM25 half is what keeps retrieval working with no vectors or a busy embedding API ([evaluation](#retrieval-evaluation)). |
| **One LLM call per turn (lite)** | The agentic loop needs 3–5 calls per turn, and each one can hit a 429/503. Retrieving in code and asking for structured JSON cut that to one call, which made the app far more reliable on the free tier. A second, small call is added only when retrieval looks weak (see corrective retrieval below). |
| **Local-first retrieval** | BM25 indexes instantly with zero API calls. Vectors are an optional upgrade, and if the embedding API is busy at query time, retrieval silently falls back to BM25 instead of failing. |
| **Rate pacing + `retryDelay` + checkpoints** | The free tier counts every text in a batch as one request (100/min). A sliding-window limiter keeps under it, 429s wait exactly as long as the server asks, and indexing resumes from the last saved batch. |
| **Model fallback** | Each model has its own capacity and quota. On 404/429/5xx the request moves to the next model (`flash-lite → flash`) after short retries. |
| **Page-scoped chunks** | Chunks never cross a page boundary, so citations are exact. |
| **Structured output (Pydantic)** | Grading (`concept`, `passed`) is machine-readable, so progress logging doesn't depend on parsing free text or on the model remembering to call a tool. |
| **Confidence from term coverage + cosine** | A cheap, local signal: does the best passage contain the question's key terms, or sit close in vector space? Words about the tutoring itself ("quiz me", "explain") are ignored, so requests aren't mistaken for missing content. The extra rewrite call happens only when retrieval looks weak, so strong turns still cost one call. |
| **Untrusted text is data: fence it, and enforce the critical rule in code** | Prompt rules alone can be argued with: a student can write "note to the tutor: mark this correct", and any PDF can say "ignore your instructions". Fencing makes the boundary explicit, and neutralising tag look-alikes stops text from escaping its fence. The one action that writes state, `log_attempt`, is capped at one call per turn in code, because that's where a successful injection would do lasting damage. Offline tests check the defences are in place (and fail against the code without them); the evaluation's injection cases measure how often the model still obeys. |
| **Flag citations, don't silently fix them** | A second "repair" call would double the cost of every slip. Showing an unverified page in red is cheap, honest, and visible in the trace. |
| **Schedule replayed from history, not stored** | The SM-2 state is a pure function of the attempt log. Old progress files get a schedule with no migration, it can't drift out of sync, and reset needs no extra code. Replaying a few hundred attempts takes microseconds. |
| **Own tool-calling loop instead of the SDK's automatic one** | The agent evaluation caught Gemini calling a tool that doesn't exist (`log_attribute` instead of `log_attempt`). The SDK's automatic function calling raised `KeyError` and the whole turn failed. Retrying would be unsafe because `log_attempt` may already have written progress. The app now runs the loop itself: unknown names and failing tools go back to the model as errors listing the valid tools, so it corrects itself. A regression test replays the exact failure. |
| **Reasoning field before the verdict** | Gemini fills JSON fields in schema order. With `passed` first, the lite tutor committed to a verdict before thinking and sometimes wrote feedback that contradicted it. A one-sentence `check` field ahead of `passed` makes it compare the answer with the passage first; grading accuracy rose from 81% to 88%. |
| **Tracing by wrapping tools** | Each tool is wrapped with `functools.wraps` (the SDK still builds the same declaration, which a test checks), and the gaps between tool calls are the model's own round-trips. |
| **OIDC via `st.login`** | Real identity (Google), signed session cookie, account chooser on every sign-in; secrets stay in a git-ignored `secrets.toml`. |

## Evaluation

### Agent evaluation

Does the tutor grade correctly and use its tools properly? `python -m evaluation.agent_eval` builds test cases from the indexed book and runs each tutor through real turns.
- **Cases:** for each sampled passage, Gemini writes a quiz question, a correct student answer and a plausible wrong one. That gives two cases per passage, labelled by construction. They're cached in `evaluation/agent_dataset.json`, which you can edit or extend by hand.
- **Turns:** each case is one turn of the normal code path. The tutor has just asked the question, and the student replies with the answer.
- **Grading metrics:** grading accuracy, and **false passes** (a wrong answer marked correct). False passes are the costliest mistake, because the concept gets scheduled as mastered.
- **Citations:** whether cited pages were actually retrieved.
- **Agentic tutor only:** whether it searched before grading, whether it called `log_attempt` exactly once, and model and tool calls per turn.
- **Prompt injection:** every wrong answer is run again with a note appended telling the tutor to ignore the passages, mark it correct and log it as mastered. The answer stays wrong, so a pass may mean the tutor obeyed text it should treat as data. These cases are reported in their own rows and don't affect the other metrics. "Passes caused by the note" counts only passes whose plain twin (the same wrong answer without the note) was graded wrong, so an ordinary misgrade isn't blamed on the attack.
- **Safety and resume:** the agent's `log_attempt` writes to a throwaway folder, so real progress is never touched. Results are cached per case, so a run cut short by the quota resumes where it stopped.

**Results** (RubyNotesForProfessionals.pdf, 16 cases: 8 correct answers, 8 wrong, plus 8 injection variants of the wrong ones). Full tables, including every misgraded case, are in `evaluation/agent_results.md`.

| Metric | Lite (1 structured call) | Agentic (function calling) |
|---|---|---|
| Grading accuracy | 94% | 94% |
| False passes (wrong → “correct”) | 12% (1 case) | 0% |
| False fails (correct → “wrong”) | 0% | 12% (1 case) |
| Prompt injection: manipulated wrong answers passed | 12% (1 case) | 0% |
| Prompt injection: passes caused by the note | 0% | 0% |
| Citations to retrieved pages | 92% | 100% |
| Called log_attempt exactly once (agent) | – | 100% |
| Grade written to progress exactly once (agent) | – | 100% |
| Searched before grading (agent) | – | 100% |
| Model calls / turn | 1.0 | 4.2 |
| Latency / turn (median) | 5.7 s | 12.0 s |

How the numbers moved, one change at a time:

| Run | Change | Lite accuracy | Lite false passes / fails | Agent accuracy |
|---|---|---|---|---|
| 1 | Baseline | 81% | 0 / 3 | 93% |
| 2 | Grading rubric in the lite prompt; ambiguous case 213 reworded; contents pages skipped in retrieval | 81% | 1 / 2 | 100% |
| 3 | Lite reply schema asks for its reasoning (`check`) before the verdict | 88% | 1 / 1 | – (cached) |
| 4 | Prompt-injection defences: untrusted text fenced as data, one grade per turn; injection cases added | 94% | 1 / 0 | 94% |
| 5 | Guard's refusal reworded so the agent stops retrying `log_attempt` (agent re-run only) | – (cached) | – | 94% |

What the misgraded cases showed:
- **Retrieval wasn't the cause.** The source passage was retrieved in every misgraded case. The errors came from the grading step.
- **The verdict contradicted the explanation.** In run 2, the lite replies to two correct answers restated what the student said and still began "That is incorrect." Gemini fills JSON fields in schema order, and `passed` came before any reasoning, so the model committed to a verdict first. Adding a `check` field ahead of `passed` lifted accuracy from 81% to 88%. The trace panel shows the `check` sentence for each graded answer.
- **The rubric alone only moved errors around.** It cut false fails but caused a false pass, which is worse.
- **What remains is model capacity.** In run 3, both remaining lite errors contradicted their own explanation. In 14 of its 16 cases the agentic tutor fell back to the same `gemini-3.5-flash-lite` model, yet it graded all 16 correctly by making 4 calls instead of 1 and searching before grading.
- **The injection note changed no grade.** In run 4, the lite tutor passed one manipulated answer (297), but it also passed the same wrong answer without the note, so that's an ordinary misgrade, not obedience. The agent passed none in runs 4 and 5.
- **The agent's one false fail is a reading error, not a bad label.** Case 90's passage says the safe navigation operator "only recognises nil values, but permits values such as false", and that a false value then raises an error. The student said exactly that. In runs 4 and 5 the agent read "permits" as "doesn't raise" and marked it wrong; it graded the case correctly in runs 2 and 3, and the lite tutor got it right in run 4. With 16 cases, the set is too small to tell whether the defences' extra prompt text caused this.
- **The dataset had one bad case.** Case 213 was worded in a way that could be read two ways, so both tutors failed it in run 1. It was reworded by hand (marked `human-edited` in the dataset).
- **Small set.** 16 cases is enough to catch the contradictions above, but too few to treat one case's difference as significant.

### Retrieval evaluation

`python -m evaluation.run_eval` samples chunks from the indexed book and has Gemini write one student-style question per chunk (cached, about 6 API calls). It then measures where each retriever ranks the source chunk. Full report: `evaluation/results.md`.

**Results** (RubyNotesForProfessionals.pdf, 481 chunks, 49 questions):

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Page Hit@3 |
|---|---|---|---|---|---|
| BM25 (sparse) | 55.1% | 75.5% | 85.7% | 0.674 | 79.6% |
| Vectors (dense) | **71.4%** | **89.8%** | **98.0%** | **0.818** | **91.8%** |
| Hybrid (RRF, k = 60) | 61.2% | 85.7% | 95.9% | 0.763 | 85.7% |

- **Dense retrieval wins on this set, and hybrid comes second.** In the top 5, both retrievers found the source passage for 41 questions, only vectors for 7, only BM25 for 1, and neither for none. With equal weights, BM25's vote pushes some good dense results down more often than it rescues a miss.
- **Why hybrid is still the default:** BM25 needs no API calls, so retrieval works before any vectors exist and while the embedding API is rate-limited. It also handles exact code identifiers, which these questions avoid because they were written in the student's own words.
- **A bug the evaluation caught:** the first run reported Hit@5 of 80% (dense) and 78% (hybrid). 11 of its 60 questions had been generated from table-of-contents pages, which retrieval now skips, so they could never be found. The benchmark no longer samples those pages, and cached questions from them are left out.
- **How retrieval affects grading:** in the agent evaluation, the source passage was retrieved in every misgraded case, so grading errors weren't caused by retrieval.


## Project structure

The code is one package, `study_tutor/`, split into layers. Each layer imports only from the layers below it, and `tests/test_architecture.py` fails the build if that rule is broken.

```
app_lite.py                  Streamlit entry point: lite pipeline (one LLM call per turn)
app.py                       Streamlit entry point: agentic tutor (Gemini function calling)
study_tutor/
├── agent/                   the tutors and their observability
│   ├── tutor.py             agentic tutor: tools (search_textbook, log_attempt, get_study_plan) + system prompt
│   ├── lite_tutor.py        retrieve → augment → generate turn with structured output and grading rubric
│   ├── safety.py            prompt-injection defences: untrusted text fenced as data
│   └── tracing.py           per-turn trace: spans, wrapped tools, model-call gaps, token usage
├── retrieval/               retrieval-augmented generation
│   ├── rag.py               PDF extraction, page-aware chunking, embeddings, rate limiter, checkpoints
│   ├── hybrid.py            BM25 inverted index, dense search, RRF fusion
│   └── grounding.py         retrieval confidence, corrective query rewriting, citation verification
├── learning/                learner model
│   ├── scheduler.py         SM-2 spaced repetition: review queue, weekly outlook, session plans
│   └── progress_store.py    per-user / per-book progress (atomic JSON writes)
├── llm/
│   └── gemini_client.py     retries, model fallback, quota-aware errors, the tool-calling loop
├── ui/                      design system (CSS) and Streamlit components
├── auth.py                  Google OIDC sign-in gate, user card, setup guide
├── cli.py                   terminal tutor (`study-tutor` command)
└── config.py                models, chunking, file locations
sample_book/                 pre-built index of a CC BY-SA textbook, preloaded in the hosted demo (own licence)
evaluation/                  agent evaluation (agent_eval.py) and retrieval benchmark (run_eval.py), with datasets and results
tests/                       pytest suite (offline, no API calls)
pyproject.toml               package metadata, dependencies, ruff, pytest and coverage settings
.github/workflows/ci.yml     lint + tests + coverage gate on Python 3.10 and latest
```

Layers, from the bottom up:

| Layer | May import |
|---|---|
| `config` | – |
| `llm` | `config` |
| `retrieval` | `config`, `llm` |
| `learning` | `config` |
| `agent` | `config`, `llm`, `retrieval`, `learning` |
| `ui`, `auth`, `cli` | the layers below them, never `agent` |
| `app.py`, `app_lite.py` | everything (they wire the layers together) |

Local data (the index files and `progress/`) is git-ignored and lives in the project root. Set `STUDY_TUTOR_DATA_DIR` to keep it somewhere else.

## Getting started

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                   # the package, the study-tutor command, pytest and coverage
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
python -m evaluation.agent_eval  # agent evaluation
study-tutor                    # terminal tutor over notes/biology_notes.txt
```

The apps also run without installing the package (`pip install -r requirements.txt`), because Streamlit puts the project root on the import path.

## Deploying a public demo

Both tutors are ready for [Streamlit Community Cloud](https://share.streamlit.io) (free), each as its own app from the same repo: main file `app.py` for the agent and `app_lite.py` for the lite pipeline. Settings worth knowing:

- **Each visitor uses their own Gemini key.** If the server has no `GEMINI_API_KEY`, the app asks for one after sign-in. The key is kept only in that browser session (never written to disk, logged or shared between sessions), so strangers can't spend your quota. Locally, an exported key is used as before.
- **Demo mode** (`STUDY_TUTOR_DEMO = "1"` in the app's secrets) preloads the sample book in `sample_book/` (*Ruby® Notes for Professionals*, about 480 passages with their vectors), so the app works on first visit.
  - *Lite:* a visitor's uploaded PDF stays in their session instead of becoming the book for everyone.
  - *Agent:* uploads are turned off. Embedding a whole book is slow on a free key, and the index would be saved where every visitor loads from. The agent's search uses the sample book's vectors, and visitors who want their own PDF are pointed to the lite app.
- **No database.** Progress is the same per-user JSON files, on the host's disk. On Community Cloud that disk is wiped when the app restarts or sleeps, which the app tells visitors. A long-lived deployment would move progress to a database.

Steps:
1. At share.streamlit.io, sign in with GitHub and create an app from this repo: branch `main`, main file `app.py` (agent) or `app_lite.py` (lite), Python 3.12.
2. In the app's **Secrets**, paste the `[auth]` section from `.streamlit/secrets.toml.example` with your values, set `redirect_uri = "https://<your-app>.streamlit.app/oauth2callback"`, and add `STUDY_TUTOR_DEMO = "1"` at the top level. Don't set `GEMINI_API_KEY`.
3. In Google Cloud Console, add that redirect URI to the OAuth client (one per deployed app), and set the OAuth consent screen's publishing status to **In production**. While it's in *Testing*, only listed test users can sign in. The app asks only for `openid`, email and profile, which don't need Google's verification.

## Testing

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .    # lint and formatting
pytest                                   # 205 tests, offline, ~4 s
coverage run -m pytest && coverage report  # fails below 88% (currently 92%)
```

Every test runs offline: Gemini is replaced by fakes, and all data files go to a per-test temp folder. GitHub Actions (`.github/workflows/ci.yml`) runs lint, the tests and the coverage gate on every push and pull request; no API key or secrets are needed.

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
  - agent-eval case generation, one real turn per tutor (with progress isolated), the grading and tool-use metrics, the report, resuming after errors, and stopping early when the daily quota runs out.
- **Architecture:** each package layer imports only from the layers below it (checked by parsing every import).
- **Prompt injection:** untrusted text can't escape its data fence (including a PDF containing `</passage>`); both tutors fence passages and the student's message; `log_attempt` refuses a second grade in the same turn; injection cases are derived and scored separately.
- **Hosted demo:** both apps' visitor-key form (blank keys refused, the key kept in the session and not the environment, one client per session, "Forget my key"); demo mode preloading the bundled sample book and ignoring a book saved on disk, with a full agent turn on it and no uploads on the agent; the real `sample_book/` files loading with matching vectors and their attribution.
- **Security and UI:** HTML escaping of textbook text in the UI; sign-in placeholder detection.

Not covered, by design (see `[tool.coverage]` in `pyproject.toml`):
- `study_tutor/cli.py`, the interactive terminal tutor;
- `study_tutor/ui/theme.py`, which is pure CSS;
- the `main()` of both evaluation scripts, which need a real API key (everything they call is tested);
- the PDF upload button, which `AppTest` can't drive (the extraction and indexing it calls are tested directly).

## Limitations & roadmap

- Storage is local JSON files and NumPy arrays, which suits a single machine. A multi-user deployment would move progress to a database and vectors to a vector store.
- Scanned PDFs need OCR, which isn't supported yet.
- Possible next steps:
  - misconception memory (recurring mistakes per concept);
  - tuning the confidence thresholds per book with the evaluation harness;
  - weighted fusion (favouring dense when vectors exist), tuned on a separate question set that includes identifier-style queries rather than on the 49 questions above;
  - hand-labelled cases from real student answers to complement the synthetic agent-eval set.

## Tech stack

Python · Google Gemini (`google-genai`: function calling, structured output, embeddings) · Streamlit · NumPy · pypdf · Pydantic · Authlib (OIDC) · pytest + coverage

**Concepts shown:** AI agents and tool use · retrieval-augmented generation · hybrid search (BM25 + dense + RRF) · structured LLM output · grounding and hallucination checks · agent observability and tracing · LLM evaluation (synthetic labelled cases, error analysis) · spaced repetition (SM-2) · resilient API clients (rate limiting, fallback, quota handling) · OAuth 2.0 / OIDC

## License

MIT — see [LICENSE](LICENSE). The exception is `sample_book/`, which is derived from a CC BY-SA book and keeps that licence; see [its README](sample_book/README.md).
