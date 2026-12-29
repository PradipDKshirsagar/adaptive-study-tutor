# Agent evaluation — RubyNotesForProfessionals.pdf

16 cases (8 correct answers, 8 wrong), 2 per passage, 2026-12-29.

| Metric | Lite (1 structured call) | Agentic (function calling) |
|---|---|---|
| Grading accuracy | 81% | 93% |
| False passes (wrong → “correct”) | 0% | 0% |
| False fails (correct → “wrong”) | 38% | 12% |
| Answer recognised & graded | 100% | 100% |
| Replies with a citation | 88% | 93% |
| Citations to retrieved pages | 93% | 100% |
| Logged exactly once (agent) | – | 100% |
| Searched before grading (agent) | – | 100% |
| Model calls / turn | 1.0 | 4.2 |
| Tool calls / turn | – | 2.2 |
| Latency / turn | 6.6 s | 12.3 s |

API errors (excluded from rates): Agentic (function calling): 1.

- **False passes** are the costliest mistake: the student is told a wrong answer is right, and the concept is marked mastered.
- Cases are synthetic and labelled by construction (Gemini wrote one correct and one wrong answer per passage). Misgraded cases are listed below so you can check whether the tutor or the label is wrong.

Reproduce: `python -m evaluation.agent_eval`

## Misgraded by Lite (1 structured call) (3)

| Case | Page | Expected | Tutor said | Student answer |
|---|---|---|---|---|
| 90-correct | 20 | correct | wrong | The safe navigation operator only treats nil as empty and will raise an error if it encounters a false value. |
| 213-correct | 85 | correct | wrong | The values from the hash being merged into are overwritten by the values from the hash passed as the argument. |
| 363-correct | 167 | correct | wrong | No, extending or including a module does not extend the singleton class. |

## Misgraded by Agentic (function calling) (1)

| Case | Page | Expected | Tutor said | Student answer |
|---|---|---|---|---|
| 213-correct | 85 | correct | wrong | The values from the hash being merged into are overwritten by the values from the hash passed as the argument. |
