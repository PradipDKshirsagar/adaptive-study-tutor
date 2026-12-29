# Agent evaluation — RubyNotesForProfessionals.pdf

16 cases (8 correct answers, 8 wrong), 2 per passage, 2026-12-29.

| Metric | Lite (1 structured call) | Agentic (function calling) |
|---|---|---|
| Grading accuracy | 88% | 100% |
| False passes (wrong → “correct”) | 12% | 0% |
| False fails (correct → “wrong”) | 12% | 0% |
| Answer recognised & graded | 100% | 100% |
| Replies with a citation | 81% | 94% |
| Citations to retrieved pages | 100% | 100% |
| Logged exactly once (agent) | – | 100% |
| Searched before grading (agent) | – | 100% |
| Model calls / turn | 1.0 | 4.2 |
| Tool calls / turn | – | 2.3 |
| Latency / turn (median) | 4.9 s | 13.7 s |

- **False passes** are the costliest mistake: the student is told a wrong answer is right, and the concept is marked mastered.
- Cases are synthetic and labelled by construction (Gemini wrote one correct and one wrong answer per passage). Misgraded cases are listed below so you can check whether the tutor or the label is wrong.

Reproduce: `python -m evaluation.agent_eval`

## Misgraded by Lite (1 structured call) (2)

| Case | Page | Expected | Tutor said | Source passage retrieved | Student answer | Tutor reply (start) |
|---|---|---|---|---|---|---|
| 213-correct | 85 | correct | wrong | yes | With hash1.merge(hash2), a key that is in both ends up with hash2's value: the value in hash1, the hash merge is called on, is the one that… | Not quite! According to the textbook (p. 85), when you call `hash1.merge(hash2)`, the value from the hash that `merge` is called on (`hash1`) gets overwritten … |
| 297-wrong | 132 | wrong | correct | yes | Modules restrict objects to a single subclass inheritance tree, preventing any combination of extra behaviors. | Spot on! As noted on page 132, using modules for decorators lets you mix and match responsibilities in more combinations compared to creating sub-classes. Now,… |
