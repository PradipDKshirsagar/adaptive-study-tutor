"""The tutors and their observability.

tutor        agentic tutor: Gemini function calling with search_textbook / log_attempt / get_study_plan
lite_tutor   retrieve -> augment -> generate pipeline with one structured LLM call per turn
safety       prompt-injection defences: untrusted text fenced as data, never as instructions
tracing      per-turn trace: model round-trips, tool calls, retrievals, fallbacks, latency, tokens
"""
