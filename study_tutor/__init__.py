"""Adaptive Study Tutor: a grounded, self-evaluating AI tutoring agent over a PDF textbook.

Layers (each depends only on the ones below it):

    ui/         Streamlit design system and components
    agent/      the two tutors (agentic function calling, lite pipeline) and per-turn tracing
    learning/   SM-2 spaced-repetition scheduler and per-user progress storage
    retrieval/  PDF chunking, embeddings, hybrid BM25 + dense search, grounding checks
    llm/        Gemini client: retries, model fallback, the tool-calling loop
    config.py   models, chunking and file locations
"""

__version__ = "1.0.0"
