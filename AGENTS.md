# Project coding instructions

- Use Python 3 and keep reusable code in `src/`; keep `main.py` as a small entry point.
- Do not implement contextual targeting or scoring logic until that step is explicitly requested.
- Use clear names, focused functions, and beginner-friendly docstrings where they clarify intent.
- Handle expected errors explicitly and use Python's `logging` module for application diagnostics.
- Never commit API keys, credentials, or other secrets. Load secrets from environment variables when needed.
- Keep data inputs in `data/` and generated artifacts in `outputs/`; do not fabricate data or results.
- Add pytest unit tests for important behavior and keep tests deterministic.
- Update `requirements.txt` when dependencies change.
- Prefer small, reviewable changes and inspect existing code before editing it.
