# Day 11 Lab: LLM Ticket Classifier vs. ML Baseline

Compares Zero-Shot and Dynamic Few-Shot Groq (`qwen/qwen3.8-27b`) classifiers against the Day 10 `TF-IDF + LogisticRegression` baseline on the 200 held-out tickets in `data/grouped_test_ticket_ids.json`.

## Setup & Run
1. `uv sync`
2. Add `GROQ_API_KEY=...` to `.env`
3. Run tests: `uv run python -m pytest -v`
4. Run evaluation: `uv run python evaluate.py` (use `--fresh` to bypass `lab_cache.json`)

The evaluation requires `data/tickets_labelled.csv` with columns `ticket_id`, `title`, `description`, `priority`, and `channel`.