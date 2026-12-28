# Testing

Run `python -m pytest` after installing `requirements-dev.txt`.

## Last results (2026-12-28, Windows 10, Python 3.10.0)
| Check | Result |
|---|---|
| Test suite in a fresh clone and new virtual environment | 189 passed, 0 failed |
| `pip check` | no broken requirements |
| Every page in Microsoft Edge (headless), REAL sample, with Ollama | no exceptions or browser errors |
| A model-read question and a model-written explanation in Edge | succeeded (50 s and 67 s) |
| Same browser run with Ollama unreachable | no exceptions or browser errors |
| Agent workflow, PDF/Excel/CSV downloads, Excel upload in Edge | succeeded |
| 32 known-answer questions with `qwen3.5:4b` | see [LLM_EVALUATION.md](LLM_EVALUATION.md) |

The automated test suite itself runs no language model; `scripts/evaluate_llm.py` does.

## Known-answer testing
Synthetic totals follow from how the file is built (105,000 revenue; Gamma 50,000; West
10,500; June 2024 doubled), and tests state those numbers directly. Real-sample answers
are compared with separate pandas calculations.

## Not tested
Other language models or graphics cards, Streamlit Community Cloud, macOS, Linux, mobile
layouts, concurrent users, files near the size limits, and how exports look in desktop
readers.
