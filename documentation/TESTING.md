# Testing

Run `python -m pytest` after installing `requirements-dev.txt`.

## Last results (2026-12-28, Windows 10, Python 3.10.0)
| Check | Result |
|---|---|
| Test suite in a fresh clone and new virtual environment | TESTS_PLACEHOLDER |
| `pip check` | no broken requirements |
| Every page in Microsoft Edge (headless) | no exceptions or browser errors |
| Local and online questions and explanations in Edge | succeeded |
| 32 + 12 known-answer questions, local and online | see [LLM_COMPARISON.md](LLM_COMPARISON.md) |

The automated tests use stand-ins for both models and block the real online service.

## Known-answer testing
Synthetic totals follow from how the file is built (105,000 revenue; Gamma 50,000; West
10,500; June 2024 doubled), and tests state those numbers directly. Real-sample answers
are compared with separate pandas calculations.

## Not tested
Other language models or graphics cards, Streamlit Community Cloud, macOS, Linux, mobile
layouts, concurrent users, files near the size limits, and how exports look in desktop
readers.
