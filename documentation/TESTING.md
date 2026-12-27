# Testing

Run `python -m pytest` after installing `requirements-dev.txt`.

## Last results (2026-12-28, Windows 10, Python 3.10.0)
| Check | Result |
|---|---|
| Test suite in a fresh clone and new virtual environment | 100 passed, 0 failed |
| `pip check` | no broken requirements |
| App launched from that clone | health 200 |
| All ten pages in Microsoft Edge (headless) with the REAL sample | no exceptions or browser errors |
| Questions, agent workflow, PDF/Excel/CSV downloads, Excel upload in Edge | succeeded |

## Known-answer testing
Synthetic totals follow from how the file is built (105,000 revenue; Gamma 50,000; West
10,500; June 2024 doubled), and tests state those numbers directly. Real-sample answers
are compared with separate pandas calculations.

## Not tested
**Any real LLM** (stub server only), Streamlit Community Cloud, macOS, Linux, mobile
layouts, concurrent users, files near the size limits, and how exports look in desktop
readers.
