# Testing

Run `python -m pytest` after installing `requirements-dev.txt`.

## Last results (2026-12-29)
| Check | Result |
|---|---|
| Test suite in a fresh clone and new virtual environment, Windows 10, Python 3.10.0 | 251 passed, 0 failed |
| The same on Linux (Ubuntu), Python 3.12.3 | 251 passed, 0 failed |
| Two visitors at once in Edge, different files: screens, reports, AI prompts (stand-in), logs, disk | neither saw the other's data |
| Loading states in screenshots, and tapping each agent with touch emulation | checked |
| `pip check` | no broken requirements |
| Every page in Microsoft Edge (headless) | 1366x850 and 390x844: no exceptions or browser errors, no sideways overflow |
| Automated check of each page: light backgrounds, text contrast under 4.5 to 1 | none found. The check reads CSS colours only (not chart canvases or the dot field); it flags slider value labels, which were checked by eye |
| Local question and explanation in Edge, real model | succeeded |
| Online question in Edge after the redesign | against a stand-in, to save the daily allowance |
| Upload, apply a cleaning step, report and CSV downloads in Edge | succeeded |
| 32 + 12 known-answer questions, local and online | see [LLM_COMPARISON.md](LLM_COMPARISON.md) |

The live app on Streamlit Community Cloud was also checked by hand, including an online AI
question and the PDF download. Every navigation button, AI mode and Settings was clicked at its
top, middle and bottom, at desktop and phone sizes.

The automated tests use stand-ins for both models and block the real online service.

## Known-answer testing
Synthetic totals follow from how the file is built (105,000 revenue; Gamma 50,000; West
10,500; June 2024 doubled), and tests state those numbers directly. Real-sample answers
are compared with separate pandas calculations.

## Not tested
Other language models or graphics cards, macOS, real phones, concurrent users, files near the size limits, and how exports look in desktop
readers.
