# Deployment

Nothing has been deployed; these steps have **not been run**.

## Mode A: local, with optional LLM
README quick start, then `LLM_INTEGRATION.md`.

## Mode B: public demo, no LLM
1. Push this folder to GitHub.
2. https://share.streamlit.io → Create app → branch `main`, file `app.py`, Python 3.10.
3. No secrets needed. Ollama will not be present, so the app reports non-LLM mode.

The real sample is about 7 MB and is committed. Free hosting has limited memory; a large
upload may fail there even though it is within the local limit. Keep the CC BY credit.

`app.py` as the main file shows Streamlit's white page for a moment while loading. Running
`serve.py` avoids that. It has been tested on this computer only, not on Streamlit Community Cloud.
