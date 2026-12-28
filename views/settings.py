import streamlit as st

from insightflow import ingestion, llm, ui

ui.header("Settings", "Local model status and privacy.")
status = llm.status()
if status["running"]:
    st.success(f"Ollama is running. Models: {', '.join(status['models']) or 'none installed'}.")
    if status["models"]:
        st.caption("Used on the Ask Your Data page (when the parser cannot read a question) and, "
                   "optionally, on the AI Agent Workflow page.")
else:
    st.info("Ollama was not detected, so the app is in non-LLM mode. All analytics work.")
st.subheader("Setting up the optional local model")
st.markdown("1. Install Ollama from https://ollama.com/download\n"
            "2. Run `ollama pull qwen3.5:4b` (about 3.4 GB)\n"
            "3. Reload this page.")
st.subheader("Local processing and privacy")
st.markdown(f"""
- The app holds your data in memory for this browser session and does not write it to disk.
- The only model connection allowed is a loopback address ({llm.DEFAULT_HOST}).
- On a hosted deployment your upload travels to that host. Do not upload confidential data there.
- Upload limits: {ingestion.MAX_BYTES // 1024 // 1024} MB, {ingestion.MAX_ROWS:,} rows,
  {ingestion.MAX_COLUMNS} columns. Macro-enabled workbooks are refused.
""")
