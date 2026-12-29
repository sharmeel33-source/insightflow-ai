import streamlit as st

from insightflow import cloud, ingestion, llm, ui

ui.header("Settings", "AI modes, model status and privacy. Choose the mode in the top bar.")
st.subheader("Local (Ollama)")
st.caption("Only when you run the app on your own computer. The hosted copy cannot use it, so it is "
           "not offered in the top bar there.")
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
st.subheader("Online (Cloudflare)")
if cloud.credentials():
    today = cloud.usage_today()
    st.success(f"A token is set. Model: {cloud.MODEL}.")
    st.caption(f"Used today (UTC) by this app: {today['calls']} of {today['call_limit']} requests, "
               f"about {today['neurons']:,.0f} of {today['neuron_limit']:,} neurons. Each visit is "
               f"limited to {cloud.VISITOR_CALLS} requests. Sample answers are cached.")
else:
    st.info("No token is set. Put CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in "
            "`.streamlit/secrets.toml` (see `secrets.toml.example`).")
st.subheader("Privacy")
st.markdown(f"""
- The app holds your data in memory for this browser session and does not write it to disk.
- Local mode only connects to this computer ({llm.DEFAULT_HOST}).
- Online mode sends your question, column names and counts, and calculated findings (which
  include names of top groups) to Cloudflare. Rows are never sent. AI is only used on an
  uploaded file after you tick the consent box.
- On a hosted deployment your upload travels to that host. Do not upload confidential data there.
- Upload limits: {ingestion.MAX_BYTES // 1024 // 1024} MB, {ingestion.MAX_ROWS:,} rows,
  {ingestion.MAX_COLUMNS} columns. Macro-enabled workbooks are refused.
""")
