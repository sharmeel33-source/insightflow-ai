import pandas as pd
import streamlit as st

from insightflow import ingestion, ui

ui.header("InsightFlow AI", "Upload a CSV or Excel file and get checked, explained analysis.")
st.markdown("Every number comes from deterministic Python and SQL. A language model is optional "
            "(local or online, chosen in the sidebar): it helps read questions and reword "
            "calculated findings.")

left, right = st.columns(2)
with left:
    st.subheader("Upload a dataset")
    upload = st.file_uploader("CSV or .xlsx, up to 25 MB", type=["csv", "xlsx"])
    if upload is not None:
        content = upload.getvalue()
        try:
            sheets = ingestion.sheet_names(upload.name, content)
            sheet = st.selectbox("Sheet", sheets) if len(sheets) > 1 else None
            if st.button("Load file", type="primary"):
                ui.set_dataset(upload.name, content, "UPLOADED", sheet)
                st.rerun()
        except ingestion.IngestionError as error:
            st.error(str(error))
with right:
    st.subheader("Or try a sample")
    choice = st.selectbox("Sample dataset", list(ui.SAMPLES))
    if st.button("Load sample"):
        ui.load_sample(choice)
        st.rerun()
    st.caption("REAL = recorded transactions from a public repository. SYNTHETIC = generated "
               "for this project with values fixed by construction.")

if "dataset" in st.session_state:
    dataset = st.session_state["dataset"]
    st.success(f"Loaded {dataset['label']} data: {dataset['name']}")
    st.dataframe(ui.current_frame().head(10), hide_index=True)

st.subheader("Getting started")
st.markdown("1. Load a file. 2. Check **Data Explorer** and **Data Cleaning**. "
            "3. See **Automated Analytics** or **Ask Your Data**. "
            "4. Run the **AI Agent Workflow**, then download the **Executive Report**.")
if st.session_state.get("history"):
    st.subheader("Loaded in this session")
    st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True)
st.caption("Data stays in memory for this session and is not written to disk by the app.")
