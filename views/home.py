import html

import pandas as pd
import streamlit as st

from insightflow import analytics, ingestion, ui
from insightflow.formatting import money, number

st.html("<h1 class='hero'>Ask your <span>data</span></h1>")
loaded = "dataset" in st.session_state
about = ("Upload a CSV or Excel file and get checked, explained analysis. Every number comes "
         "from deterministic Python and SQL. A language model is optional: it helps read "
         "questions and reword calculated findings.")

with st.container(key="askbox"):
    with st.form("home_question", enter_to_submit=True):
        question = st.text_input("Ask your data", max_chars=300, label_visibility="collapsed",
                                 placeholder="What is the total revenue?")
        asked = st.form_submit_button("Ask", type="primary")
st.caption(about)
if asked and question.strip():
    if loaded:
        st.session_state["pending_question"] = question
        st.switch_page("views/ask.py")
    st.warning("Load a file or a sample below first, then ask again.")


def pairs(rows: list) -> str:
    return "<dl class='facts'>" + "".join(
        f"<div><dt>{html.escape(str(a))}</dt><dd>{html.escape(str(b))}</dd></div>" for a, b in rows
    ) + "</dl>"


def loaders() -> None:
    left, right = st.columns([7, 5])
    with left, st.container(key="panel_upload"):
        st.subheader("Upload a dataset")
        upload = st.file_uploader("CSV or .xlsx, up to 10 MB", type=["csv", "xlsx"])
        if upload is not None:
            content = upload.getvalue()
            try:
                sheets = ingestion.sheet_names(upload.name, content)
                sheet = st.selectbox("Sheet", sheets) if len(sheets) > 1 else None
                if st.button("Load file", type="primary"):
                    with st.spinner("Reading your file..."):
                        ui.set_dataset(upload.name, content, "UPLOADED", sheet)
                    st.rerun()
            except ingestion.IngestionError as error:
                st.error(str(error))
        st.caption("Data stays in memory for this session and is not written to disk by the app.")
    with right, st.container(key="panel_samples"):
        st.subheader("Or try a sample")
        choice = st.selectbox("Sample dataset", list(ui.SAMPLES))
        if ui.SAMPLES[choice] == ui.REAL_SAMPLE:
            st.caption(ui.REAL_NOTE)
        if st.button("Load sample"):
            with st.spinner("Loading the sample..."):
                ui.load_sample(choice)
            st.rerun()
        st.caption("REAL = recorded transactions from a public repository. SYNTHETIC = generated "
                   "for this project with values fixed by construction.")


if not loaded:
    loaders()
    st.subheader("Getting started")
    st.markdown("Load a file. Check **Explore** and **Clean**. See **Analyse** or **Ask**. "
                "Run **Check**, then download the **Report**.")
else:
    dataset = st.session_state["dataset"]
    frame = ui.current_frame()
    model = ui.model()
    st.success(f"Loaded {dataset['label']} data: {dataset['name']}")
    if dataset["label"] == "REAL":
        st.caption(ui.REAL_NOTE)
        st.caption(ui.CREDIT)

    narrow, wide = st.columns([3, 9])
    with narrow, st.container(key="panel_facts"):
        st.subheader("Dataset")
        st.html(pairs([("Label", dataset["label"]), ("Rows", f"{len(frame):,}"),
                       ("Columns", frame.shape[1]), ("Date column", model.date or "none"),
                       ("Main measure", model.primary or "none"),
                       ("Cleaning steps", len(dataset["operations"]))]))
    with wide, st.container(key="panel_rows"):
        st.subheader("First rows")
        st.dataframe(frame.head(10), hide_index=True, height=250)

    dimensions = analytics.default_dimensions(model) if model.primary else []
    if model.primary:
        wide, narrow = st.columns([8, 4])
        with wide:
            if model.date:
                table = analytics.trend(model, model.primary, analytics.default_frequency(
                    model.frame[model.date].dropna()))
                ui.line(table, ui.titled(f"{model.primary} per period", model.unit(model.primary)), height=330)
            else:
                st.dataframe(analytics.describe(model), hide_index=True)
        with narrow:
            if dimensions:
                top = analytics.group_by(model, dimensions[0], model.primary)
                ui.bar(top, dimensions[0], "value", ui.titled(f"{model.primary} by {dimensions[0]}",
                                                              model.unit(model.primary)), limit=8)

    first, second, third = st.columns([5, 3, 4])
    with first, st.container(key="panel_types"):
        st.subheader("Columns")
        st.dataframe(pd.DataFrame({"column": list(model.types), "type": list(model.types.values())}),
                     hide_index=True, height=220)
    with second, st.container(key="panel_kpi"):
        st.subheader("Totals")
        st.html(pairs([(k["name"], money(k["value"], model.unit(k["column"])))
                       for k in analytics.kpis(model)[:6]]))
    with third, st.container(key="panel_history"):
        st.subheader("Loaded in this session")
        st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True)

    with st.expander("Load another file or sample"):
        loaders()
