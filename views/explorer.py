import streamlit as st

from insightflow import profiling, semantic, ui

frame = ui.require_dataset()
ui.header("Data Explorer", "Preview, column types, filters and data quality.")


@st.cache_data(show_spinner="Profiling...", max_entries=50)
def profile(version: str, _frame):
    return profiling.profile(_frame)


report = profile(st.session_state["dataset"]["version"], frame)
model = ui.model()
columns = st.columns(4)
columns[0].metric("Rows", f"{report['rows']:,}")
columns[1].metric("Columns", report["columns"])
columns[2].metric("Quality score", f"{report['score']} / 100")
columns[3].metric("Issues listed", len(report["findings"]))

preview, information, quality = st.tabs(["Preview and filter", "Columns", "Quality"])
with preview:
    chosen = st.selectbox("Filter column", ["(none)", *semantic.chartable(model)])
    view = frame
    if chosen != "(none)":
        values = st.multiselect("Values", sorted(model.frame[chosen].dropna().astype(str).unique()))
        if values:
            view = frame[model.frame[chosen].astype("string").isin(values).fillna(False)]
    st.write(f"{len(view):,} matching rows; showing up to 200.")
    st.dataframe(view.head(200), hide_index=True)
with information:
    st.dataframe(report["column_table"], hide_index=True)
    for note in model.notes:
        st.info(note)
with quality:
    st.write("**Score** = 40% completeness + 20% uniqueness + 25% validity + 15% consistency")
    st.dataframe({"component": list(report["components"]),
                  "score %": [round(100 * v, 2) for v in report["components"].values()],
                  "weight %": [100 * profiling.QUALITY_WEIGHTS[k] for k in report["components"]]},
                 hide_index=True)
    st.dataframe(report["findings"], hide_index=True)
    st.caption("The score summarises these four checks only. It does not say the data is correct.")
