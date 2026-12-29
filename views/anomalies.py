import streamlit as st

from insightflow import analytics, anomaly, ui

ui.require_dataset()
ui.header("Anomaly Detection", "Records and periods that stand out, with the method used.")
model = ui.model()
st.info(anomaly.CAVEAT)
if not model.measures:
    st.warning("No numeric columns to examine.")
    ui.stop()
measures = list(model.measures)

periods, records, multivariate = st.tabs(["Unusual periods", "Unusual records", "Isolation Forest"])
with periods:
    if not model.date:
        st.info("This needs a date column.")
    else:
        left, right = st.columns(2)
        measure = left.selectbox("Measure", measures, index=measures.index(model.primary))
        options = list(analytics.FREQUENCIES)
        frequency = right.selectbox("Period", options, index=options.index(
            analytics.default_frequency(model.frame[model.date].dropna())))
        try:
            table = anomaly.periods(model, measure, frequency)
        except ValueError as reason:
            st.warning(str(reason))
        else:
            ui.line(table, ui.titled(f"{measure} with unusual periods marked", model.unit(measure)))
            st.write(f"**{int(table['anomaly'].sum())} flagged** of {len(table)} complete periods.")
            ui.results(table[table["anomaly"]][["period", "value", "expected", "score"]],
                       measure, model.unit(measure))
            st.caption("Method: difference from a 7-period centred rolling median, scored with a "
                       "modified z-score above 3.5 and at least 10% away from typical.")
with records:
    left, right = st.columns(2)
    column = left.selectbox("Column", measures, index=measures.index(model.primary), key="rec")
    method = right.selectbox("Method", ["IQR", "Z-score", "Modified z-score"])
    found = anomaly.records(model, column, method)
    st.write(f"**{len(found):,} rows flagged** ({len(found) / len(model.frame):.1%}); showing up to 200.")
    st.dataframe(found.head(200), hide_index=True)
with multivariate:
    share = st.slider("Share of rows to flag (a setting, not a finding)", 0.005, 0.10, 0.01, 0.005)
    if st.button("Run Isolation Forest"):
        try:
            found = anomaly.isolation_forest(model, share)
        except ValueError as reason:
            st.warning(str(reason))
        else:
            st.write(f"**{len(found):,} rows** with unusual combinations; showing up to 200.")
            st.dataframe(found.head(200), hide_index=True)
