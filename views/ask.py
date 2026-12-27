import streamlit as st

from insightflow import nlq, ui

ui.require_dataset()
ui.header("Ask Your Data", "A rule-based question parser. No language model is involved here.")
model = ui.model()

examples = ["What is the total revenue?", "Which product generated the highest sales?",
            "Show monthly revenue growth.", "Which region has the lowest performance?",
            "Are there unusual changes in sales?", "What are the strongest correlations?",
            "Which customers contribute most to revenue?"]
st.caption("Examples: " + " · ".join(examples))
with st.form("question"):
    question = st.text_input("Your question", max_chars=300)
    submitted = st.form_submit_button("Answer", type="primary")

if submitted:
    try:
        st.session_state["answer"] = nlq.ask(question, model, ui.database())
    except nlq.CannotAnswer as reason:
        st.session_state.pop("answer", None)
        st.warning(f"I cannot answer that from this data. {reason}")

answer = st.session_state.get("answer")
if answer:
    if answer.verified:
        st.success(answer.text)
        st.caption("✓ Verified: the result matches an independent recalculation."
                   if answer.sql else "Calculated directly in Python.")
    else:
        st.error("The two calculations disagree, so no answer is given. Please report this.")
        st.stop()
    table = answer.table
    if answer.chart == "bar" and len(table) > 1:
        ui.bar(table, answer.plan.dimension, "value", answer.calculation)
    elif answer.chart in ("line", "anomaly"):
        ui.line(table, answer.calculation)
    st.dataframe(table, hide_index=True)
    with st.expander("How this was calculated"):
        st.write(answer.calculation)
        if answer.sql:
            st.code(answer.sql, language="sql")
            if answer.plan.filters:
                st.write("Filter values passed as parameters:",
                         [str(v) for _, _, v in answer.plan.filters])
