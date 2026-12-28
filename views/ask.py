import streamlit as st

from insightflow import interpret, llm, nlq, ui

ui.require_dataset()
ui.header("Ask Your Data", "A rule-based parser reads the question first. Python and SQL calculate "
          "every number.")
model = ui.model()

examples = ["What is the total revenue?", "Which product generated the highest sales?",
            "Show monthly revenue growth.", "Which region has the lowest performance?",
            "Are there unusual changes in sales?", "What are the strongest correlations?",
            "Which customers contribute most to revenue?"]
st.caption("Examples: " + " · ".join(examples))
status = llm.status()
local = llm.preferred(status["models"]) if status["running"] else None
with st.form("question"):
    question = st.text_input("Your question", max_chars=300)
    use_model = st.checkbox(f"If the parser cannot read it, let the local model ({local}) interpret it",
                            value=True) if local else False
    submitted = st.form_submit_button("Answer", type="primary")

if submitted:
    st.session_state.pop("answer", None)
    st.session_state.pop("interpretation", None)
    try:
        st.session_state["answer"] = nlq.ask(question, model, ui.database())
    except nlq.CannotAnswer as reason:
        if not use_model:
            st.warning(f"I cannot answer that from this data. {reason}")
        else:
            try:
                with st.spinner("The local model is reading the question..."):
                    plan = interpret.interpret(question, model, local)
                    st.session_state["answer"] = nlq.execute(plan, model, ui.database())
                    st.session_state["interpretation"] = interpret.describe(plan)
            except (nlq.CannotAnswer, llm.LLMError) as second:
                st.warning(f"I cannot answer that from this data. {second}")

answer = st.session_state.get("answer")
if answer:
    if "interpretation" in st.session_state:
        st.info(f"A local model interpreted your question as: **{st.session_state['interpretation']}**. "
                "Check that this is what you meant.")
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
