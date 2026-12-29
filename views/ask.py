import streamlit as st

from insightflow import cloud, interpret, llm, nlq, ui

ui.require_dataset()
ui.header("Ask Your Data", "A rule-based parser reads the question first. Python and SQL calculate "
          "every number.")
model = ui.model()

examples = ["What is the total revenue?", "Which product generated the highest sales?",
            "Show monthly revenue growth.", "Which region has the lowest performance?",
            "Are there unusual changes in sales?", "What are the strongest correlations?",
            "Which customers contribute most to revenue?"]
st.caption("Examples: " + " · ".join(examples))
kind, name = ui.active_ai()
allowed = kind != "none" and ui.ai_consent(kind)
if kind == "online":
    st.caption("Online mode: only your question and column names and counts are sent to "
               "Cloudflare, never rows. Numbers are still calculated here.")
pending = st.session_state.pop("pending_question", None)
if pending:  # asked from the home page
    st.session_state["question_box"] = pending
with st.form("question"):
    question = st.text_input("Your question", max_chars=300, key="question_box")
    submitted = st.form_submit_button("Answer", type="primary")

if submitted or pending:
    st.session_state.pop("answer", None)
    st.session_state.pop("interpretation", None)
    try:
        st.session_state["answer"] = nlq.ask(question, model, ui.database())
    except nlq.CannotAnswer as reason:
        if not allowed:
            st.warning(f"I cannot answer that from this data. {reason}")
            if kind != "none":
                st.info("Tick the box above to let AI try to read the question.")
        else:
            try:
                with st.spinner(f"The {kind} model is reading the question..."):
                    plan = interpret.interpret(question, model, ui.ai_backend(kind, name),
                                               private=kind == "online")
                    st.session_state["answer"] = nlq.execute(plan, model, ui.database())
                    st.session_state["interpretation"] = (kind, interpret.describe(plan))
            except cloud.Unavailable as failure:
                ui.switch_ai_off(f"Online AI could not be used: {failure}")
            except (nlq.CannotAnswer, llm.LLMError) as second:
                st.warning(f"I cannot answer that from this data. {second}")

answer = st.session_state.get("answer")
if answer:
    if "interpretation" in st.session_state:
        source, meaning = st.session_state["interpretation"]
        st.info(f"The {source} model interpreted your question as: **{meaning}**. "
                "Check that this is what you meant.")
    if answer.verified:
        st.success(answer.text)
        st.html("<span class='tag ok'>Verified</span> The result matches an independent recalculation."
                if answer.sql else "<span class='tag'>Python</span> Calculated directly in Python.")
    else:
        st.error("The two calculations disagree, so no answer is given. Please report this.")
        ui.stop()
    table = answer.table
    plan = answer.plan
    unit = model.unit(plan.measure)
    words = {"sum": "Total", "avg": "Average", "median": "Median", "max": "Maximum", "min": "Minimum"}
    name = (f"{words[plan.agg]} {plan.measure}" if plan.intent not in ("count", "correlation")
            else "Count")
    if answer.chart == "bar" and len(table) > 1:
        ui.bar(table, plan.dimension, "value", ui.titled(f"{name} by {plan.dimension}", unit))
    elif answer.chart in ("line", "anomaly"):
        ui.line(table, ui.titled(f"{name} per period", unit))
    ui.results(table, name, unit)
    with st.expander("How this was calculated"):
        st.write(answer.calculation)
        if answer.sql:
            st.code(answer.sql, language="sql")
            if answer.plan.filters:
                st.write("Filter values passed as parameters:",
                         [str(v) for _, _, v in answer.plan.filters])
