import streamlit as st

from insightflow import agents, reporting, ui

frame = ui.require_dataset()
ui.header("Executive Reports", "Built only from statements the Critic approved.")
run = st.session_state.get("run")
if run is None:
    if st.button("Run the analysis and build the report", type="primary"):
        with st.spinner("Running agents..."):
            st.session_state["run"] = agents.run_workflow(frame)
        st.rerun()
    ui.stop()
if not run.report:
    st.error("The workflow failed, so there is no report. See the AI Agent Workflow page.")
    ui.stop()

llm_claims = st.session_state.get("llm_claims", ([], []))[0]
report = reporting.build_report(run, llm_claims)
stem = "insightflow_report"
left, middle, right = st.columns(3)
left.download_button("Download PDF", reporting.to_pdf(report), f"{stem}.pdf", "application/pdf",
                     width="stretch", on_click="ignore")
middle.download_button("Download Excel", reporting.to_excel(report), f"{stem}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       width="stretch", on_click="ignore")
right.download_button("Download CSV", reporting.to_csv(report["tables"]["Statements"]),
                      f"{stem}.csv", "text/csv", width="stretch", on_click="ignore")
for title, body in report["sections"]:
    heading, text = st.columns([1, 3])
    heading.subheader(title)
    with text:
        for line in body:
            st.markdown("- " + line.replace("$", "\\$").replace("*", "\\*"))
