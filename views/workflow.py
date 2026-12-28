import streamlit as st

from insightflow import agents, llm, ui

frame = ui.require_dataset()
ui.header("AI Agent Workflow", "Six rule-based agents run in order. Statuses below are real.")
objective = st.text_input("Analysis objective (optional; name columns to prioritise them)",
                          max_chars=300)
if st.button("Run workflow", type="primary"):
    with st.spinner("Running agents..."):
        st.session_state["run"] = agents.run_workflow(frame, objective)
        st.session_state.pop("llm_claims", None)

run = st.session_state.get("run")
icons = {"completed": "✅", "failed": "❌", "skipped": "⏭️", "not run": "⏸️"}
for name, cls in agents.PIPELINE:
    result = next((a for a in run.agents if a.agent == name), None) if run else None
    status = result.status if result else "not run"
    with st.container(border=True):
        st.markdown(f"{icons[status]} **{name}** · {status}"
                    + (f" · {result.seconds:.2f}s" if result else ""))
        st.caption(cls.task)
        if result and result.summary:
            st.write(result.summary)
        if result and result.error:
            st.error(result.error)

if run:
    with st.expander("Analysis plan"):
        st.dataframe(run.plan, hide_index=True)
    st.subheader("Approved statements")
    for claim in run.approved:
        st.markdown(f"- `{claim.category}` {claim.text}")
    if run.rejected:
        st.subheader("Rejected by the Critic")
        for claim, reason in run.rejected:
            st.markdown(f"- {claim.text} — *{reason}*")

    st.subheader("Optional explanation by a local LLM")
    status = llm.status()
    if not (status["running"] and status["models"]):
        st.info("No local Ollama model is available, so this step is off. Everything above is "
                "calculated and rule-based. See Settings.")
    else:
        model = st.selectbox("Model", status["models"],
                             index=status["models"].index(llm.preferred(status["models"])))
        if run.ok and st.button("Generate explanation"):
            try:
                with st.spinner("The local model is writing (this can take a few minutes on a processor)..."):
                    st.session_state["llm_claims"] = llm.explain(run, model)
            except llm.LLMError as error:
                st.error(str(error))
        if "llm_claims" in st.session_state:
            approved, rejected = st.session_state["llm_claims"]
            st.caption("LLM-generated. Each sentence passed a check of its numbers against metric, "
                       "group, period and unit; that does not guarantee it is correct. Compare "
                       "with the statements above.")
            for claim in approved:
                st.markdown(f"- `LLM explanation` {claim.text}")
            if rejected:
                with st.expander(f"{len(rejected)} sentence(s) rejected and left out of reports"):
                    for claim, reason in rejected:
                        st.markdown(f"- {claim.text} — *{reason}*")
