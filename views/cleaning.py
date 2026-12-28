import pandas as pd
import streamlit as st

from insightflow import cleaning, ui

ui.require_dataset()
ui.header("Data Cleaning", "Nothing changes until you apply it. The original file is kept.")
dataset = st.session_state["dataset"]
current = ui.current_frame()


suggestions = ui.per_dataset("suggestions", lambda: cleaning.suggest(current),
                             "Looking for problems...")
if not suggestions:
    st.success("No cleaning operations are suggested.")
else:
    titles = [o.title for o in suggestions]
    st.subheader("Suggested operations")
    st.dataframe(pd.DataFrame([{"operation": o.title, "why": o.reason,
                                "safe default": o.recommended} for o in suggestions]),
                 hide_index=True)
    picked = st.multiselect("Choose operations to preview and apply", titles,
                            key=f"picked-{dataset['version']}")
    selected = [suggestions[titles.index(t)] for t in picked]
    running = current
    for operation in selected:
        change = cleaning.preview(running, operation)
        running = cleaning.apply(running, operation)
        with st.expander(f"Preview: {operation.title}", expanded=True):
            st.write(f"Rows {change['rows_before']:,} → {change['rows_after']:,} · columns "
                     f"{change['columns_before']} → {change['columns_after']} · cells changed "
                     f"{change['cells_changed']:,}")
            if not change["examples"].empty:
                st.dataframe(change["examples"], hide_index=True)
    if selected and st.button("Apply selected operations", type="primary"):
        with st.spinner("Applying the changes..."):
            ui.set_operations(dataset["operations"] + selected)
        st.rerun()
    st.caption("Leaving an operation unselected rejects it.")

st.subheader("Audit trail")
if dataset["trail"]:
    st.dataframe(pd.DataFrame(dataset["trail"]), hide_index=True)
    left, middle, right = st.columns(3)
    if left.button("Undo last step"):
        with st.spinner("Undoing..."):
            ui.set_operations(dataset["operations"][:-1])
        st.rerun()
    if middle.button("Restore original"):
        with st.spinner("Restoring..."):
            ui.set_operations([])
        st.rerun()
    from insightflow import reporting
    right.download_button("Download cleaned CSV", reporting.to_csv(current), "cleaned.csv",
                          "text/csv", on_click="ignore")
else:
    st.write("No transformations applied.")
