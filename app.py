"""InsightFlow AI: run with `streamlit run app.py`."""
import streamlit as st

from insightflow import ui

st.set_page_config(page_title="InsightFlow AI", page_icon="🔎", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)
pages = [("home", "Home / Workspace"), ("explorer", "Data Explorer"), ("cleaning", "Data Cleaning"),
         ("analytics", "Automated Analytics"), ("ask", "Ask Your Data"),
         ("anomalies", "Anomaly Detection"), ("forecast", "Forecasting"),
         ("workflow", "AI Agent Workflow"), ("reports", "Executive Reports"), ("settings", "Settings")]
page = st.navigation([st.Page(f"views/{slug}.py", title=title, default=slug == "home")
                      for slug, title in pages])
ui.ai_sidebar()
page.run()
