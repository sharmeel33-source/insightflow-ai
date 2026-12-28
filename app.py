"""InsightFlow AI: run with `streamlit run app.py`."""
import streamlit as st

from insightflow import flow, ui

st.set_page_config(page_title="InsightFlow AI", page_icon=":material/timeline:", layout="wide")
st.html(flow.CSS)
pages = {slug: st.Page(f"views/{slug}.py", title=title, default=slug == "home")
         for slug, title in flow.TITLES.items()}
current = st.navigation(list(pages.values()), position="hidden")
slug = next(name for name, page in pages.items() if page.url_path == current.url_path)
flow.start(pages, slug)
try:
    current.run()
except Exception:
    flow.draw()  # keep the navigation when a page fails
    raise
flow.draw()
