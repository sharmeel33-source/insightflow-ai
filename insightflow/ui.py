"""Session state, styling and chart helpers shared by the pages."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from . import cloud, ingestion, llm, semantic
from .cleaning import apply_all
from .database import Database

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"
SAMPLES = {
    "REAL · Online Retail II, non-UK extract (UCI)": "REAL_online_retail_II_non_uk.csv",
    "SYNTHETIC · Sales with known totals": "SYNTHETIC_sales.csv",
    "SYNTHETIC · Messy staff list (cleaning demo)": "SYNTHETIC_messy_staff.csv",
    "SYNTHETIC · Two-sheet Excel workbook": "SYNTHETIC_two_sheets.xlsx",
}
CREDIT = ("REAL data: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning "
          "Repository. https://doi.org/10.24432/C5CG6D. Licensed CC BY 4.0. Modified: "
          "non-United Kingdom rows only, with the overlapping December 2010 days kept once.")

# Validated for colour-vision deficiency on the card surface; fixed order.
BLUE, TEAL, AMBER, VIOLET, RED = "#3987e5", "#199e70", "#c98500", "#9085e9", "#e66767"
SERIES = [BLUE, TEAL, AMBER, VIOLET, RED]
SURFACE, GRID, INK, MUTED = "#111a2e", "#26324d", "#f5f7fb", "#a9b4c9"
DIVERGING = [[0, RED], [0.5, "#383835"], [1, BLUE]]
px.defaults.color_discrete_sequence = SERIES

CSS = """<style>
[data-testid="stMetric"] {background:#111a2e;border:1px solid #26324d;border-radius:12px;padding:14px 16px;}
[data-testid="stMetricValue"] {font-size:1.6rem;}
.block-container {padding-top:2.5rem;}
</style>"""


def show(figure: go.Figure, height: int = 360, legend: bool = True) -> None:
    figure.update_layout(
        template="plotly_dark", height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font={"color": INK}, colorway=SERIES, barcornerradius=4, title_x=0.02,
        margin={"l": 10, "r": 10, "t": 48, "b": 80 if legend else 10}, showlegend=legend,
        legend={"orientation": "h", "yref": "container", "yanchor": "bottom", "y": 0, "title_text": ""})
    figure.update_xaxes(gridcolor=GRID, automargin=True)
    figure.update_yaxes(gridcolor=GRID, automargin=True)
    st.plotly_chart(figure, width="stretch", theme=None)


def bar(table: pd.DataFrame, category: str, value: str, title: str, limit: int = 15) -> None:
    top = table.head(limit)
    figure = go.Figure(go.Bar(x=top[value], y=top[category].astype(str).str.slice(0, 40),
                              orientation="h", marker_color=BLUE,
                              hovertemplate="%{y}: %{x:,.2f}<extra></extra>"))
    figure.update_layout(title=title, yaxis={"type": "category", "autorange": "reversed"})
    show(figure, height=max(260, 28 * len(top) + 90), legend=False)


def line(table: pd.DataFrame, title: str) -> None:
    figure = go.Figure(go.Scatter(x=table["period"], y=table["value"], mode="lines+markers",
                                  line={"color": BLUE, "width": 2}, marker={"size": 8}, name="value"))
    if "partial" in table and table["partial"].any():
        part = table[table["partial"]]
        figure.add_scatter(x=part["period"], y=part["value"], mode="markers", name="incomplete period",
                           marker={"size": 11, "symbol": "circle-open", "color": AMBER, "line": {"width": 2}})
    if "anomaly" in table and table["anomaly"].any():
        flagged = table[table["anomaly"]]
        figure.add_scatter(x=flagged["period"], y=flagged["value"], mode="markers", name="unusual",
                           marker={"size": 13, "symbol": "diamond", "color": RED})
    figure.update_layout(title=title, xaxis={"type": "category"})
    show(figure)


def set_dataset(name: str, content: bytes, label: str, sheet: str | None = None,
                sample: bool = False) -> None:
    frame, info = ingestion.load(name, content, sheet)
    state = st.session_state
    state["dataset"] = {"name": name, "label": label, "sample": sample, "original": frame, "info": info,
                        "operations": [], "trail": [], "version": state.get("counter", 0) + 1}
    state["counter"] = state.get("counter", 0) + 1
    state.setdefault("history", []).append({"dataset": name, "kind": label, "rows": len(frame),
                                            "columns": frame.shape[1]})
    for key in ("run", "answer", "interpretation", "model", "database", "llm_claims"):
        state.pop(key, None)


def load_sample(title: str) -> None:
    file = SAMPLES[title]
    set_dataset(file, (SAMPLE_DIR / file).read_bytes(), title.split(" ·")[0], sample=True)


def set_operations(operations: list) -> None:
    dataset = st.session_state["dataset"]
    cleaned, trail = apply_all(dataset["original"], operations)
    dataset.update(operations=operations, trail=trail, cleaned=cleaned,
                   version=st.session_state["counter"] + 1)
    st.session_state["counter"] += 1
    for key in ("run", "answer", "interpretation", "model", "database", "llm_claims"):
        st.session_state.pop(key, None)


def current_frame() -> pd.DataFrame:
    dataset = st.session_state["dataset"]
    return dataset["cleaned"] if dataset["operations"] else dataset["original"]


def require_dataset() -> pd.DataFrame:
    if "dataset" not in st.session_state:
        st.info("Load a dataset on the Home page first.")
        if st.button("Load the SYNTHETIC sales sample"):
            load_sample("SYNTHETIC · Sales with known totals")
            st.rerun()
        st.stop()
    return current_frame()


def model() -> semantic.Model:
    if "model" not in st.session_state:
        st.session_state["model"] = semantic.build(require_dataset())
    return st.session_state["model"]


def database() -> Database:
    if "database" not in st.session_state:
        st.session_state["database"] = Database(model().frame)
    return st.session_state["database"]


def header(title: str, caption: str) -> None:
    st.title(title)
    st.caption(caption)
    dataset = st.session_state.get("dataset")
    if dataset:
        cleaned = f" · {len(dataset['operations'])} cleaning step(s) applied" if dataset["operations"] else ""
        st.markdown(f"**{dataset['label']}** data · `{dataset['name']}` · "
                    f"{len(current_frame()):,} rows{cleaned}")
        if dataset["label"] == "REAL":
            st.caption(CREDIT)


LOCAL, ONLINE, NO_AI = "Local (Ollama)", "Online (Cloudflare)", "No AI"


@st.cache_data(ttl=20, show_spinner=False)
def _local_status(host: str | None) -> dict:
    return llm.status()


def local_model() -> str | None:
    status = _local_status(os.environ.get("INSIGHTFLOW_OLLAMA_HOST"))
    return llm.preferred(status["models"]) if status["running"] else None


def _forget_ai_results() -> None:
    """An answer read by one mode must not stay on screen under another."""
    for key in ("ai_failure", "answer", "interpretation"):
        st.session_state.pop(key, None)


def ai_sidebar() -> None:
    """The mode switch, shown on every page with the mode that is actually active."""
    state = st.session_state
    if "ai_choice" not in state:
        state["ai_choice"] = LOCAL if local_model() else ONLINE if cloud.credentials() else NO_AI
    if state.pop("ai_switch_off", False):
        state["ai_choice"] = NO_AI
    choice = st.sidebar.radio("AI mode", [LOCAL, ONLINE, NO_AI], key="ai_choice",
                              on_change=_forget_ai_results)
    kind, name = active_ai()
    active = {"local": f"Local model {name}", "online": f"Online model {name}", "none": NO_AI}[kind]
    st.sidebar.caption(f"**Active:** {active}")
    if choice == LOCAL and kind == "none":
        st.sidebar.warning("Ollama is not running or has no model, so no AI is used.")
    if choice == ONLINE and kind == "none":
        st.sidebar.warning("No Cloudflare token is set, so no AI is used. See Settings.")
    if "ai_failure" in state:
        st.sidebar.error(f"{state['ai_failure']} Switched to No AI. Calculations still work.")


def active_ai() -> tuple[str, str | None]:
    """("local", model), ("online", model) or ("none", None)."""
    choice = st.session_state.get("ai_choice", NO_AI)
    if choice == LOCAL and local_model():
        return "local", local_model()
    if choice == ONLINE and cloud.credentials():
        return "online", cloud.MODEL
    return "none", None


def ai_consent(kind: str) -> bool:
    """Samples need none. An uploaded file needs a yes for this file and this mode."""
    dataset = st.session_state["dataset"]
    if dataset.get("sample"):
        return True
    if kind == "online":
        text = ("I allow AI to be used on my uploaded file. My question, the column names and "
                "calculated summaries (totals, and names of top groups) will be sent to "
                "Cloudflare. No rows are sent.")
    else:
        text = "I allow AI (the local model, on this computer) to be used on my uploaded file."
    return st.checkbox(text, key=f"consent_{kind}_{dataset['name']}_{dataset['version']}")


def ai_backend(kind: str, name: str):
    """What `interpret` and `explain` call, for the active mode."""
    if kind == "local":
        return name
    visitor = st.session_state.setdefault("online_visitor", {"calls": 0})
    cache = cloud.STORE / "online_cache.json" if st.session_state["dataset"].get("sample") else None
    return lambda prompt, schema: cloud.ask(prompt, schema, visitor=visitor, cache=cache)


def switch_ai_off(reason: str) -> None:
    st.session_state.update(ai_failure=reason, ai_switch_off=True)
    st.rerun()
