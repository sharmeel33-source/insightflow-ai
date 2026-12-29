"""Session state, styling and chart helpers shared by the pages."""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from . import cloud, ingestion, llm, semantic
from .formatting import money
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
REAL_SAMPLE = "REAL_online_retail_II_non_uk.csv"
REAL_NOTE = ("This REAL sample leaves out all United Kingdom sales: its totals cover orders from "
             "other countries only. Amounts are in GBP.")

# Lemon is the only accent; other series are shades of ice and differ by dash or symbol.
# Green and red are kept for status.
LEMON, ICE, SKY, STEEL, RED = "#f6e94b", "#d9ecff", "#7fb0ff", "#5477c4", "#ff7d7d"
SERIES = [LEMON, SKY, ICE, STEEL, "#b7a94a"]
SURFACE, GRID, INK, MUTED = "#06143c", "#27499c", "#d9ecff", "#b4d0f4"
DIVERGING = [[0, "#5b8ff0"], [0.5, "#06143c"], [1, "#b9ad2c"]]
px.defaults.color_discrete_sequence = SERIES
MONO = "IBM Plex Mono, monospace"


def show(figure: go.Figure, height: int = 360, legend: bool = True) -> None:
    figure.update_layout(
        template="plotly_dark", height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font={"color": INK, "family": MONO, "size": 11}, colorway=SERIES, title_x=0.015,
        title_font={"family": "Chakra Petch, sans-serif", "size": 14},
        margin={"l": 10, "r": 16, "t": 46, "b": 82 if legend else 10}, showlegend=legend,
        barcornerradius=0, bargap=0.45,
        hoverlabel={"bgcolor": "#040e2c", "font_color": INK, "bordercolor": LEMON, "font_family": MONO},
        modebar={"bgcolor": "rgba(0,0,0,0)", "color": MUTED, "activecolor": LEMON},
        legend={"orientation": "h", "yref": "container", "yanchor": "bottom", "y": 0, "title_text": ""})
    axis = {"gridcolor": GRID, "gridwidth": 1, "zerolinecolor": STEEL, "automargin": True,
            "showline": True, "linecolor": STEEL, "ticks": "outside", "tickcolor": STEEL}
    figure.update_xaxes(**axis)
    figure.update_yaxes(**axis)
    st.plotly_chart(figure, width="stretch", theme=None)


def bar(table: pd.DataFrame, category: str, value: str, title: str, limit: int = 15) -> None:
    top = table.head(limit)
    figure = go.Figure(go.Bar(x=top[value], y=top[category].astype(str).str.slice(0, 40),
                              orientation="h", marker_color=LEMON,
                              hovertemplate="%{y}: %{x:,.2f}<extra></extra>"))
    figure.update_layout(title=title.upper(), yaxis={"type": "category", "autorange": "reversed"})
    show(figure, height=max(260, 26 * len(top) + 90), legend=False)


def line(table: pd.DataFrame, title: str, height: int = 360) -> None:
    figure = go.Figure(go.Scatter(x=table["period"], y=table["value"], mode="lines+markers",
                                  line={"color": LEMON, "width": 1.5},
                                  marker={"size": 5, "symbol": "square"}, name="value"))
    if "partial" in table and table["partial"].any():
        part = table[table["partial"]]
        figure.add_scatter(x=part["period"], y=part["value"], mode="markers", name="incomplete period",
                           marker={"size": 11, "symbol": "square-open", "color": ICE, "line": {"width": 2}})
    if "anomaly" in table and table["anomaly"].any():
        flagged = table[table["anomaly"]]
        figure.add_scatter(x=flagged["period"], y=flagged["value"], mode="markers", name="unusual",
                           marker={"size": 12, "symbol": "diamond", "color": RED})
    figure.update_layout(title=title.upper(), xaxis={"type": "category"})
    show(figure, height=height)


HEADINGS = {"period": "Period", "rows": "Number of rows", "share": "Share of total",
            "growth": "Change on previous period", "partial": "Incomplete period",
            "anomaly": "Unusual", "score": "Unusual score", "expected": "Typical value",
            "forecast": "Forecast", "lower": "Low end of range", "upper": "High end of range",
            "first": "First column", "second": "Second column", "correlation": "Correlation"}


def titled(measure, unit: str | None = None) -> str:
    return f"{measure} ({unit})" if unit else str(measure)


def results(table: pd.DataFrame, value: str = "Value", unit: str | None = None, **kwargs) -> None:
    """A table of calculated results: named columns and thousands separators."""
    names = {**HEADINGS, "value": value}
    if unit:
        names.update({k: f"{names[k]} ({unit})" for k in ("value", "expected", "forecast", "lower", "upper")})
    shown = table.copy()
    for column in shown.select_dtypes("float").columns:  # shares are fractions; keep their digits
        if column not in ("share", "growth"):
            shown[column] = shown[column].round(3 if column == "correlation" else 2)
    shown = shown.rename(columns=names)
    percent = {HEADINGS["share"], HEADINGS["growth"]}
    config = {c: st.column_config.NumberColumn(format="percent" if c in percent else "localized")
              for c in shown.columns
              if pd.api.types.is_numeric_dtype(shown[c]) and not pd.api.types.is_bool_dtype(shown[c])}
    st.dataframe(shown, hide_index=True, column_config=config, **kwargs)


def new_version() -> str:
    """Identifies one state of one dataset. It is used as a cache key, and Streamlit's cache
    is shared by every visitor, so it must never repeat across sessions."""
    return uuid.uuid4().hex


def per_dataset(name: str, make, message: str):
    """A result worked out once for the current data and kept in this session only.

    Nothing from a visitor's file goes into Streamlit's caches, which all visitors share.
    """
    derived = st.session_state["dataset"]["derived"]
    if name not in derived:
        with st.spinner(message):
            derived[name] = make()
    return derived[name]


def set_dataset(name: str, content: bytes, label: str, sheet: str | None = None,
                sample: bool = False) -> None:
    frame, info = ingestion.load(name, content, sheet)
    if sample and name == REAL_SAMPLE:  # shown names and units; the file itself is unchanged
        frame["Country"] = frame["Country"].replace("EIRE", "Ireland (EIRE)")
        frame.attrs["currency"] = "GBP"
    state = st.session_state
    state["dataset"] = {"name": name, "label": label, "sample": sample, "original": frame, "info": info,
                        "operations": [], "trail": [], "derived": {}, "version": new_version()}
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
    cleaned.attrs.update(dataset["original"].attrs)
    dataset.update(operations=operations, trail=trail, cleaned=cleaned,
                   derived={}, version=new_version())
    for key in ("run", "answer", "interpretation", "model", "database", "llm_claims"):
        st.session_state.pop(key, None)


def current_frame() -> pd.DataFrame:
    dataset = st.session_state["dataset"]
    return dataset["cleaned"] if dataset["operations"] else dataset["original"]


def stop() -> None:
    """End the page here, but still draw the flow line (which app.py does after the page)."""
    from . import flow
    flow.draw()
    st.stop()


def require_dataset() -> pd.DataFrame:
    if "dataset" not in st.session_state:
        st.html("<div class='empty'><b>NO DATA LOADED</b>This step needs a dataset. Load one on "
                "the Upload step, or start with the sample below.</div>")
        st.info("Load a dataset on the Home page first.")
        if st.button("Load the SYNTHETIC sales sample", type="primary"):
            load_sample("SYNTHETIC · Sales with known totals")
            st.rerun()
        stop()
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
            st.caption(REAL_NOTE)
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


def ai_switch() -> None:
    """The mode switch in the top bar of every page."""
    state = st.session_state
    if "ai_choice" not in state:
        state["ai_choice"] = LOCAL if local_model() else ONLINE if cloud.credentials() else NO_AI
    if state.pop("ai_switch_off", False):
        state["ai_choice"] = NO_AI
    # The local model needs Ollama on the machine that runs the app, so a hosted copy never offers it.
    offered = [LOCAL] if local_model() or state["ai_choice"] == LOCAL else []
    st.radio("AI mode", [*offered, ONLINE, NO_AI], key="ai_choice", horizontal=True,
             on_change=_forget_ai_results, width="content")


def ai_messages() -> None:
    """Why the chosen mode is not the one in use, if it is not."""
    state = st.session_state
    choice, kind = state.get("ai_choice"), active_ai()[0]
    if choice == LOCAL and kind == "none":
        st.warning("Ollama is not running or has no model, so no AI is used.")
    if choice == ONLINE and kind == "none":
        st.warning("No Cloudflare token is set, so no AI is used. See Settings.")
    if "ai_failure" in state:
        st.error(f"{state['ai_failure']} Switched to No AI. Calculations still work.")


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
