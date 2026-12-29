"""The top bar and the "flow line": the steps of an analysis, which are also the navigation.

Layout only. Every status shown is read from what this session has actually done.
"""
from __future__ import annotations

import html

import streamlit as st

from . import agents, cloud, profiling, ui

TITLES = {"home": "Upload", "explorer": "Explore", "cleaning": "Clean", "analytics": "Analyse",
          "ask": "Ask", "workflow": "Check", "reports": "Report", "anomalies": "Anomalies",
          "forecast": "Forecast", "settings": "Settings"}
STEPS = ["home", "explorer", "cleaning", "analytics", "ask", "workflow", "reports"]
ANALYSE = {"analytics": "Trends & groups", "anomalies": "Anomalies", "forecast": "Forecast"}
SHORT = {"Planner": "Plan", "Data Agent": "Data", "Analyst Agent": "Analyst",
         "Insight Agent": "Insight", "Critic Agent": "Critic", "Reporting Agent": "Writer"}


def start(pages: dict, slug: str) -> None:
    """Top bar before the page runs. The flow line's place is filled by `draw`."""
    state = st.session_state
    state["_pages"], state["_slug"] = pages, slug
    with st.container(key="bar", horizontal=True):
        st.html("<p class='brand'>INSIGHTFLOW<span>//AI</span></p>", width="content")
        ui.ai_switch()
        state["_readout"] = st.empty()
        with st.container(key="tool_on" if slug == "settings" else "tool", width="content"):
            st.page_link(pages["settings"], label="Settings")
    ui.ai_messages()
    state["_line"] = st.empty()
    state["_line"].html(working(slug))


def working(slug: str) -> str:
    """Stands in for the flow line while the page works, so the steps never disappear.
    It is not clickable: the real line, with its links and statuses, replaces it."""
    active = "analytics" if slug in ANALYSE else slug
    steps = "".join(f"<li{' class=here' if step == active else ''}>{number} {TITLES[step]}</li>"
                    for number, step in enumerate(STEPS, 1))
    return f"<ol class='working' aria-label='Working'>{steps}</ol><p class='busy'>Working…</p>"


def draw() -> None:
    """Fill in the flow line and the AI readout. Called after the page has run."""
    state = st.session_state
    pages, slug = state["_pages"], state["_slug"]
    seen = state.setdefault("seen", set())
    dataset = state.get("dataset")
    if dataset:
        seen.add((slug, dataset["version"]))
    state["_readout"].html(readout())
    with state["_line"].container():
        with st.container(key="flow", horizontal=True):
            active = "analytics" if slug in ANALYSE else slug
            for number, step in enumerate(STEPS, 1):
                kind, text = status(step)
                key = f"step_{step}_{kind}" + ("_here" if step == active else "")
                with st.container(key=key, width="content"):
                    st.page_link(pages[step], label=f"{number} {TITLES[step]}")
                    st.html(f"<p class='state'>{html.escape(text)}</p>")
                if step == "workflow":
                    agent_nodes()
        if slug in ANALYSE:
            with st.container(key="branch", horizontal=True):
                for name, label in ANALYSE.items():
                    with st.container(key=f"branch_{'on' if name == slug else name}",
                                      width="content"):
                        st.page_link(pages[name], label=label)


def status(step: str) -> tuple[str, str]:
    """(done | ready | wait | fail, words) for one step."""
    state = st.session_state
    dataset = state.get("dataset")
    if not dataset:
        return "wait", "no file" if step == "home" else "needs data"
    seen = state.get("seen", set())
    opened = lambda *slugs: any((s, dataset["version"]) in seen for s in slugs)
    run = state.get("run")
    if step == "home":
        return "done", f"{len(ui.current_frame()):,} rows"
    if step == "explorer":
        return ("done", f"quality {quality_score()}") if opened("explorer") else ("ready", "not opened")
    if step == "cleaning":
        applied = len(dataset["operations"])
        return ("done", f"{applied} applied") if applied else ("ready", "no changes")
    if step == "analytics":
        return ("done", "viewed") if opened(*ANALYSE) else ("ready", "not opened")
    if step == "ask":
        answer = state.get("answer")
        if not answer:
            return "ready", "no question"
        return ("done", "answered") if answer.verified else ("fail", "mismatch")
    if step == "workflow":
        if run is None:
            return "ready", "not run"
        return ("done", f"{len(run.approved)} ok · {len(run.rejected)} cut") if run.ok else ("fail", "failed")
    if run is None:
        return "wait", "needs check"
    return ("done", "ready") if run.report else ("fail", "no report")


def quality_score() -> int:
    return ui.per_dataset("profile", lambda: profiling.profile(ui.current_frame()),
                          "Profiling the data...")["score"]


def agent_results() -> list[tuple]:
    """(name, status, seconds or None, output) for the six agents, run or not."""
    run = st.session_state.get("run")
    by_name = {a.agent: a for a in run.agents} if run else {}
    out = []
    for name, cls in agents.PIPELINE:
        a = by_name.get(name)
        out.append((name, a.status, a.seconds, a.error or a.summary) if a
                   else (name, "not run", None, cls.task))
    return out


def agent_nodes() -> None:
    """The six agents on the line. Each is a button that opens its output, so it works by
    tap, click and keyboard."""
    with st.container(key="agents", horizontal=True):
        for number, (name, state, seconds, output) in enumerate(agent_results(), 1):
            time = ("not run" if seconds is None else
                    "skipped" if state == "skipped" else f"{seconds:.2f}s")
            with st.container(key=f"node_{number}_{state.replace(' ', '')}", width="content"):
                with st.popover(f"**{SHORT[name]}**  \n{time}"):
                    # Plain text: the output can contain column names from an uploaded file.
                    st.html(f"<p class='who'>{html.escape(name)}</p>"
                            f"<p class='what'>{html.escape(state)} · {time}</p>"
                            f"<p class='output'>{html.escape(output)}</p>")


def ai_left() -> int:
    """Online AI requests this visit can still make."""
    today = cloud.usage_today()
    if today["neurons"] >= today["neuron_limit"]:
        return 0
    used = st.session_state.get("online_visitor", {}).get("calls", 0)
    return max(0, min(cloud.VISITOR_CALLS - used, today["call_limit"] - today["calls"]))


def readout() -> str:
    kind, name = ui.active_ai()
    if kind == "online":
        mode, left = f"Online model {name.split('/')[-1]}", f"<b>{ai_left()}</b> AI questions left this visit"
    elif kind == "local":
        mode, left = f"Local model {name}", "<b>No limit</b> on AI questions"
    else:
        mode, left = "No AI", "<b>0</b> AI questions. The built-in parser still answers."
    return (f"<p class='readout'><span class='mode'>Active: {html.escape(mode)}</span>"
            f"<span>{left}</span></p>")


CSS = """
<style>
.stApp {background-color:#0a2569;
  background-image:linear-gradient(#ffffff08 1px, transparent 1px), linear-gradient(90deg, #ffffff08 1px, transparent 1px);
  background-size:32px 32px;}
header[data-testid="stHeader"] {background:transparent;}
/* The header is see-through: only its own buttons should take clicks. */
header[data-testid="stHeader"], header[data-testid="stHeader"] [data-testid="stToolbar"]
  {pointer-events:none;}
header[data-testid="stHeader"] :is(button, a, [role="button"]) {pointer-events:auto;}
/* Streamlit fades out-of-date content while it works; keep it readable. */
[data-stale="true"] {opacity:.85 !important;}
/* the top padding clears Streamlit's header, which is 3.75rem high */
.block-container {padding:4.4rem 1.5rem 4rem; max-width:1420px;}
h1, h2, h3, .brand, .hero, [data-testid="stPageLink-NavLink"] p {font-family:'Chakra Petch', sans-serif;}
h1 {font-size:1.9rem !important; text-transform:uppercase; letter-spacing:.04em; padding:.4rem 0 0 !important;}
h2, h3 {font-size:1.05rem !important; text-transform:uppercase; letter-spacing:.09em; font-weight:700;
  border-top:1px solid #3d63bd; padding-top:.7rem !important; margin-top:1rem;}
.brand {font-weight:700; font-size:1.25rem; letter-spacing:.06em; margin:0; white-space:nowrap;}
.brand span {color:#f6e94b;}
.st-key-bar {align-items:center; flex-wrap:wrap; gap:1.4rem !important; border-bottom:1px solid #3d63bd;
  padding-bottom:.55rem;}
.st-key-bar [data-testid="stRadio"] > label {display:none;}
.readout {margin:0; font:.8rem 'IBM Plex Mono', monospace; display:flex; flex-wrap:wrap; gap:.2rem 1rem;}
.readout .mode {border-left:3px solid #f6e94b; padding-left:.5rem;}
.readout b {color:#f6e94b; font-size:.95rem;}
.st-key-tool, .st-key-tool_on {margin-left:auto;}
.st-key-tool_on p {color:#f6e94b;}

/* The line: a rule along the top of every step, with a square node on it. */
.st-key-flow {gap:0 !important; flex-wrap:nowrap; align-items:stretch; overflow-x:auto; padding:.5rem 0 .3rem;}
.st-key-flow > div {flex:1 1 0; min-width:6.4rem;}
.st-key-flow > div:has(.st-key-agents), .st-key-flow > .st-key-agents {flex:3.6 1 0; min-width:21rem;}
[class*="st-key-step_"] {border-top:2px solid #3d63bd; position:relative; padding-top:.55rem; gap:0 !important;}
[class*="st-key-step_"]::before {content:""; position:absolute; top:-7px; left:0; width:12px; height:12px;
  background:#0a2569; border:2px solid #9dc4f5;}
[class*="st-key-step_"][class*="_done"] {border-top-color:#57e08d;}
[class*="st-key-step_"][class*="_done"]::before {background:#57e08d; border-color:#57e08d;}
[class*="st-key-step_"][class*="_fail"] {border-top-color:#ff7d7d;}
[class*="st-key-step_"][class*="_fail"]::before {background:#ff7d7d; border-color:#ff7d7d; transform:rotate(45deg);}
[class*="st-key-step_"][class*="_wait"] {border-top-style:dashed;}
[class*="st-key-step_"][class*="_wait"]::before {border-style:dashed;}
[class*="st-key-step_"][class*="_here"] {border-top:4px solid #f6e94b; padding-top:calc(.55rem - 2px);}
[class*="st-key-step_"] a {padding:0; margin:0; background:transparent !important;}
[class*="st-key-step_"] a p {font-weight:700; font-size:1.02rem; text-transform:uppercase; letter-spacing:.05em;}
[class*="st-key-step_"] a:hover p {text-decoration:underline; text-underline-offset:4px;}
[class*="st-key-step_"][class*="_here"] a p {color:#f6e94b;}
/* Streamlit pulls a link's box in by a few pixels, so its neighbour covered the bottom edge. */
:is(.st-key-bar, .st-key-flow, .st-key-branch) [data-testid="stElementContainer"]:has([data-testid="stPageLink"])
  {margin:0 !important;}
.state {margin:0; font:.72rem 'IBM Plex Mono', monospace; color:#b4d0f4; white-space:nowrap;}
.st-key-agents {gap:0 !important; flex-wrap:nowrap; border-top:2px solid #3d63bd;}
.st-key-agents > div {flex:1 1 0; min-width:0;}
[class*="st-key-node_"] {position:relative;}
[class*="st-key-node_"]::before {content:""; position:absolute; top:-5px; left:.1rem; width:8px; height:8px;
  background:#0a2569; border:1px solid #9dc4f5;}
[class*="st-key-node_"][class*="_completed"]::before {background:#57e08d; border-color:#57e08d;}
[class*="st-key-node_"][class*="_failed"]::before {background:#ff7d7d; border-color:#ff7d7d; transform:rotate(45deg);}
[class*="st-key-node_"][class*="_skipped"]::before {border-style:dashed;}
.st-key-agents button {background:transparent; border:0; padding:.45rem .1rem 0; min-height:2.9rem;
  width:100%; justify-content:flex-start; text-align:left;}
.st-key-agents button:hover {background:#12317f;}
.st-key-agents button [data-testid="stIconMaterial"] {display:none;}
.st-key-agents button p {font:.7rem/1.45 'IBM Plex Mono', monospace !important; text-transform:none !important;
  letter-spacing:0 !important; color:#b4d0f4; white-space:nowrap;}
.st-key-agents button strong {color:#d9ecff;}
[data-testid="stPopoverBody"] {background:#06143c; border:1px solid #f6e94b; max-width:min(22rem, 92vw);}
[data-testid="stPopoverBody"] p {margin:.1rem 0;}
ol.working {list-style:none; margin:0; padding:0; display:grid; grid-template-columns:repeat(7, 1fr);
  row-gap:.5rem;}
ol.working li {margin:0; padding:.5rem 0 0; border-top:2px solid #3d63bd; color:#b4d0f4;
  font:600 .95rem 'Chakra Petch', sans-serif; text-transform:uppercase;}
ol.working li.here {border-top-color:#f6e94b; color:#f6e94b;}
p.busy {margin:.2rem 0 0; font:.7rem 'IBM Plex Mono', monospace; color:#b4d0f4; min-height:1.3rem;}
@media (max-width: 640px) { ol.working {grid-template-columns:repeat(4, 1fr);} ol.working li {font-size:.8rem;} }
@media (prefers-reduced-motion: no-preference) {
  ol.working li.here {animation:working 1.2s ease-in-out infinite;}
}
@keyframes working { 50% {border-top-color:#3d63bd;} }
.st-key-branch {gap:0 !important; border-bottom:1px solid #3d63bd;}
.st-key-branch a {border-radius:0; padding:.25rem 1rem;}
.st-key-branch_on a {background:#06143c; border-bottom:2px solid #f6e94b;}

/* The six agents again on the Check page, large, with their output. */
.st-key-agentline {gap:0 !important; flex-wrap:wrap; align-items:stretch;}
[class*="st-key-agent_"] {flex:1 1 12rem; border-top:2px solid #3d63bd; border-right:1px solid #3d63bd;
  background:#06143c; padding:.6rem .7rem; gap:0 !important; min-width:11rem;}
[class*="st-key-agent_"][class*="_completed"] {border-top-color:#57e08d;}
[class*="st-key-agent_"][class*="_failed"] {border-top-color:#ff7d7d;}
[class*="st-key-agent_"] p {margin:0;}
.who {font:700 .9rem 'Chakra Petch', sans-serif; text-transform:uppercase; letter-spacing:.06em;}
.time {font:600 1.7rem 'IBM Plex Mono', monospace; color:#f6e94b;}
.what {font:.72rem 'IBM Plex Mono', monospace; color:#b4d0f4;}
.output {font-size:.82rem; line-height:1.45; margin-top:.5rem !important;}

/* Panels: thin lines, sharp corners. */
[class*="st-key-panel"] {background:#06143c; border:1px solid #3d63bd; padding:.9rem 1rem 1rem;}
[class*="st-key-panel"] h3 {border:0; padding:0 !important; margin:0;}
[data-testid="stPlotlyChart"] {border:1px solid #3d63bd;}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primary"] p,
[data-testid="stBaseButton-primaryFormSubmit"], [data-testid="stBaseButton-primaryFormSubmit"] p
  {color:#06143c !important; font-weight:700;}
[data-testid^="stBaseButton"] p {font-family:'Chakra Petch', sans-serif; text-transform:uppercase; letter-spacing:.07em;}
[data-testid="stMetric"] {border-left:2px solid #3d63bd; padding:0 0 0 .8rem;}
[data-testid="stMetricValue"] {font-family:'IBM Plex Mono', monospace; font-size:1.8rem;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color:#b4d0f4; opacity:1;}
[data-testid="stExpander"] details {background:#06143c;}
[data-testid="stFileChip"] > div:first-child {background:#27499c !important; color:#d9ecff;}
[data-testid="stAlertContainer"] {border-left:3px solid currentColor;}
[data-testid="stForm"] {border-color:#3d63bd;}
.kpis {display:grid; grid-template-columns:repeat(auto-fit, minmax(12.5rem, 1fr)); border-top:1px solid #3d63bd;
  border-left:1px solid #3d63bd; background:#06143c; margin:0;}
.kpis div {border-right:1px solid #3d63bd; border-bottom:1px solid #3d63bd; padding:.6rem .8rem; margin:0;}
.kpis div:first-child {grid-column:span 2; border-top:3px solid #f6e94b;}
.kpis dt {font-size:.74rem; text-transform:uppercase; letter-spacing:.08em; color:#b4d0f4;}
.kpis dd {margin:0; font:600 1.3rem 'IBM Plex Mono', monospace; overflow-wrap:anywhere;}
.kpis div:first-child dd {font-size:2.4rem;}
.facts {margin:0; font-size:.9rem;}
.facts dt, .kpis dt {margin:0; font-weight:400;}
.facts div {display:flex; justify-content:space-between; gap:.8rem; border-bottom:1px dotted #3d63bd; padding:.28rem 0;}
.facts dd {margin:0; font-family:'IBM Plex Mono', monospace; text-align:right; overflow-wrap:anywhere;}
.empty {border:1px dashed #9dc4f5; padding:1.6rem; font-family:'IBM Plex Mono', monospace; margin-top:1rem;}
.empty b {display:block; font:700 1.4rem 'Chakra Petch', sans-serif; letter-spacing:.08em; margin-bottom:.3rem;}
.tag {display:inline-block; font:600 .72rem 'IBM Plex Mono', monospace; letter-spacing:.08em;
  padding:.12rem .5rem; border:1px solid currentColor; text-transform:uppercase;}
.tag.ok {color:#57e08d;}

/* Home: one very large question box. */
h1.hero {font-size:clamp(2.6rem, 8vw, 6.4rem) !important; line-height:.98; font-weight:700;
  margin:1.4rem 0 .2rem; letter-spacing:.01em; text-align:center;}
.hero span {color:#f6e94b;}
.st-key-askbox [data-testid="stForm"] {border:2px solid #f6e94b; background:#06143c; padding:1rem;}
.st-key-askbox input {font-size:clamp(1.1rem, 2.6vw, 1.9rem) !important; height:4.2rem;
  font-family:'IBM Plex Mono', monospace;}
.st-key-askbox [data-testid="stTextInputRootElement"] {height:4.4rem;}
.st-key-askbox button {height:3.2rem; min-width:12rem;}

@media (max-width:900px) {
  .st-key-flow {flex-wrap:wrap; row-gap:.8rem !important; overflow:visible;}
  .st-key-flow > div {flex:1 1 25%; min-width:25%;}
  .st-key-flow > div:has(.st-key-agents), .st-key-flow > .st-key-agents {flex:1 1 100%; min-width:100%; order:9;}
  .st-key-agentline [class*="st-key-agent_"] {flex:1 1 100%; min-width:100%;}
}
@media (max-width:640px) {
  .block-container {padding:4.4rem .8rem 3rem;}
  .st-key-bar {gap:.5rem !important;}
  .st-key-flow {row-gap:.5rem !important;}
  .st-key-flow > div {flex-basis:25%;}
  [class*="st-key-step_"] a p {font-size:.85rem;}
  .state {font-size:.62rem;}
  .st-key-agents button p {font-size:.6rem !important;}
  .kpis div:first-child {grid-column:span 1;}
  .st-key-askbox button {width:100%;}
}
@media (prefers-reduced-motion:reduce) { * {transition:none !important; animation:none !important;} }
</style>
"""
