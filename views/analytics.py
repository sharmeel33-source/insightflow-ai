import html

import pandas as pd
import plotly.express as px
import streamlit as st

from insightflow import analytics, semantic, ui
from insightflow.formatting import money, number

ui.require_dataset()
ui.header("Automated Analytics", "KPIs, trends and comparisons chosen from the column types.")
model = ui.model()
data = model.frame
for note in model.notes:
    st.info(note)
if not model.measures:
    st.warning("No numeric columns were found, so only counts are available.")

kpis = analytics.kpis(model)
st.html("<dl class='kpis'>" + "".join(
    f"<div><dt>{html.escape(str(k['name']))}</dt><dd>{money(k['value'], model.unit(k['column']))}</dd></div>" for k in kpis)
    + "</dl>")
with st.expander("Why these KPIs?"):
    st.dataframe(pd.DataFrame(kpis)[["name", "why"]], hide_index=True)

dimensions = semantic.chartable(model)
tabs = st.tabs(["Trends", "Comparisons & drill-down", "Statistics", "Build a chart"])

with tabs[0]:
    if model.date and model.measures:
        left, right = st.columns(2)
        measure = left.selectbox("Measure", list(model.measures),
                                 index=list(model.measures).index(model.primary))
        options = list(analytics.FREQUENCIES)
        frequency = right.selectbox("Period", options, index=options.index(
            analytics.default_frequency(data[model.date].dropna())))
        table = analytics.trend(model, measure, frequency)
        ui.line(table, ui.titled(f"{measure} ({model.measures[measure]}) per period", model.unit(measure)))
        summary = analytics.trend_summary(table)
        if summary and summary["change_pct"] is not None:
            st.write(f"Latest complete period {summary['latest_period']}: "
                     f"**{money(summary['latest_value'], model.unit(measure))}** "
                     f"({summary['change_pct']:+.1f}% on {summary['previous_period']}).")
        ui.results(table.drop(columns="start"), measure, model.unit(measure))
    else:
        st.info("Trends need a date column and a numeric measure.")

with tabs[1]:
    if dimensions and model.measures:
        left, right = st.columns(2)
        dimension = left.selectbox("Group by", dimensions)
        measure = right.selectbox("Value", list(model.measures),
                                  index=list(model.measures).index(model.primary), key="group-measure")
        table = analytics.group_by(model, dimension, measure)
        ui.bar(table, dimension, "value", ui.titled(f"Top {measure} by {dimension}", model.unit(measure)))
        if len(table) > 15:
            st.write("**Lowest**")
            ui.results(table.tail(10).iloc[::-1], measure, model.unit(measure))
        others = [d for d in dimensions if d != dimension]
        if others:
            st.write("**Drill down**")
            left, right = st.columns(2)
            value = left.selectbox(f"Within {dimension}", table[dimension].astype(str).head(200))
            then = right.selectbox("Break down by", others)
            subset = semantic.Model(data[data[dimension].astype("string") == value], model.types,
                                    model.measures)
            ui.bar(analytics.group_by(subset, then, measure), then, "value",
                   ui.titled(f"{value}: {measure} by {then}", model.unit(measure)))
    else:
        st.info("No suitable category column.")

with tabs[2]:
    st.dataframe(analytics.describe(model), hide_index=True)
    matrix, pairs = analytics.correlations(model)
    if not matrix.empty:
        figure = px.imshow(matrix, zmin=-1, zmax=1, color_continuous_scale=ui.DIVERGING,
                           text_auto=".2f", title="PEARSON CORRELATION")
        ui.show(figure, height=420, legend=False)
        ui.results(pairs)
        if any(analytics.derived_from(model, a, b) for a, b in zip(pairs["first"], pairs["second"])):
            st.caption("Correlations with the derived Revenue column are built in by its formula.")

with tabs[3]:
    measures = list(model.measures)
    if measures:
        kind = st.selectbox("Chart type", ["Histogram", "Box", "Scatter", "Bar", "Line", "Pie"])
        sample = data.sample(min(len(data), 5000), random_state=0)
        left, middle, right = st.columns(3)
        y = left.selectbox("Value", measures, index=measures.index(model.primary), key="build-y")
        x = middle.selectbox("Category / X", (measures if kind == "Scatter" else dimensions) or measures)
        colour = right.selectbox("Colour", ["(none)", *[d for d in dimensions if data[d].nunique() <= 5]])
        colour = None if colour == "(none)" else colour
        if kind == "Histogram":
            ui.show(px.histogram(sample, x=y, color=colour, nbins=40, title=f"Distribution of {y}"))
        elif kind == "Box":
            ui.show(px.box(sample, x=colour, y=y, title=f"Spread of {y}"), legend=False)
        elif kind == "Scatter":
            ui.show(px.scatter(sample, x=x, y=y, color=colour, symbol=colour, title=f"{y} vs {x}"))
        elif kind == "Line" and model.date:
            ui.line(analytics.trend(model, y), f"{y} over time")
        elif kind == "Line":
            st.info("A line chart needs a date column.")
        elif dimensions:
            table = analytics.group_by(model, x, y)
            if kind == "Bar":
                ui.bar(table, x, "value", ui.titled(f"{y} by {x}", model.unit(y)))
            elif len(table) <= 5 and (table["value"] >= 0).all() and model.measures[y] == "sum":
                ui.show(px.pie(table, names=x, values="value", title=f"Share of {y}"))
            else:
                st.info("A pie chart is only shown for up to 5 non-negative parts of a total.")
        else:
            st.info("No category column is available.")
        if len(data) > 5000 and kind in ("Histogram", "Box", "Scatter"):
            st.caption("Drawn from a random sample of 5,000 rows.")
