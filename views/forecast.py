import plotly.graph_objects as go
import streamlit as st

from insightflow import analytics, forecasting, ui

ui.require_dataset()
ui.header("Forecasting", "Only offered when there is a date column and enough history.")
model = ui.model()
if not model.date or not model.measures:
    st.warning("This dataset has no time variable, so no forecast is produced.")
    ui.stop()
measures = list(model.measures)
left, middle, right = st.columns(3)
measure = left.selectbox("Measure", measures, index=measures.index(model.primary))
options = [f for f in analytics.FREQUENCIES if f != "Yearly"]
default = analytics.default_frequency(model.frame[model.date].dropna())
frequency = middle.selectbox("Period", options,
                             index=options.index(default) if default in options else 3)
horizon = right.slider("Periods ahead", 1, 12, 3)
try:
    result = forecasting.forecast(model, measure, frequency, horizon)
except forecasting.CannotForecast as reason:
    st.warning(str(reason))
    ui.stop()

history, future = result["history"], result["future"]
figure = go.Figure()
figure.add_scatter(x=history["period"], y=history["value"], name="Actual",
                   line={"color": ui.ICE, "width": 1.5})
figure.add_scatter(x=future["period"], y=future["upper"], mode="lines", line={"width": 0},
                   showlegend=False, hoverinfo="skip")
figure.add_scatter(x=future["period"], y=future["lower"], mode="lines", line={"width": 0},
                   fill="tonexty", fillcolor="rgba(246,233,75,0.18)", name="Approximate range")
figure.add_scatter(x=future["period"], y=future["forecast"], name="Forecast", mode="lines+markers",
                   line={"color": ui.LEMON, "width": 2, "dash": "dash"})
figure.update_layout(title=ui.titled(f"{measure}: {result['best']}", model.unit(measure)), xaxis={"type": "category"})
ui.show(figure, height=420)
if result["horizon"] < horizon:
    st.info(f"Horizon limited to {result['horizon']} periods by the length of the history.")
error = result["test_error"]
columns = st.columns(3)
columns[0].metric("Held-back MAE", f"{error['MAE']:,.2f}")
columns[1].metric("Held-back RMSE", f"{error['RMSE']:,.2f}")
columns[2].metric("Held-back MAPE", "n/a" if error["MAPE_%"] is None else f"{error['MAPE_%']:.1f}%")
st.info(result["why"])
ui.results(future, measure, model.unit(measure))
st.write(f"**Methods compared** over {result['origins']} backtest starting points")
st.dataframe(result["comparison"], hide_index=True)
for note in result["notes"]:
    st.caption(note)
