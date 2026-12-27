# Analytics engine

**Roles.** Numeric columns are measures. Those that look like a price, rate, score, level,
age or salary are averaged; others summed. The date column with most distinct values is the
time axis. If quantity and price exist without a revenue column, `Revenue` is derived and
labelled as derived.

**Trends.** Per day, week, month, quarter or year. Edge periods the data only partly covers
are marked and excluded from comparisons, anomaly detection and forecasting.

**Questions.** The parser finds filter values, column names and synonyms, then an intent.
Any remaining unknown word causes a refusal. Totals, rankings, counts and trends run as
templated SQL with filter values passed as parameters, and are checked against pandas.
Correlation and anomaly answers are computed once.

**Anomalies.** Records: IQR, z-score, modified z-score, Isolation Forest (the flagged share
is a user setting). Periods: difference from a 7-period rolling median, modified z-score
above 3.5 and at least 10% from typical.

**Forecasting.** At least 12 complete periods and a non-constant series. Naive, moving
average, exponential smoothing, damped trend, and seasonal methods when there is enough
history. The method is chosen on one window and tested on a later one when history allows.
MAPE is shown only for strictly positive values. The band is 1.96 x test RMSE x sqrt(step),
an approximation rather than a prediction interval.

On the real sample (monthly revenue) no method beat the naive forecast: test MAE 33,079,
MAPE 18.2%. That is a result, not a fault.
