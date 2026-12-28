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

**Forecasting.** At least 12 complete periods and a non-constant series. Repeat-last-value
("naive"), 3-period average, drift, exponential smoothing, damped trend, and seasonal
methods when there is enough history.

1. The newest periods (the horizon) are held back.
2. Each method is fitted from several earlier starting points and scored on what followed
   (rolling backtest). The lowest mean absolute error leads.
3. **Naive is the default.** The leader replaces it only if it also does at least as well on
   the held-back periods.

The band is 1.96 x the backtest root-mean-square error at each step, an approximation rather
than a prediction interval. MAPE is shown only for strictly positive values.

### Result on the real sample (monthly Revenue, 3 months ahead)
| Method | Backtest MAE (6 starting points) | Held-back MAE (3 months) |
|---|---|---|
| Damped trend smoothing | 24,831 | 52,575 |
| Exponential smoothing | 27,060 | 67,278 |
| Seasonal naive | 31,199 | 25,903 |
| Moving average (3) | 33,166 | 44,624 |
| **Naive (used)** | 38,768 | 33,079 |
| Drift | 39,716 | 25,943 |

Damped trend smoothing wins the backtests but is clearly worse than repeating the last value
on the newest months, so **naive is used**. No method is dependably better here: two years of
data contain only one complete seasonal cycle before the test. Seasonal naive and drift did
well on the held-back months, but choosing them for that reason would be choosing on the test
data. At one month ahead the conclusion is the same.
