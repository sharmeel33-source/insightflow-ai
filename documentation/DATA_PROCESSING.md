# Data processing

## Ingestion
CSV (UTF-8, UTF-16, cp1252, latin-1; comma, semicolon, tab or pipe) and `.xlsx`. Limits:
25 MB, 500,000 rows, 200 columns, 250 MB unzipped. `.xls` and `.xlsm` are refused.
Formulas and macros are never executed; only cached cell values are read.

## Type detection
A text column is numeric or a date if at least 80% of values parse. Names such as `...ID`,
`...Code` or `order no` mark identifiers, which are never summed. Dates are month-first
unless some value can only be day-first. **If every date is ambiguous, check them.**

## Quality score
`100 x (0.40 completeness + 0.20 uniqueness + 0.25 validity + 0.15 consistency)`
- completeness: share of cells that are not missing
- uniqueness: 1 - share of fully duplicated rows
- validity: share of present values that fit the detected type
- consistency: share of category values not affected by case or spacing variants

Outliers are listed but do not lower the score, because unusual is not the same as wrong.

## Cleaning
Trim, unify spellings, convert numbers or dates, remove duplicate rows or columns, fill or
drop missing values, cap outliers. Each is previewed, applied only when selected, recorded
in an audit trail and reversible. The uploaded original is never modified.
