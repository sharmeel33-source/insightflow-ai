# Evaluation with a real local model

Model `qwen3.5:4b` through Ollama, 2026-12-28. Data: the REAL sample `REAL_online_retail_II_non_uk.csv`. Expected values are computed with pandas in `scripts/evaluate_llm.py`, independently of the app.

## Questions

| route | answerable: correct | refused | wrong answers | unanswerable: refused | unanswerable: answered anyway |
|---|---|---|---|---|---|
| parser | 10/22 | 12 | 0 | 10/10 | 0 |
| model | 15/22 | 3 | 4 | 10/10 | 0 |
| app | 17/22 | 2 | 3 | 10/10 | 0 |

`parser` is the rule parser alone, `model` the local model with its checks, and `app` what a user gets (parser first, then the model).

Model time per question: median 29.9 s, slowest 41.9 s.

## Every question

| question | parser | model | app | model seconds |
|---|---|---|---|---|
| What is the total revenue? | correct | correct | correct | 25.6 |
| How many units were sold altogether? | refused | WRONG | WRONG | 26.1 |
| What is the average price? | correct | correct | correct | 26.2 |
| How much money did we take in Germany? | refused | correct | correct | 31.4 |
| Total revenue in France in 2011 | correct | refused | correct | 37.0 |
| What were our takings during 2010? | refused | correct | correct | 41.9 |
| Which country brought in the most revenue? | correct | correct | correct | 30.2 |
| Which market earns us the least? | refused | refused | refused | 32.9 |
| Which product sold the most units? | correct | WRONG | correct | 26.2 |
| Who is our biggest customer by revenue? | correct | correct | correct | 26.2 |
| Which country bought the most items in 2011? | refused | correct | correct | 37.7 |
| How many different countries are there? | correct | correct | correct | 29.5 |
| How many customers do we have? | correct | correct | correct | 29.2 |
| How many rows are in the data? | correct | correct | correct | 30.2 |
| What was the largest single line revenue? | refused | correct | correct | 26.9 |
| Median quantity per line | refused | WRONG | WRONG | 27.5 |
| Average revenue per line in Spain | refused | correct | correct | 31.4 |
| Show revenue month by month | refused | correct | correct | 26.3 |
| How has quantity changed over time in Belgium? | correct | correct | correct | 31.8 |
| Money received from Japanese buyers | refused | refused | refused | 31.5 |
| What did EIRE spend in November 2011? | refused | correct | correct | 35.4 |
| Give me the number of units shipped to the Netherlands | refused | WRONG | WRONG | 31.2 |
| What is our profit margin? | correct refusal | correct refusal | correct refusal | 0.0 |
| Why did revenue fall in 2011? | correct refusal | correct refusal | correct refusal | 0.0 |
| What will revenue be next year? | correct refusal | correct refusal | correct refusal | 0.0 |
| Which salesperson sold the most? | correct refusal | correct refusal | correct refusal | 0.0 |
| Total revenue in Atlantis | correct refusal | correct refusal | correct refusal | 31.0 |
| How much did we spend on advertising? | correct refusal | correct refusal | correct refusal | 30.9 |
| What is the average customer age? | correct refusal | correct refusal | correct refusal | 0.0 |
| How many orders were returned because they were damaged? | correct refusal | correct refusal | correct refusal | 31.3 |
| What was revenue in 2015? | correct refusal | correct refusal | correct refusal | 31.9 |
| Which warehouse ships the fastest? | correct refusal | correct refusal | correct refusal | 26.1 |

## Failures in the app's behaviour

- **How many units were sold altogether?** (WRONG): There are 84,865 rows.
- **Which market earns us the least?** (refused): 'EIRE, Germany, France, Netherlands, Spain, Switzerland' does not appear in the Country column.
- **Median quantity per line** (WRONG): 498152 has the highest median Quantity: 9,456.
- **Money received from Japanese buyers** (refused): 'Japanese' does not appear in this data.
- **Give me the number of units shipped to the Netherlands** (WRONG): There are 5,138 rows for Netherlands.

## Explanations written by the model

| dataset | sentences kept | rejected | seconds |
|---|---|---|---|
| REAL_online_retail_II_non_uk.csv | 6 | 0 | 57.8 |
| SYNTHETIC_sales.csv | 6 | 0 | 52.6 |
| SYNTHETIC_messy_staff.csv | 4 | 0 | 37.8 |

### REAL_online_retail_II_non_uk.csv

Kept:

- Total Revenue is 2,871,160.46.
- Total Quantity is 1,896,903.
- Average Price is 5.95.
- Across 42 values of Country, EIRE has the highest total Revenue (610,244.27) and Nigeria the lowest (-6.66).
- The strongest linear relationship is weak: Quantity and Price, r = -0.007.
- Revenue in 2011-11 was 178,950.47, down 7.40% on 2011-10 (193,266.48).

Rejected:

- none

### SYNTHETIC_sales.csv

Kept:

- Total Revenue is 105,000.
- Total Units is 5,000.
- Average Unit Price is 26.67.
- Across 3 values of Product, Gamma has the highest total Revenue (50,000, 47.60% of the total) and Alpha the lowest (25,000).
- Across 4 values of Region, North has the highest total Revenue (42,000, 40% of the total) and West the lowest (10,500).
- The strongest linear relationship is moderate: Units and Unit Price, r = -0.515.

Rejected:

- none

### SYNTHETIC_messy_staff.csv

Kept:

- The dataset contains 7 rows and 4 columns with a quality score of 85.90 out of 100.
- Average Salary is 41,250 across all employees.
- Sales has the highest average Salary at 45,000 while ops has the lowest at 39,500.
- Salary in 2023-05 was 40,000 which is down 11.10% on 2022-04.

Rejected:

- none
