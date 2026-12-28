# Evaluation with a real local model

Model `qwen3.5:4b` through Ollama, 2026-12-28. Data: the REAL sample `REAL_online_retail_II_non_uk.csv`. Expected values are computed with pandas in `scripts/evaluate_llm.py`, independently of the app.

## Questions

| route | answerable: correct | refused | wrong answers | unanswerable: refused | unanswerable: answered anyway |
|---|---|---|---|---|---|
| parser | 10/22 | 12 | 0 | 10/10 | 0 |
| model | 17/22 | 3 | 2 | 9/10 | 1 |
| app | 19/22 | 2 | 1 | 9/10 | 1 |

`parser` is the rule parser alone, `model` the language model with its checks, and `app` what a user gets (parser first, then the model).

Model time per question: median 30.9 s, slowest 41.3 s.

## Every question

| question | parser | model | app | model seconds |
|---|---|---|---|---|
| What is the total revenue? | correct | correct | correct | 30.9 |
| How many units were sold altogether? | refused | correct | correct | 32.1 |
| What is the average price? | correct | correct | correct | 30.6 |
| How much money did we take in Germany? | refused | correct | correct | 33.2 |
| Total revenue in France in 2011 | correct | refused | correct | 36.8 |
| What were our takings during 2010? | refused | correct | correct | 41.3 |
| Which country brought in the most revenue? | correct | correct | correct | 31.4 |
| Which market earns us the least? | refused | refused | refused | 33.6 |
| Which product sold the most units? | correct | WRONG | correct | 26.1 |
| Who is our biggest customer by revenue? | correct | correct | correct | 26.1 |
| Which country bought the most items in 2011? | refused | correct | correct | 36.4 |
| How many different countries are there? | correct | correct | correct | 26.6 |
| How many customers do we have? | correct | correct | correct | 26.3 |
| How many rows are in the data? | correct | correct | correct | 26.3 |
| What was the largest single line revenue? | refused | correct | correct | 25.0 |
| Median quantity per line | refused | WRONG | WRONG | 26.6 |
| Average revenue per line in Spain | refused | correct | correct | 31.3 |
| Show revenue month by month | refused | correct | correct | 26.4 |
| How has quantity changed over time in Belgium? | correct | correct | correct | 31.2 |
| Money received from Japanese buyers | refused | refused | refused | 31.6 |
| What did EIRE spend in November 2011? | refused | correct | correct | 35.8 |
| Give me the number of units shipped to the Netherlands | refused | correct | correct | 31.0 |
| What is our profit margin? | correct refusal | correct refusal | correct refusal | 0.0 |
| Why did revenue fall in 2011? | correct refusal | correct refusal | correct refusal | 0.0 |
| What will revenue be next year? | correct refusal | correct refusal | correct refusal | 0.0 |
| Which salesperson sold the most? | correct refusal | correct refusal | correct refusal | 0.0 |
| Total revenue in Atlantis | correct refusal | correct refusal | correct refusal | 31.3 |
| How much did we spend on advertising? | correct refusal | correct refusal | correct refusal | 30.7 |
| What is the average customer age? | correct refusal | correct refusal | correct refusal | 0.0 |
| How many orders were returned because they were damaged? | correct refusal | correct refusal | correct refusal | 33.1 |
| What was revenue in 2015? | correct refusal | correct refusal | correct refusal | 36.8 |
| Which warehouse ships the fastest? | correct refusal | WRONG | WRONG | 35.3 |

## New questions on units and rows (not part of the 32)

Parser alone: 4/11 correct, 7 refused, 0 wrong, 1/1 unanswerable refused. Model alone: 9/11 correct, 1 refused, 2 wrong, 0/1 unanswerable refused. App: 9/11 correct, 1 refused, 2 wrong, 0/1 unanswerable refused.

| question | parser | model | app |
|---|---|---|---|
| How many units did customers in France buy? | refused | correct | correct |
| How many items were sold to Germany? | correct | correct | correct |
| Total pieces shipped to Spain | refused | correct | correct |
| What quantity of goods went to Switzerland? | refused | correct | correct |
| How many units moved during 2011? | refused | refused | refused |
| Which country took the most units? | refused | correct | correct |
| What is the average number of units per line? | refused | WRONG | WRONG |
| How many rows are there for Germany? | correct | correct | correct |
| How many transaction lines mention France? | refused | correct | correct |
| Number of records in 2010 | correct | correct | correct |
| How many different stock codes were sold? | correct | correct | correct |
| How many units of stock are in the warehouse? | correct refusal | WRONG | WRONG |

## Failures in the app's behaviour on the 32

- **Which market earns us the least?** (refused): 'EIRE, Germany, France, Netherlands, Spain, Switzerland' does not appear in the Country column.
- **Median quantity per line** (WRONG): 498152 has the highest median Quantity: 9,456.
- **Money received from Japanese buyers** (refused): 'Japanese' does not appear in this data.
- **Which warehouse ships the fastest?** (WRONG): 8 unusual weekly period(s) in Quantity. 2010-01-18/2010-01-24: 78,646 against a typical 10,448; 2010-02-15/2010-02-21: 104,001 against a typical 12,558; 2010-03

## Explanations written by the model

| dataset | sentences kept | rejected | seconds |
|---|---|---|---|
| REAL_online_retail_II_non_uk.csv | 6 | 0 | 51.6 |
| SYNTHETIC_sales.csv | 6 | 0 | 49.5 |
| SYNTHETIC_messy_staff.csv | 4 | 0 | 42.1 |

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
