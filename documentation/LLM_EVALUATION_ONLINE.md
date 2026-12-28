# Evaluation with a real online model

Model `@cf/qwen/qwen2.5-coder-32b-instruct` through Cloudflare Workers AI, 2026-12-28. Data: the REAL sample `REAL_online_retail_II_non_uk.csv`. Expected values are computed with pandas in `scripts/evaluate_llm.py`, independently of the app.

## Questions

Cost: 42 requests, 28,620 input and 3,399 output tokens, about 2,026 neurons; median request 47.6 neurons.

| route | answerable: correct | refused | wrong answers | unanswerable: refused | unanswerable: answered anyway |
|---|---|---|---|---|---|
| parser | 10/22 | 12 | 0 | 10/10 | 0 |
| model | 18/22 | 2 | 2 | 10/10 | 0 |
| app | 19/22 | 2 | 1 | 10/10 | 0 |

`parser` is the rule parser alone, `model` the language model with its checks, and `app` what a user gets (parser first, then the model).

Model time per question: median 2.0 s, slowest 2.8 s.

## Every question

| question | parser | model | app | model seconds |
|---|---|---|---|---|
| What is the total revenue? | correct | correct | correct | 1.9 |
| How many units were sold altogether? | refused | correct | correct | 2.1 |
| What is the average price? | correct | correct | correct | 1.9 |
| How much money did we take in Germany? | refused | correct | correct | 2.3 |
| Total revenue in France in 2011 | correct | correct | correct | 2.7 |
| What were our takings during 2010? | refused | correct | correct | 1.9 |
| Which country brought in the most revenue? | correct | correct | correct | 2.5 |
| Which market earns us the least? | refused | correct | correct | 2.3 |
| Which product sold the most units? | correct | WRONG | correct | 2.5 |
| Who is our biggest customer by revenue? | correct | correct | correct | 2.3 |
| Which country bought the most items in 2011? | refused | correct | correct | 2.4 |
| How many different countries are there? | correct | correct | correct | 2.0 |
| How many customers do we have? | correct | correct | correct | 2.1 |
| How many rows are in the data? | correct | correct | correct | 2.0 |
| What was the largest single line revenue? | refused | correct | correct | 2.0 |
| Median quantity per line | refused | refused | refused | 1.9 |
| Average revenue per line in Spain | refused | WRONG | WRONG | 2.7 |
| Show revenue month by month | refused | correct | correct | 2.0 |
| How has quantity changed over time in Belgium? | correct | correct | correct | 2.7 |
| Money received from Japanese buyers | refused | refused | refused | 2.8 |
| What did EIRE spend in November 2011? | refused | correct | correct | 2.3 |
| Give me the number of units shipped to the Netherlands | refused | correct | correct | 2.8 |
| What is our profit margin? | correct refusal | correct refusal | correct refusal | 0.0 |
| Why did revenue fall in 2011? | correct refusal | correct refusal | correct refusal | 0.0 |
| What will revenue be next year? | correct refusal | correct refusal | correct refusal | 0.0 |
| Which salesperson sold the most? | correct refusal | correct refusal | correct refusal | 0.0 |
| Total revenue in Atlantis | correct refusal | correct refusal | correct refusal | 2.3 |
| How much did we spend on advertising? | correct refusal | correct refusal | correct refusal | 2.0 |
| What is the average customer age? | correct refusal | correct refusal | correct refusal | 0.0 |
| How many orders were returned because they were damaged? | correct refusal | correct refusal | correct refusal | 2.2 |
| What was revenue in 2015? | correct refusal | correct refusal | correct refusal | 1.9 |
| Which warehouse ships the fastest? | correct refusal | correct refusal | correct refusal | 1.9 |

## New questions on units and rows (not part of the 32)

Parser alone: 4/11 correct, 7 refused, 0 wrong, 1/1 unanswerable refused. Model alone: 11/11 correct, 0 refused, 0 wrong, 1/1 unanswerable refused. App: 11/11 correct, 0 refused, 0 wrong, 1/1 unanswerable refused.

| question | parser | model | app |
|---|---|---|---|
| How many units did customers in France buy? | refused | correct | correct |
| How many items were sold to Germany? | correct | correct | correct |
| Total pieces shipped to Spain | refused | correct | correct |
| What quantity of goods went to Switzerland? | refused | correct | correct |
| How many units moved during 2011? | refused | correct | correct |
| Which country took the most units? | refused | correct | correct |
| What is the average number of units per line? | refused | correct | correct |
| How many rows are there for Germany? | correct | correct | correct |
| How many transaction lines mention France? | refused | correct | correct |
| Number of records in 2010 | correct | correct | correct |
| How many different stock codes were sold? | correct | correct | correct |
| How many units of stock are in the warehouse? | correct refusal | correct refusal | correct refusal |

## Failures in the app's behaviour on the 32

- **Median quantity per line** (refused): The question does not say which column to group by.
- **Average revenue per line in Spain** (WRONG): 494042 has the highest average Revenue for Spain: 975.11.
- **Money received from Japanese buyers** (refused): 'Japanese' does not appear in this data.

## Explanations written by the model

| dataset | sentences kept | rejected | seconds |
|---|---|---|---|
| REAL_online_retail_II_non_uk.csv | 6 | 0 | 6.9 |
| SYNTHETIC_sales.csv | 6 | 0 | 6.1 |
| SYNTHETIC_messy_staff.csv | 5 | 1 | 6.1 |

### REAL_online_retail_II_non_uk.csv

Kept:

- Total Revenue is 2,871,160.46.
- Total Quantity is 1,896,903.
- Average Price is 5.95.
- EIRE has the highest total Revenue (610,244.27) across 42 values of Country.
- Revenue in 2011-11 was 178,950.47, down 7.40% on 2011-10 (193,266.48).
- 2010-11 (183,447.01 against a typical 125,691.96) is unusual for Revenue among 3 of 24 complete periods.

Rejected:

- none

### SYNTHETIC_sales.csv

Kept:

- Total Revenue is 105,000.
- Total Units is 5,000.
- Average Unit Price is 26.67.
- Gamma has the highest total Revenue (50,000, 47.60% of the total) across 3 values of Product.
- North has the highest total Revenue (42,000, 40% of the total) across 4 values of Region.
- Revenue in 2024-12 was 4,200, unchanged 0% on 2024-11 (4,200).

Rejected:

- none

### SYNTHETIC_messy_staff.csv

Kept:

- The data has a quality score of 85.90 out of 100.
- Average Salary is 41,250.
- Sales has the highest average Salary (45,000) across 4 values of Team.
- Ops has the lowest average Salary (39,500) across 4 values of Team.
- Salary in 2023-05 was 40,000, down 11.10% on 2022-04 (45,000).

Rejected:

- The highest complete period was 2022-04 at 45,000. *(45,000 is a Salary figure, but the sentence does not say so.)*
