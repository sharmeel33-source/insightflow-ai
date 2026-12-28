# Online mode (Cloudflare Workers AI), optional

**Status: run for real on 2026-12-28** with `@cf/qwen/qwen2.5-coder-32b-instruct`: on the 32
questions the app got 19 of 22 answerable ones right and 1 wrong, and refused all 10
unanswerable ones, at about 2 seconds each ([results](LLM_EVALUATION_ONLINE.md),
[against the local model](LLM_COMPARISON.md)).

## Which model, and why
| Model | Neurons per million tokens (in / out) | Today | Practice questions | Neurons per question |
|---|---|---|---|---|
| `qwen3-30b-a3b-fp8` | 4,625 / 30,475 | **retired** (still on the price list) | not possible | |
| `qwq-32b` | 60,000 / 90,909 | **retired** | not possible | |
| `qwen3.8-27b` | 40,909 / 290,909 | works | 7 of 8, 0 wrong | about 56 |
| **`qwen2.5-coder-32b-instruct`** | 60,000 / 90,909 | works | 7 of 8, 0 wrong | **about 48** |

The rule, set before the run: no wrong answers, at most one refusal, then the cheapest. Both
refused the same question, because of the app's own check on the word "Belgian". It is sold as
a coding model; this task is filling in a structured plan. Eight questions is a small sample.
Script: `scripts/choose_online_model.py`; replies: `online_model_choice.json`.

## How many questions a day
| | Neurons a day | Questions a day, at about 50 each |
|---|---|---|
| Whole free allowance | 10,000 | about 200 (150 if each cost the most seen, 65) |
| **This app's share** | **5,000** | **about 100** |

Only questions the built-in parser cannot read use any. Explanations cost about the same as a
question (up to 65). Wider datasets make longer prompts and cost more. Repeats about sample
data are free.

## Add your token
1. Sign in at https://dash.cloudflare.com (a free account is enough; stay on the Free plan so
   nothing can be charged).
2. Open **Workers AI**, then **Use REST API**.
3. Choose **Create a Workers AI API Token**, then **Create API Token**, and **Copy API Token**.
4. On the same page copy the **Account ID**.
5. In PowerShell:
   ```powershell
   cd C:\path\to\insightflow-ai
   Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
   notepad .streamlit\secrets.toml
   ```
6. Paste the two values between the quotes, save, close. Do not send them to anyone or paste
   them into a chat. `secrets.toml` is ignored by git.
7. Check it: `.venv\Scripts\python scripts\check_online.py`
8. Restart the app and choose **Online (Cloudflare)** in the top bar.

To compare with the local model: `.venv\Scripts\python scripts\evaluate_llm.py --online`.
It may use the whole day's free allowance; if it stops, run it again after 00:00 UTC.

On Streamlit Community Cloud, put the same two lines in the app's **Secrets** setting.

## What is sent
| Sent | Not sent |
|---|---|
| Your question | Rows |
| Column names, their kind, the number of different values, the date range | Example values from category columns (the local prompt has them) |
| For explanations: the calculated findings, including names of top groups such as a country or a customer number | The uploaded file |

A calculated summary can still identify someone: a "top customer" names a customer. For an
uploaded file the app asks for consent first.

## Limits
The app stops itself at **100 requests or 5,000 neurons a day** and **10 requests per visit**.
The visit limit resets if the page is reloaded; the daily limit is the real protection. It
counts only this app: **it cannot see what other apps on your account have used.** If they use
up the allowance, this app switches to No AI. An app that finds no saved count (a new install,
or hosting that wiped its files) allows only **40 requests or 2,000 neurons** until the next
00:00 UTC; see [DEPLOY.md](DEPLOY.md). On the Workers Paid plan, use above the free allowance
is charged.

## If it fails
A used-up allowance, a rejected token, a retired model or no connection switches the app
to **No AI** and says why. The calculations keep working. Cloudflare retires models, so this
model may stop working in future.
