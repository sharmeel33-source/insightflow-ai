# Local LLM integration (optional)

Tested with a real model: `qwen3.5:4b` (3.3 GB) on Ollama 0.40.26, Windows 10, i7-6850K,
32 GB RAM. Full results in [LLM_EVALUATION.md](LLM_EVALUATION.md).

## Setup
1. Install Ollama: https://ollama.com/download/windows (or `winget install Ollama.Ollama`)
2. `ollama pull qwen3.5:4b`
3. Start the app. Settings shows whether the model was found.

## What the model does
- **Reads a question** the built-in parser cannot. It fills in a plan (column, calculation,
  filters). Python checks the plan against the data; templated SQL computes the answer. The
  app shows how the question was understood.
- **Explains workflow findings** in up to six sentences, each checked by the Critic.

It never writes SQL and calculates nothing. Without Ollama the app works as before.

## Measured (32 questions on the REAL sample)
| Route | Answerable correct | Refused | Wrong | Unanswerable refused |
|---|---|---|---|---|
| Rule parser alone | 10/22 | 12 | 0 | 10/10 |
| Model alone | 15/22 | 3 | 4 | 10/10 |
| **App (parser, then model)** | **17/22** | **2** | **3** | **10/10** |

- Median 30 s per question for the model, slowest 42 s. Explanations took 38 to 58 s.
- The three wrong answers in the app: "How many units were sold altogether?" and "units
  shipped to the Netherlands" returned a **row count**; "Median quantity per line" grouped
  by invoice. All are computed correctly for the wrong question.
- Several unanswerable questions were refused by fixed rules before the model was asked, so
  10/10 is not a measure of the model's judgement alone.
- The 16 explanation sentences all passed the Critic, but they are close to copies of the
  findings. No wrong sentence was produced, so this run does not show the Critic catching a
  real model's mistake; `tests/test_critic.py` does that with written examples.

The first attempt at this test was stopped after six questions: the model was writing "sum"
where a column name belonged. The reply format was then restricted to real column names and
the prompt adjusted using practice questions outside the 32. The questions and expected
values were not changed. This is a small, one-author test on one dataset.

## Processor, not graphics card
On the test machine (Radeon RX 580, Vulkan) the model loaded fully onto the card, but the
first replies after loading were sometimes nonsense; on the processor every probe was
correct. The app therefore runs the model on the processor. On hardware you have checked,
set `INSIGHTFLOW_LLM_GPU=1` for faster replies.

## How it is constrained
- Only loopback addresses are allowed, and system proxies are ignored.
- For explanations the model receives the finding sentences. For questions it receives the
  question, column names, date range and the six most common values of each category column,
  not the rows. All of this stays on your machine.

## Risks that remain
A valid plan can answer a different question from the one asked, as above: read the
"interpreted as" line. Text in your data (a product name) could try to steer the model.
