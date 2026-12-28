# Model integration (optional)

This page is about the local model; the online mode is in [ONLINE_AI.md](ONLINE_AI.md).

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
| Local model alone | 17/22 | 3 | 2 (+1) | 9/10 |
| **App, local mode** | **19/22** | **2** | **1 (+1)** | **9/10** |
| App, online mode | 19/22 | 2 | 1 | 10/10 |

"(+1)" is an unanswerable question that was answered anyway ("Which warehouse ships the
fastest?").

**This is not an independent measure of the fix.** Before the units-against-rows fix the app
scored 17/22 with 3 wrong; the fix was designed after seeing those failures. Twelve further
questions were written afterwards: app 9/11 with 2 wrong locally, 11/11 online. One of them
exposed the same confusion in the parser, which was then fixed, so they are not fully unseen
either.

- Local: median 31 s per question, slowest 41 s. Online: median 2 s.
- The 16 local explanation sentences all passed the Critic. Online, 17 passed and 1 was
  rejected for using a salary figure without saying it was a salary.

The first local attempt, earlier, was stopped after six questions: the model was writing "sum"
where a column name belonged. The reply format was then restricted to real column names. This
is a small, one-author test on one dataset.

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
