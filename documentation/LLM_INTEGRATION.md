# Local LLM integration (optional)

**Not tested with a real model.** Tested only against a stub HTTP server that returns a
canned reply, which proves request handling and filtering, not output quality.

## Setup
1. Install Ollama: https://ollama.com/download/windows
2. `ollama pull qwen2.5:7b` (about 4.7 GB). With 32 GB RAM this should fit; an RX 580 is
   unlikely to accelerate it, so generation may take minutes.
3. Start the app, run the workflow, then "Generate explanation".

## How it is constrained
- Only loopback addresses are allowed (`INSIGHTFLOW_OLLAMA_HOST` cannot point elsewhere),
  and system proxies are ignored.
- The model receives the finding sentences, not the raw table. Those sentences include
  category names from your data (for example a top customer ID).
- It never writes code or SQL and calculates nothing.
- Each sentence must cite one finding and pass the Critic; others are dropped.

## Risks that remain
A passing sentence can still be wrong: correct numbers attached to the wrong name, or a
misleading emphasis. Text in your data (a product name) could try to steer the model.
Treat the explanation as a draft.
