# Local and online models on the same questions

Local `qwen3.5:4b` (2026-12-28), online `@cf/qwen/qwen2.5-coder-32b-instruct` (2026-12-28). The online prompt leaves out example values from the data, so the two models did not get identical prompts.

| | local | online |
|---|---|---|
| 32 questions, model alone | 17/22 correct, 3 refused, 3 wrong, 9/10 unanswerable refused | 18/22 correct, 2 refused, 2 wrong, 10/10 unanswerable refused |
| 32 questions, as the app behaves | 19/22 correct, 2 refused, 2 wrong, 9/10 unanswerable refused | 19/22 correct, 2 refused, 1 wrong, 10/10 unanswerable refused |
| new questions, as the app behaves | 9/11 correct, 1 refused, 2 wrong, 0/1 unanswerable refused | 11/11 correct, 0 refused, 0 wrong, 1/1 unanswerable refused |
| model seconds, median | 30.9 | 2.0 |
| model seconds, slowest | 41.3 | 2.8 |
| explanation sentences | 16 kept, 0 rejected | 17 kept, 1 rejected |
| cost | electricity only | about 47.6 neurons a request, 2,026 for the whole run (free allowance 10,000 a day) |
