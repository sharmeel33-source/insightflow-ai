# Architecture

```mermaid
flowchart TD
  U[CSV / xlsx] --> I[ingestion]
  I --> P[profiling] --> C[cleaning: preview, apply, audit]
  I --> S[semantic: measures, dimensions, date]
  C --> S
  S --> A[analytics / anomaly / forecasting]
  S --> D[(DuckDB, read-only)]
  Q[question] --> N[nlq: plan] --> D
  A --> W[agents] --> K[critic] --> R[reporting: PDF, Excel, CSV]
  D --> K
  W -. optional .-> L[llm: local Ollama] -.-> K
  S -. parser refuses .-> I[interpret: local model fills a checked plan] -.-> D2[templated SQL]
```

One flat package, `insightflow/`, with a module per concern. This is simpler than the
nested `src/` layout first suggested, and each module is small. `views/` holds one file per
page. Only `ui.py` (state, charts, AI mode) and
`flow.py` (top bar, flow-line navigation, stylesheet) import Streamlit. Colours and fonts are
in `.streamlit/config.toml`; the fonts are served from `static/`.

Session state keeps the original table, the applied cleaning steps and the audit trail.
Changing data discards cached analysis so results never describe an older version.
