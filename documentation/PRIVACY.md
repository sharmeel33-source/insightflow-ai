# Privacy

- Uploads are held in memory per browser session. The app writes none of them to disk;
  Streamlit, the browser or the operating system may keep temporary or paged copies.
- No external AI service is called. The optional model must be on this machine. It is sent
  your question, column names, date range and common category values (and, for explanations,
  the finding sentences), so category names from your data do reach it.
- DuckDB runs in memory with external access disabled and its configuration locked; only a
  single `SELECT` is accepted, and users cannot type SQL.
- Exports neutralise cells that spreadsheet programs could run as formulas.
- There is no authentication or access control. **On a hosted deployment, uploads travel to
  the host: do not upload confidential or personal data.**
- The real sample contains numeric customer IDs as published by UCI. Do not try to identify
  anyone.
