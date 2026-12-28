# Privacy

- Uploads are held in memory per browser session. The app writes none of them to disk;
  Streamlit, the browser or the operating system may keep temporary or paged copies.
- Three AI modes, chosen in the top bar. **No AI:** nothing is sent anywhere. **Local:** the
  model on this computer gets your question, column names, date range and common category
  values. **Online:** Cloudflare gets your question, column names and counts, date range and
  calculated findings, never rows ([ONLINE_AI.md](ONLINE_AI.md)).
- AI is used on an uploaded file only after you tick a consent box for that file and mode.
- The online token is read from Streamlit secrets only and is never printed or stored.
- On disk the app writes only online usage counts and cached replies about the sample
  datasets (in `reports/`, ignored by git).
- DuckDB runs in memory with external access disabled and its configuration locked; only a
  single `SELECT` is accepted, and users cannot type SQL.
- Exports neutralise cells that spreadsheet programs could run as formulas.
- There is no authentication or access control. **On a hosted deployment, uploads travel to
  the host: do not upload confidential or personal data.**
- The real sample contains numeric customer IDs as published by UCI. Do not try to identify
  anyone.

## Between visitors

Streamlit's caches are shared by everyone using the app, so nothing taken from a visitor's file
goes into them. Profiles and cleaning suggestions are kept in that visitor's session. Reports
are built in memory. AI replies are saved to disk for the bundled samples only; for an uploaded
file only a count of requests and their cost is saved.
