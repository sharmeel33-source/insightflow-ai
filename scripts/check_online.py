"""One small request to show that the token in .streamlit/secrets.toml works.

Run:  python scripts/check_online.py     The token is never printed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from insightflow import cloud  # noqa: E402

creds = cloud.credentials()
if not creds:
    raise SystemExit("Not configured: check the two names and values in .streamlit/secrets.toml.")
try:
    reply = cloud.ask('Set "ok" to true.', {"type": "object", "required": ["ok"],
                      "properties": {"ok": {"type": "boolean"}}}, creds=creds)
except cloud.LLMError as error:
    raise SystemExit(f"Did not work: {error}")
print("It works:", reply, "| neurons used today by this app:", round(cloud.usage_today()["neurons"]))
