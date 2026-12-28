"""Optional online model: Qwen on Cloudflare Workers AI.

Only prompts built by `interpret` (question and column summaries) and `llm` (calculated
findings) are sent. The account ID and token come from Streamlit secrets and are never
printed, logged, cached or put into an error message.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .llm import LLMError

# The cheapest Qwen model that answered the practice questions reliably
# (scripts/choose_online_model.py).
MODEL = "@cf/qwen/qwen2.5-coder-32b-instruct"
# Cloudflare's published rates, neurons per million (input, output) tokens, December 2026.
RATES = {
    "@cf/qwen/qwen3.8-27b": (40_909, 290_909),
    "@cf/qwen/qwen2.5-coder-32b-instruct": (60_000, 90_909),
    "@cf/qwen/qwen3-30b-a3b-fp8": (4_625, 30_475),
    "@cf/qwen/qwq-32b": (60_000, 90_909),
}
# Cloudflare gives 10,000 free neurons a day (00:00 UTC) to the whole account. This app takes at
# most half, so another app on the account keeps the rest. A request measured about 50 neurons.
DAILY_NEURONS = 5_000
DAILY_CALLS = 100
VISITOR_CALLS = 10
# Hosting can restart the app and wipe the saved count. An app that finds no saved count cannot
# know what was already used today, so until the next UTC day it allows only this much.
RESTART_NEURONS = 2_000
RESTART_CALLS = 40
MAX_TOKENS = 700  # the longest reply measured was under 300

STORE = Path(__file__).resolve().parents[1] / "reports"  # ignored by git
_LOCK = threading.Lock()


class Unavailable(LLMError):
    """The online service cannot be used now, so the app should switch to No AI."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # never forward the token elsewhere
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def credentials() -> tuple[str, str] | None:
    """From .streamlit/secrets.toml (or the host's secret settings). Nowhere else."""
    import streamlit as st

    try:
        account = str(st.secrets["CLOUDFLARE_ACCOUNT_ID"]).strip()
        token = str(st.secrets["CLOUDFLARE_API_TOKEN"]).strip()
    except Exception:  # no secrets file, or a key is missing
        return None
    if not (re.fullmatch(r"[0-9a-fA-F]{32}", account) and re.fullmatch(r"[\w\-.]{20,200}", token)):
        return None
    return account, token


def _read(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(path: Path, value: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
    except OSError:
        pass  # read-only hosting


_MEMORY: dict = {}  # today's usage, also kept in memory in case the file cannot be written


def usage_today() -> dict:
    day = datetime.now(timezone.utc).date().isoformat()
    saved = _read(STORE / "online_usage.json")
    lost = not saved and not _MEMORY  # a new install, or the saved count was wiped
    for source in (_MEMORY, saved):
        if source.get("day") != day:
            source.clear()
            source.update(day=day, calls=0, neurons=0.0)
    partial = bool(lost or saved.get("partial") or _MEMORY.get("partial"))
    if partial:
        _MEMORY["partial"] = True
    return {"day": day, "calls": max(saved["calls"], _MEMORY["calls"]),
            "neurons": max(saved["neurons"], _MEMORY["neurons"]),
            "call_limit": RESTART_CALLS if partial else DAILY_CALLS,
            "neuron_limit": RESTART_NEURONS if partial else DAILY_NEURONS}


def _record(calls: int, neurons: float) -> None:
    now = usage_today()
    _MEMORY.update(day=now["day"], calls=now["calls"] + calls,
                   neurons=max(0.0, now["neurons"] + neurons))
    _write(STORE / "online_usage.json", _MEMORY)


def neurons(input_tokens: float, output_tokens: float) -> float:
    per_input, per_output = RATES[MODEL]
    return (input_tokens * per_input + output_tokens * per_output) / 1e6


def _post(account: str, token: str, body: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{MODEL}",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with _OPENER.open(request, timeout=timeout) as response:
        return json.load(response)


def _reason(error: urllib.error.HTTPError) -> str:
    try:
        codes = {int(e.get("code", 0)) for e in json.load(error).get("errors", [])}
    except Exception:
        codes = set()
    if 3036 in codes:
        return "Cloudflare's free daily allowance is used up (it resets at 00:00 UTC)."
    if 5028 in codes or error.code == 410:
        return f"Cloudflare has retired the model {MODEL}."
    if error.code in (401, 403):
        return "Cloudflare rejected the account ID or token."
    if error.code == 429:
        return "Cloudflare is busy or limiting requests."
    return f"Cloudflare returned an error (HTTP {error.code})."


def _call(creds: tuple[str, str], prompt: str, schema: dict, timeout: float) -> dict:
    system = ("Reply with one JSON object and nothing else. It must match this JSON Schema: "
              + json.dumps(schema))
    plain = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
             "max_tokens": MAX_TOKENS, "temperature": 0}
    # Cloudflare does not list this model under JSON mode or document turning thinking off,
    # so these extras are tried once and dropped if the request is refused.
    extras = {"response_format": {"type": "json_schema", "json_schema": schema},
              "reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": False},
              "seed": 42}
    try:
        try:
            return _post(*creds, {**plain, **extras}, timeout)
        except urllib.error.HTTPError as error:
            if error.code != 400:
                raise
            return _post(*creds, plain, timeout)
    except urllib.error.HTTPError as error:
        failure = Unavailable(_reason(error))
        failure.billed = False  # Cloudflare refused the request, so it used nothing
        raise failure from None
    except (urllib.error.URLError, OSError, ValueError):
        raise Unavailable("Cloudflare could not be reached or sent an unreadable reply.") from None


def _parse(response: dict) -> tuple[dict, dict]:
    """(the JSON object the model wrote, token usage)."""
    result = response.get("result") if isinstance(response, dict) else None
    if not isinstance(result, dict):
        raise Unavailable("Cloudflare sent an unexpected reply.")
    usage = result.get("usage") or {}
    content = result.get("response")
    if result.get("choices"):
        content = (result["choices"][0].get("message") or {}).get("content")
    if isinstance(content, dict):
        return content, usage
    text = re.sub(r"<think>.*?</think>", "", str(content or ""), flags=re.S)
    start = text.find("{")
    try:
        value = json.JSONDecoder().raw_decode(text[start:])[0] if start >= 0 else None
    except ValueError:
        value = None
    return value, usage


def ask(prompt: str, schema: dict, creds: tuple[str, str] | None = None, visitor: dict | None = None,
        cache: Path | None = None, limited: bool = True, timeout: float = 90,
        log: list | None = None) -> dict:
    """One structured reply, within the limits. `cache` is only given for sample data."""
    creds = creds or credentials()
    if not creds:
        raise Unavailable("No Cloudflare account ID and token are set in the secrets.")
    key = hashlib.sha256(json.dumps([MODEL, prompt, schema], sort_keys=True).encode()).hexdigest()
    if cache:
        stored = _read(cache).get(key)
        if isinstance(stored, dict):
            return stored
    estimate = neurons((len(prompt) + len(json.dumps(schema))) / 3, MAX_TOKENS)
    with _LOCK:
        if limited:
            today = usage_today()
            if visitor is not None and visitor.get("calls", 0) >= VISITOR_CALLS:
                raise Unavailable(f"You have used your {VISITOR_CALLS} online requests for this visit.")
            if (today["calls"] >= today["call_limit"]
                    or today["neurons"] + estimate > today["neuron_limit"]):
                raise Unavailable("This app's daily limit for online AI is reached "
                                  "(it resets at 00:00 UTC).")
        _record(1, estimate)  # reserved before the call, corrected afterwards
        if visitor is not None:
            visitor["calls"] = visitor.get("calls", 0) + 1
    started = time.perf_counter()
    try:
        response = _call(creds, prompt, schema, timeout)
    except Unavailable as failure:
        if not getattr(failure, "billed", True):
            with _LOCK:
                _record(0, -estimate)
        raise
    value, usage = _parse(response)
    if log is not None:
        log.append({"model": MODEL, "input": usage.get("prompt_tokens", 0),
                    "output": usage.get("completion_tokens", 0),
                    "seconds": round(time.perf_counter() - started, 2)})
    used = neurons(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
    if used:
        with _LOCK:
            _record(0, used - estimate)
    if not isinstance(value, dict):
        raise LLMError("The online model did not return the requested structure.")
    if cache:
        with _LOCK:
            _write(cache, {**_read(cache), key: value})
    return value
