"""The start-up page must carry the theme's background (no white screen while loading)."""
import asyncio
from pathlib import Path

import serve

ROOT = Path(__file__).resolve().parents[1]


def test_startup_page_is_painted_in_the_theme_colour():
    config = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    background = config.split('backgroundColor = "')[1].split('"')[0]

    async def plain_page(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": [
            (b"content-type", b"text/html"), (b"content-length", b"26")]})
        await send({"type": "http.response.body", "body": b"<html><head></head></html>"})

    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "path": "/", "headers": [(b"accept-encoding", b"gzip")]}
    asyncio.run(serve.Backdrop(plain_page)(scope, None, send))
    start, body = sent
    assert f"html,body{{background:{background}".encode() in body["body"]
    assert int(dict(start["headers"])[b"content-length"]) == len(body["body"])
