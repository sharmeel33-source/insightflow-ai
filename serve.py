"""Start the app with `streamlit run serve.py`.

It is `app.py`, plus one thing: Streamlit's start-up page is white until the app's scripts
have loaded, so the theme's background is written into that page before it is sent.
"""
import streamlit as st
from starlette.middleware import Middleware

BACKDROP = (b'<meta name="color-scheme" content="dark"><style>'
            b'html,body{background:#0a2569;color:#d9ecff}'
            b'.stApp{background-color:#0a2569 !important}'
            b'[data-testid="stHeader"]{background-color:#0a2569}'
            b'[data-testid="stSkeleton"]{background:#06143c}'
            b'</style></head>')


class Backdrop:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http" or "/static/" in path or "/_stcore/" in path or "/media/" in path:
            return await self.app(scope, receive, send)
        # ask for the page uncompressed and whole, so it can be edited
        drop = {b"accept-encoding", b"if-none-match", b"if-modified-since", b"range"}
        scope = {**scope, "headers": [h for h in scope["headers"] if h[0].lower() not in drop],
                 "extensions": {}}
        start, body = {}, bytearray()

        async def edit(message):
            if message["type"] == "http.response.start":
                start.update(message)
                return
            body.extend(message.get("body", b""))
            if message.get("more_body"):
                return
            content = bytes(body)
            headers = list(start["headers"])
            if dict(headers).get(b"content-type", b"").startswith(b"text/html"):
                content = content.replace(b"</head>", BACKDROP, 1)
                headers = [h for h in headers if h[0].lower() != b"content-length"]
                headers.append((b"content-length", str(len(content)).encode()))
            await send({**start, "headers": headers})
            await send({"type": "http.response.body", "body": content})

        await self.app(scope, receive, edit)


app = st.App("app.py", middleware=[Middleware(Backdrop)])
