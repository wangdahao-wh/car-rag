"""统一日志：行内注入 request_id、脱敏 Bearer token；附带 RequestID 中间件。"""

from __future__ import annotations

import logging
import os
import re
import sys
import uuid
from contextvars import ContextVar

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
_REDACT = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{4,}", re.IGNORECASE)


def current_request_id() -> str | None:
    return _request_id.get()


class _ContextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        text = _REDACT.sub(r"\1***", super().format(record))
        rid = _request_id.get()
        return f"req={rid} {text}" if rid else text


def setup_logging(level: str | None = None) -> None:
    lvl = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_ContextFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(lvl)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers[:] = [handler]
        lg.propagate = False


class RequestIDMiddleware:
    """透传或生成 X-Request-ID，写入 ContextVar 并回写响应头（纯 ASGI）。"""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)

        rid = None
        for k, v in scope.get("headers", []):
            if k.decode("latin-1").lower() == "x-request-id":
                rid = v.decode("latin-1")
                break
        if not rid:
            rid = uuid.uuid4().hex[:16]

        token = _request_id.set(rid)
        state = scope.setdefault("state", {})
        if isinstance(state, dict):
            state["request_id"] = rid

        async def _send(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append(
                    (b"x-request-id", rid.encode("latin-1"))
                )
            await send(message)

        try:
            await self.app(scope, receive, _send)
        finally:
            _request_id.reset(token)
