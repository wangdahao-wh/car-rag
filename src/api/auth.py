"""Bearer token 鉴权：纯 ASGI 中间件（覆盖 HTTP 路由与挂载的 /mcp）+ MCP 工具内校验。

设计：
- 生产用 MCP_TOKENS（`clientA:tokA,clientB:tokB`）配置静态 token；单 token 形式记为 default。
- 未配置 token 时中间件放行（本地开发），调用者身份统一为 "anonymous"。
- 受保护路径以 /mcp、/ask、/retrieve 开头；健康/就绪/文档/静态资源放行。
- MCP 工具内用 ctx.headers 重新解析 token → client_id，用于 run 所有权校验。
"""

from __future__ import annotations

import logging
import os
from contextvars import ContextVar
from typing import Mapping

logger = logging.getLogger(__name__)

# 只对这些前缀要求鉴权（健康/文档/静态页面放行）
_PROTECTED_PREFIXES = ("/mcp", "/ask", "/retrieve")
_current_client: ContextVar[str | None] = ContextVar("client_id", default=None)


class AuthError(Exception):
    """鉴权失败（token 缺失/非法）。"""


def _extract_bearer(headers: Mapping[str, str] | None) -> str | None:
    if not headers:
        return None
    raw = None
    for k, v in headers.items():
        if k.lower() == "authorization":
            raw = v
            break
    if not raw:
        return None
    parts = raw.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


class TokenRegistry:
    """token -> client_id。格式 `clientA:tokA,clientB:tokB`。"""

    def __init__(self, raw: str | None = None):
        self._by_token: dict[str, str] = {}
        if raw:
            for part in raw.split(","):
                part = part.strip()
                if not part:
                    continue
                if ":" in part:
                    cid, tok = part.split(":", 1)
                    self._by_token[tok.strip()] = cid.strip()
                else:
                    self._by_token[part] = "default"

    @classmethod
    def from_env(cls) -> "TokenRegistry":
        return cls(os.getenv("MCP_TOKENS"))

    @property
    def enabled(self) -> bool:
        return bool(self._by_token)

    def resolve_token(self, token: str | None) -> str:
        if not token:
            raise AuthError("缺少 token")
        cid = self._by_token.get(token)
        if cid is None:
            raise AuthError("token 无效")
        return cid

    def resolve_headers(self, headers: Mapping[str, str] | None) -> str:
        return self.resolve_token(_extract_bearer(headers))


_registry: TokenRegistry | None = None


def registry() -> TokenRegistry:
    """惰性读取环境变量，避免 import 早于 .env 加载。"""
    global _registry
    if _registry is None:
        _registry = TokenRegistry.from_env()
    return _registry


def configure(reg: TokenRegistry) -> None:
    global _registry
    _registry = reg


def get_client_id() -> str:
    """HTTP 路由：返回中间件已校验的 client_id；未启用鉴权时返回 anonymous。"""
    if not registry().enabled:
        return "anonymous"
    cid = _current_client.get()
    if cid is None:
        raise AuthError("未鉴权")
    return cid


def resolve_caller(headers: Mapping[str, str] | None) -> str:
    """MCP 工具：用 ctx.headers 解析 client_id；未启用鉴权时返回 anonymous。"""
    reg = registry()
    if not reg.enabled:
        return "anonymous"
    return reg.resolve_headers(headers)


class BearerAuthMiddleware:
    """对受保护前缀校验 Authorization: Bearer <token>。

    纯 ASGI 实现：不缓冲响应体，兼容 streamable-http 挂载与 SSE 流式。
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)

        reg = registry()
        path = scope.get("path", "")
        if not reg.enabled or not any(path.startswith(p) for p in _PROTECTED_PREFIXES):
            return await self.app(scope, receive, send)

        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", [])
        }
        try:
            cid = reg.resolve_headers(headers)
        except AuthError as exc:
            await _send_401(send, str(exc))
            return

        token = _current_client.set(cid)
        state = scope.setdefault("state", {})
        if isinstance(state, dict):
            state["client_id"] = cid
        try:
            await self.app(scope, receive, send)
        finally:
            _current_client.reset(token)


async def _send_401(send, detail: str) -> None:
    body = ('{"detail":"unauthorized: ' + detail + '"}').encode()
    await send({
        "type": "http.response.start",
        "status": 401,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
    })
    await send({"type": "http.response.body", "body": body})
