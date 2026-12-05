"""MCP / 鉴权契约测试（无需加载模型：RAG_SKIP_MODEL_LOAD=1）。

覆盖：存活/就绪、/ask 与 /mcp 的 401（无/错 token）、正确 token 200、MCP initialize 握手。
可 `pytest` 运行，也可 `python test/test_mcp_contract.py` 直接运行。
"""

import os

os.environ.setdefault("RAG_SKIP_MODEL_LOAD", "1")
os.environ["MCP_TOKENS"] = "A:tokA,B:tokB"

_INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "contract-test", "version": "0"},
    },
}
_SSE = {"Accept": "application/json, text/event-stream"}


def run() -> None:
    from starlette.testclient import TestClient

    from src.api.main import app

    with TestClient(app) as c:
        # 存活/就绪
        assert c.get("/health").json()["worker"] == 1
        assert c.get("/ready").status_code == 200

        # /ask：无 token / 错 token → 401
        assert c.post("/ask", json={"question": "胎压", "run_id": "r1"}).status_code == 401
        assert (
            c.post(
                "/ask",
                json={"question": "胎压", "run_id": "r2"},
                headers={"Authorization": "Bearer bad"},
            ).status_code
            == 401
        )
        # /ask：正确 token → 200
        ok = c.post(
            "/ask",
            json={"question": "胎压", "run_id": "r3"},
            headers={"Authorization": "Bearer tokA"},
        )
        assert ok.status_code == 200, ok.text

        # /mcp：无 token → 401
        assert c.post("/mcp/", json=_INIT, headers=_SSE).status_code == 401
        # /mcp：正确 token → 200（initialize 握手）
        r = c.post("/mcp/", json=_INIT, headers={**_SSE, "Authorization": "Bearer tokA"})
        assert r.status_code == 200, r.text

    print("contract OK")


def test_contract() -> None:
    run()


if __name__ == "__main__":
    run()
