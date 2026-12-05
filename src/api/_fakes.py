"""测试用假服务：RAG_SKIP_MODEL_LOAD=1 时由 lifespan 注入，跳过数 GB 模型加载。

接口与 RAGService 的在线方法保持一致，供 MCP/鉴权契约测试使用。
"""

from __future__ import annotations

import threading


class FakeService:
    async def ask(
        self,
        question: str,
        vehicle: dict | None = None,
        required_doc_types: list[str] | None = None,
        stop_event: threading.Event | None = None,
    ) -> dict:
        return {
            "answer": "fake answer",
            "sources": [],
            "grounded": True,
            "coverage": {"found": [], "missing": []},
        }

    async def retrieve_only(
        self,
        question: str,
        vehicle: dict | None = None,
        top_k: int = 5,
        stop_event: threading.Event | None = None,
    ) -> dict:
        return {"sources": [], "vehicle_options": []}

    async def ask_stream_async(self, question: str, stop_event: threading.Event | None = None):
        yield 'data: {"type": "done"}\n\n'
