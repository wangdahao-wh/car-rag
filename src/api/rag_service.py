"""
RAG服务： 封装检索+重排+生成

关键：模型在【构造时】加载一次，之后所有请求复用同一个实例。
索引组合（embedding 模型 / 向量库 / chunk 变体）由 .env 决定，
与 build_index 共用同一套工厂和目录规则，保证建库/检索一致。

并发：检索/重排在有界线程池中执行，并用信号量背压（过量 → Overloaded → 503）；
stop 通过 threading.Event 协作取消检索分组；流式生成用独立线程 + asyncio.Queue 回传，
客户端断开即停。
"""

import asyncio
import functools
import json
import os
import threading
from pathlib import Path

from src.core.build_index import get_index_dir
from src.core.embedders import get_embedder
from src.core.executor import Overloaded, get_generate_executor, get_realtime_executor
from src.core.generate import generate, generate_stream, rewrite_compare_query
from src.core.query_filter import (
    available_vehicles,
    detect_companies,
    detect_models,
    detect_out_of_scope_brands,
    detect_vehicles,
    route_query,
)
from src.core.rerankers import get_reranker
from src.core.vectorstores import get_vector_store, vector_store_name

POINT_K = 20  # 点查/枚举的粗排召回数


class RAGService:
    """端到端 RAG 服务(进程内单例)"""

    def __init__(self):
        # 按 .env 当前配置加载索引（embedder 加载模型，store 加载持久化向量）
        embedder = get_embedder()
        index_dir = get_index_dir(embedder.name, vector_store_name())
        store = get_vector_store(index_dir)
        self.index = store.load(embedder)

        # 重排器由 .env 的 RERANK_MODEL 决定（bge / dashscope / none 对照组）
        self.reranker = get_reranker(top_n=5)

        # 并发控制：有界执行器 + 信号量背压
        self._search_executor = get_realtime_executor()
        self._generate_executor = get_generate_executor()
        self._search_sem = asyncio.Semaphore(int(os.getenv("SEARCH_MAX_CONCURRENT", "4")))
        self._queue_wait = float(os.getenv("SEARCH_QUEUE_WAIT", "1.0"))

    async def _run_search(self, fn, *args):
        """在有界执行器里跑同步检索，带背压（排队超时 → Overloaded）。"""
        try:
            await asyncio.wait_for(self._search_sem.acquire(), timeout=self._queue_wait)
        except asyncio.TimeoutError as exc:
            raise Overloaded("检索繁忙，请稍后再试") from exc
        loop = asyncio.get_running_loop()
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(self._search_executor, functools.partial(fn, *args)),
                timeout=60.0,
            )
        finally:
            self._search_sem.release()

    @staticmethod
    def _subject(question: str, vehicle: dict | None) -> dict:
        """确定单次检索对应的 coverage 主体。"""
        if vehicle:
            return dict(vehicle)
        vehicles = detect_vehicles(question)
        return vehicles[0] if vehicles else {}

    def _retrieve_groups(
        self,
        question: str,
        vehicle: dict | None = None,
        required_doc_types: list[str] | None = None,
        stop_event: threading.Event | None = None,
    ) -> list[dict]:
        """按子问题保留检索分组，供对比题逐主体计算 coverage。"""
        out_of_scope_brands = detect_out_of_scope_brands(question)
        if not detect_companies(question) and not detect_models(question):
            if out_of_scope_brands:
                return []

        if stop_event is not None and stop_event.is_set():
            return []

        required_doc_types = required_doc_types or []
        route = route_query(question, vehicle, required_doc_types)
        if route["intent"] == "compare":
            groups = self._retrieve_compare(question, required_doc_types, stop_event)
        else:
            retriever = self.index.as_retriever(similarity_top_k=POINT_K, filters=route["filters"])
            nodes = retriever.retrieve(route["query"])
            if stop_event is not None and stop_event.is_set():
                return []
            nodes = self.reranker.postprocess_nodes(nodes, query_str=route["query"])
            groups = [{"query": route["query"], "subject": self._subject(question, vehicle), "nodes": nodes}]

        # 混合库内外主体时保留库内检索结果，并显式记录库外品牌缺失
        groups.extend(
            {"query": question, "subject": {"brand": brand, "model": ""}, "nodes": []}
            for brand in out_of_scope_brands
        )
        return groups

    def _retrieve_compare(
        self,
        question: str,
        required_doc_types: list[str] | None = None,
        stop_event: threading.Event | None = None,
    ) -> list[dict]:
        """对比题拆成单车型子问题，每组独立路由和重排。"""
        subs = rewrite_compare_query(question, detect_models(question), detect_companies(question))
        groups = []
        for sub in subs:
            if stop_event is not None and stop_event.is_set():
                break
            route = route_query(sub, required_doc_types=required_doc_types)
            nodes = self.index.as_retriever(
                similarity_top_k=POINT_K, filters=route["filters"]
            ).retrieve(route["query"])
            nodes = self.reranker.postprocess_nodes(nodes, query_str=route["query"])
            groups.append({"query": sub, "subject": self._subject(sub, None), "nodes": nodes})
        return groups

    def _retrieve(self, question: str, vehicle: dict | None = None) -> list:
        """检索 + 重排；流式接口使用平铺节点，对比分组由调用方需要时保留。"""
        return [
            node
            for group in self._retrieve_groups(question, vehicle)
            for node in group["nodes"]
        ]

    @staticmethod
    def _source(node) -> dict:
        metadata = node.node.metadata
        doc_type = metadata.get("doc_type", "")
        return {
            "brand": metadata.get("company", ""),
            "model": metadata.get("model", ""),
            "doc_type": doc_type,
            "is_table": doc_type == "配置表",
            "page": metadata["page"],
            "chapter": metadata.get("chapter", ""),
            "section": metadata.get("section", ""),
            "score": float(node.score) if node.score is not None else None,
            "text": node.node.text[:100],
        }

    @staticmethod
    def _coverage(groups: list[dict], required_doc_types: list[str]) -> dict:
        """按主体和所需文档类型判定命中，配置表不能冒充用户手册。"""
        required = set(required_doc_types)
        found = []
        missing = []
        seen = set()
        for group in groups:
            subject = group["subject"]
            if not subject:
                continue
            key = (subject.get("brand", ""), subject.get("model", ""))
            if key in seen:
                continue
            seen.add(key)
            nodes = [
                node for node in group["nodes"]
                if not required or node.node.metadata.get("doc_type", "") in required
            ]
            item = {"brand": key[0], "model": key[1]}
            (found if nodes else missing).append(item)
        return {"found": found, "missing": missing}

    async def retrieve_only(
        self,
        question: str,
        vehicle: dict | None = None,
        top_k: int = 5,
        stop_event: threading.Event | None = None,
    ) -> dict:
        """只检索不生成，供车型歧义探测使用。"""
        groups = await self._run_search(self._retrieve_groups, question, vehicle, None, stop_event)
        sources = [
            self._source(node)
            for group in groups
            for node in group["nodes"]
        ]
        return {
            "sources": sources[:top_k],
            "vehicle_options": available_vehicles(),
        }

    async def ask(
        self,
        question: str,
        vehicle: dict | None = None,
        required_doc_types: list[str] | None = None,
        stop_event: threading.Event | None = None,
    ) -> dict:
        """完整回答：检索在有界执行器里可背压/协作取消，生成请求可异步取消。"""
        required_doc_types = required_doc_types or []
        groups = await self._run_search(
            self._retrieve_groups, question, vehicle, required_doc_types, stop_event
        )
        if stop_event is not None and stop_event.is_set():
            # 停止请求已到达：不再生成，交由 runs 层收口为 stopped
            raise asyncio.CancelledError()
        nodes = [node for group in groups for node in group["nodes"]]
        answer = await generate(question, nodes)
        sources = [self._source(node) for node in nodes]
        required = set(required_doc_types)
        grounded = any(
            not required or source["doc_type"] in required
            for source in sources
        )
        return {
            "answer": answer,
            "sources": sources,
            "grounded": grounded,
            "coverage": self._coverage(groups, required_doc_types),
        }

    async def ask_stream_async(self, question: str, stop_event: threading.Event | None = None):
        """异步流式问答（SSE）：检索在线程池、生成在独立线程经队列回传，断开即停。"""
        if stop_event is None:
            stop_event = threading.Event()

        nodes = await self._run_search(self._retrieve, question)

        sources = [
            {
                "page": n.node.metadata["page"],
                "chapter": n.node.metadata.get("chapter", ""),
                "section": n.node.metadata.get("section", ""),
            }
            for n in nodes
        ]
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources}, ensure_ascii=False)}\n\n"

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        done = object()

        def _producer() -> None:
            try:
                for token in generate_stream(question, nodes):
                    if stop_event.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, token)
            except Exception as exc:  # noqa: BLE001 - 传给消费端再抛出
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, done)

        loop.run_in_executor(self._generate_executor, _producer)
        try:
            while True:
                item = await queue.get()
                if item is done:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield f"data: {json.dumps({'type': 'token', 'text': item}, ensure_ascii=False)}\n\n"
        finally:
            # 客户端断开或异常：通知生成线程停下
            stop_event.set()
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    def ask_stream(self, question: str):
        """同步流式问答（保留兼容；路由使用 ask_stream_async）。"""
        nodes = self._retrieve(question)

        sources = [
            {
                "page": n.node.metadata["page"],
                "chapter": n.node.metadata.get("chapter", ""),
                "section": n.node.metadata.get("section", ""),
            }
            for n in nodes
        ]
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources}, ensure_ascii=False)}\n\n"

        for token in generate_stream(question, nodes):
            yield f"data: {json.dumps({'type': 'token', 'text': token}, ensure_ascii=False)}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"
