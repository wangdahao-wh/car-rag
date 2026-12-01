"""
RAG服务： 封装检索+重排+生成

关键：模型在【构造时】加载一次，之后所有请求复用同一个实例。
索引组合（embedding 模型 / 向量库 / chunk 变体）由 .env 决定，
与 build_index 共用同一套工厂和目录规则，保证建库/检索一致。
"""

import asyncio
from pathlib import Path

from src.core.build_index import get_index_dir
from src.core.embedders import get_embedder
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
    ) -> list[dict]:
        """按子问题保留检索分组，供对比题逐主体计算 coverage。"""
        out_of_scope_brands = detect_out_of_scope_brands(question)
        if not detect_companies(question) and not detect_models(question):
            if out_of_scope_brands:
                return []

        required_doc_types = required_doc_types or []
        route = route_query(question, vehicle, required_doc_types)
        if route["intent"] == "compare":
            groups = self._retrieve_compare(question, required_doc_types)
        else:
            retriever = self.index.as_retriever(similarity_top_k=POINT_K, filters=route["filters"])
            nodes = retriever.retrieve(route["query"])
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
    ) -> list[dict]:
        """对比题拆成单车型子问题，每组独立路由和重排。"""
        subs = rewrite_compare_query(question, detect_models(question), detect_companies(question))
        groups = []
        for sub in subs:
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
    ) -> dict:
        """只检索不生成，供车型歧义探测使用。"""
        groups = await asyncio.wait_for(
            asyncio.to_thread(self._retrieve_groups, question, vehicle),
            timeout=60.0,
        )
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
    ) -> dict:
        """完整回答：检索和重排可逻辑取消，生成请求可异步取消。"""
        required_doc_types = required_doc_types or []
        groups = await asyncio.wait_for(
            asyncio.to_thread(self._retrieve_groups, question, vehicle, required_doc_types),
            timeout=60.0,
        )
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

    def ask_stream(self, question: str):
        """流式问答： yield SSE 格式的字符串"""
        import json

        nodes = self._retrieve(question)

        sources = [
            {
                "page" : n.node.metadata["page"],
                "chapter" : n.node.metadata.get("chapter", ""),
                "section" : n.node.metadata.get("section", ""),
            }
            for n in nodes
        ]
        # ② 先把【引用来源】发出去（用户在等答案时就能看到出处）
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources}, ensure_ascii=False)}\n\n"

        for token in generate_stream(question, nodes):
            yield f"data: {json.dumps({'type':'token', 'text': token}, ensure_ascii=False)}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"