"""FastAPI 接口层"""

import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.api.rag_service import RAGService
from src.api import runs
from src.api.mcp_server import server
from src.api.schemas import (
    AskRequest,
    AskResponse,
    AskRunRequest,
    RetrieveRequest,
    RetrieveResponse,
    StopRequest,
)

ROOT = Path(__file__).resolve().parent.parent.parent
logger = logging.getLogger(__name__)

# 全局服务实例：启动时初始化，请求时复用
service: RAGService | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时加载模型，关闭前取消并收口服务内任务。"""
    global service
    logger.info("正在加载模型（embedder + reranker），首次启动需要几十秒")
    service = RAGService()
    logger.info("服务就绪")

    async with server.session_manager.run():
        try:
            yield
        finally:
            await runs.cancel_all()
            logger.info("服务关闭")

app = FastAPI(
    title="BMW 车主手册问答",
    description="基于 LlamaIndex 的 RAG 问答系统（模型/向量库可配置）",
    version="1.0",
    lifespan=lifespan,
)

# ------ 接口 ------

@app.get("/health")
def health():
    """健康检查"""
    return {"status" : "ok", "ready" : service is not None}


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRunRequest):
    """注册独立 worker 后执行问答，取消只由显式 stop 触发。"""
    if service is None:
        raise HTTPException(status_code=503, detail="服务正在启动，请稍后再试")

    try:
        run = runs.start(
            service=service,
            run_id=req.run_id,
            question=req.question,
            vehicle=req.vehicle.model_dump() if req.vehicle else None,
            required_doc_types=req.required_doc_types,
        )
    except:
        raise HTTPException(status_code=409, detail="run_id 正在运行")

    result = await runs.wait(run)
    if result is None:
        raise HTTPException(status_code=409, detail="运行已停止")
    return result


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(req: RetrieveRequest):
    """只检索不生成，供 Agent 做车型歧义探测。"""
    if service is None:
        raise HTTPException(status_code=503, detail="服务正在启动，请稍后再试")

    try:
        run = runs.start(
            service=service,
            run_id=req.run_id,
            question=req.question,
            vehicle=req.vehicle.model_dump() if req.vehicle else None,
            top_k=req.top_k,
        )
    except:
        raise HTTPException(status_code=409, detail="run_id 正在运行")

    result = await runs.wait(run)
    if result is None:
        raise HTTPException(status_code=409, detail="运行已停止")
    return result


@app.post("/ask/stop")
async def stop_ask(req: StopRequest) -> dict:
    """按 run_id 停止任务；重复停止不会重复取消 worker。"""
    return {
        "run_id": req.run_id,
        "status": await runs.cancel(req.run_id)
    }


@app.post("/ask/stream")
def ask_stream(req: AskRequest):
    """流式问答 (SSE) """
    if service is None:
        raise HTTPException(status_code=503, detail="服务正在启动")

    return StreamingResponse(
        service.ask_stream(req.question),
        media_type="text/event-stream",
    )


app.mount(
    "/mcp",
    server.streamable_http_app(
        streamable_http_path="/",
        stateless_http=True,
        json_response=True,
    ),
)

app.mount("/", StaticFiles(directory=str(ROOT / "static"), html=True), name="static")
