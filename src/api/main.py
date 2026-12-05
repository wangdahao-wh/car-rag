"""FastAPI 接口层"""

import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from mcp.server.transport_security import TransportSecuritySettings

from src.api.rag_service import RAGService
from src.core.executor import Overloaded, shutdown_executors
from src.api import auth, guard, runs
from src.api.auth import BearerAuthMiddleware, get_client_id
from src.api.mcp_server import server
from src.logging_setup import RequestIDMiddleware, setup_logging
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

setup_logging()

# 全局服务实例：启动时初始化，请求时复用
service: RAGService | None = None


def _transport_security() -> TransportSecuritySettings:
    """Host/Origin 白名单。

    注意 SDK 的匹配只支持「精确值」或「host:* 前缀」，`*` 不是通配符。
    因此：未显式配置 MCP_ALLOWED_HOSTS（空或 "*"）时**关闭** DNS rebinding 保护
    （放行任意 Host，LAN 开箱可用，靠 Bearer token 鉴权兜底）；显式配置具体
    `host:port`（可用 host:*）时**开启**严格白名单。
    """
    raw = (os.getenv("MCP_ALLOWED_HOSTS") or "").strip()
    if raw in ("", "*"):
        protection = False
        hosts: list[str] = []
    else:
        protection = True
        hosts = [x.strip() for x in raw.split(",") if x.strip()]

    raw_o = (os.getenv("MCP_ALLOWED_ORIGINS") or "").strip()
    origins = [] if raw_o in ("", "*") else [x.strip() for x in raw_o.split(",") if x.strip()]

    return TransportSecuritySettings(
        enable_dns_rebinding_protection=protection,
        allowed_hosts=hosts,
        allowed_origins=origins,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时加载模型，关闭前取消并收口服务内任务。"""
    global service
    guard.assert_single_worker()
    if not auth.registry().enabled:
        logger.warning("MCP_TOKENS 未配置：鉴权已关闭，仅建议本地/可信网络使用；生产请设置 MCP_TOKENS")
    if os.getenv("RAG_SKIP_MODEL_LOAD") == "1":
        # 测试接缝：注入假服务，跳过数 GB 模型加载
        from src.api._fakes import FakeService
        service = FakeService()
        logger.info("已跳过模型加载（RAG_SKIP_MODEL_LOAD=1），使用 FakeService")
    else:
        logger.info("正在加载模型（embedder + reranker），首次启动需要几十秒")
        service = RAGService()
    logger.info("服务就绪 pid=%s", os.getpid())

    async with server.session_manager.run():
        try:
            yield
        finally:
            await runs.cancel_all()
            shutdown_executors()
            logger.info("服务关闭")


app = FastAPI(
    title="BMW 车主手册问答",
    description="基于 LlamaIndex 的 RAG 问答系统（模型/向量库可配置）",
    version="1.0",
    lifespan=lifespan,
)

# Bearer 鉴权：覆盖 /mcp 与 /ask、/retrieve（健康/文档/静态放行）
app.add_middleware(BearerAuthMiddleware)
app.add_middleware(RequestIDMiddleware)

# 可选 CORS：仅当配置了 CORS_ALLOW_ORIGINS（逗号分隔）时启用（浏览器跨域客户端用）
_cors_origins = (os.getenv("CORS_ALLOW_ORIGINS") or "").strip()
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in _cors_origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )


@app.exception_handler(Exception)
async def _unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
    """兜底：未预期异常返回 500，不向客户端泄露堆栈。"""
    logger.exception("unhandled error path=%s", request.url.path)
    return JSONResponse({"detail": "internal error"}, status_code=500)


@app.exception_handler(Overloaded)
async def _overloaded(request: Request, exc: Overloaded) -> JSONResponse:
    """检索并发超出容量 → 503（背压）。"""
    logger.warning("overloaded path=%s", request.url.path)
    return JSONResponse({"detail": "检索繁忙，请稍后再试"}, status_code=503)


# ------ 接口 ------

@app.get("/health")
def health():
    """存活检查：进程在即 ok。"""
    return {"status": "ok", "mcp": "up", "ready": service is not None, "pid": os.getpid(), "worker": 1}


@app.get("/ready")
def ready():
    """就绪检查：模型与向量库已加载（构造完成）才 200。"""
    if service is None:
        return JSONResponse({"ready": False}, status_code=503)
    return {"ready": True, "pid": os.getpid()}


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRunRequest):
    """注册独立 worker 后执行问答，取消只由显式 stop 触发。"""
    if service is None:
        raise HTTPException(status_code=503, detail="服务正在启动，请稍后再试")

    try:
        run = await runs.start(
            service=service,
            run_id=req.run_id,
            owner=get_client_id(),
            kind="ask",
            question=req.question,
            vehicle=req.vehicle.model_dump() if req.vehicle else None,
            required_doc_types=req.required_doc_types,
        )
    except runs.RunConflict:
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
        run = await runs.start(
            service=service,
            run_id=req.run_id,
            owner=get_client_id(),
            kind="retrieve",
            question=req.question,
            vehicle=req.vehicle.model_dump() if req.vehicle else None,
            top_k=req.top_k,
        )
    except runs.RunConflict:
        raise HTTPException(status_code=409, detail="run_id 正在运行")

    result = await runs.wait(run)
    if result is None:
        raise HTTPException(status_code=409, detail="运行已停止")
    return result


@app.post("/ask/stop")
async def stop_ask(req: StopRequest) -> dict:
    """按 run_id 停止任务；非所有者返回 403。"""
    try:
        status = await runs.cancel(req.run_id, requester=get_client_id())
    except runs.NotRunOwner:
        raise HTTPException(status_code=403, detail="run_id 不属于当前调用者")
    return {"run_id": req.run_id, "status": status}


@app.post("/ask/stream")
async def ask_stream(req: AskRequest):
    """流式问答 (SSE)：异步生成，检索走线程池、生成线程经队列回传，断开即停。"""
    if service is None:
        raise HTTPException(status_code=503, detail="服务正在启动")

    return StreamingResponse(
        service.ask_stream_async(req.question),
        media_type="text/event-stream",
    )


app.mount(
    "/mcp",
    server.streamable_http_app(
        streamable_http_path="/",
        stateless_http=True,
        json_response=True,
        transport_security=_transport_security(),
        max_request_body_size=int(os.getenv("MCP_MAX_BODY_BYTES", "4194304")),
    ),
)

app.mount("/", StaticFiles(directory=str(ROOT / "static"), html=True), name="static")
