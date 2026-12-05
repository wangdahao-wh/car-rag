"""car-rag 的 MCP 工具层，与 HTTP 路由共用运行注册表和响应模型。

调用方身份：工具通过 `ctx: Context` 拿到请求头（ctx.headers），用 Bearer token 解析
client_id，作为 run 的所有者；stop 时校验所有权。
"""

from __future__ import annotations

import logging

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.context import Context

from src.api import runs
from src.api.auth import resolve_caller
from src.api.schemas import (
    AskResponse,
    ListVehiclesResponse,
    RetrieveResponse,
    StopResponse,
    Vehicle,
)
from src.core.query_filter import available_vehicles

logger = logging.getLogger(__name__)

server = MCPServer("car-rag")


def _service():
    from src.api.main import service

    if service is None:
        raise RuntimeError("RAG 服务尚未就绪")
    return service


async def _execute(ctx: Context, run_id: str, *, kind: str, **kwargs) -> dict:
    """启动并等待运行；停止时显式报错，避免返回不完整结果。"""
    caller = resolve_caller(ctx.headers)
    run = await runs.start(service=_service(), run_id=run_id, owner=caller, kind=kind, **kwargs)
    result = await runs.wait(run)
    if result is None:
        raise RuntimeError(f"运行已停止 run_id={run_id}")
    return result


@server.tool()
async def ask(
    ctx: Context,
    question: str,
    run_id: str,
    vehicle: Vehicle | None = None,
    required_doc_types: list[str] | None = None,
) -> AskResponse:
    """汽车手册问答：返回 answer、sources、grounded、coverage。"""
    result = await _execute(
        ctx,
        run_id,
        kind="ask",
        question=question,
        vehicle=vehicle.model_dump() if vehicle else None,
        required_doc_types=required_doc_types or [],
    )
    return AskResponse.model_validate(result)


@server.tool()
async def retrieve(
    ctx: Context,
    question: str,
    run_id: str,
    vehicle: Vehicle | None = None,
    top_k: int = 5,
) -> RetrieveResponse:
    """只检索不生成，返回 sources 与 vehicle_options。"""
    result = await _execute(
        ctx,
        run_id,
        kind="retrieve",
        question=question,
        vehicle=vehicle.model_dump() if vehicle else None,
        top_k=top_k,
    )
    return RetrieveResponse.model_validate(result)


@server.tool()
async def stop(ctx: Context, run_id: str) -> StopResponse:
    """按 run_id 停止任务，返回停止后的运行状态；非所有者会被拒绝。"""
    caller = resolve_caller(ctx.headers)
    try:
        status = await runs.cancel(run_id, requester=caller)
    except runs.NotRunOwner as exc:
        raise ValueError(f"forbidden: run_id {run_id} 不属于当前调用者") from exc
    return StopResponse(run_id=run_id, status=status)


@server.tool()
async def list_vehicles() -> ListVehiclesResponse:
    """列出知识库内可用车型。"""
    return ListVehiclesResponse(
        vehicles=[Vehicle.model_validate(item) for item in available_vehicles()]
    )
