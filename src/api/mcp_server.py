"""car-rag 的 MCP 工具层，与 HTTP 路由共用运行注册表和响应模型。"""

from __future__ import annotations

import logging

from mcp.server.mcpserver import MCPServer

from src.api import runs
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


async def _execute(run_id: str, **kwargs) -> dict:
    """启动并等待运行；停止时显式报错，避免返回不完整结果。"""
    run = runs.start(service=_service(), run_id=run_id, **kwargs)
    result = await runs.wait(run)
    if result is None:
        raise RuntimeError(f"运行已停止 run_id={run_id}")
    return result


@server.tool()
async def ask(
    question: str,
    run_id: str,
    vehicle: Vehicle | None = None,
    required_doc_types: list[str] | None = None,
) -> AskResponse:
    """汽车手册问答：返回 answer、sources、grounded、coverage。"""
    result = await _execute(
        run_id,
        question=question,
        vehicle=vehicle.model_dump() if vehicle else None,
        required_doc_types=required_doc_types or [],
    )
    return AskResponse.model_validate(result)

#`model_dump()` （反向，模型转 dict）和`model_validate_json()` （从 JSON 字符串转换）
#`model_validate` 是 Pydantic 的类方法，作用是把一个普通字典（或类字典对象）校验并转换成对应的模型实例。
@server.tool()
async def retrieve(
    question: str,
    run_id: str,
    vehicle: Vehicle | None = None,
    top_k: int = 5,
) -> RetrieveResponse:
    """只检索不生成，返回 sources 与 vehicle_options。"""
    result = await _execute(
        run_id,
        question=question,
        vehicle=vehicle.model_dump() if vehicle else None,
        top_k=top_k,
    )
    return RetrieveResponse.model_validate(result)


@server.tool()
async def stop(run_id: str) -> StopResponse:
    """按 run_id 停止任务，返回停止后的运行状态。"""
    return StopResponse(
        run_id = run_id,
        status = await runs.cancel(run_id)
    )


@server.tool()
async def list_vehicles() -> ListVehiclesResponse:
    """列出知识库内可用车型。"""
    return ListVehiclesResponse(
        vehicles=[Vehicle.model_validate(item) for item in available_vehicles()]
    )
