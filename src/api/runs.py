from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class AskRun:
    run_id: str
    status: str = "running"
    task: asyncio.Task | None = None
    stop_requested: bool = False

class RunConflict(Exception):
    """同一 run_id 正在运行。"""

runs: dict[str, AskRun] = {}

def start(
    *,
    service,
    run_id: str,
    question: str,
    vehicle: dict | None = None,
    required_doc_types: list[str] | None = None,
    top_k: int | None = None,
) -> AskRun:
    current = runs.get(run_id)
    if current and current.status in {"running", "stopping"}:
        raise RunConflict(run_id)
    run = AskRun(run_id=run_id)
    runs[run_id] = run
    run.task = asyncio.create_task(
        _work(run, service, question, vehicle, required_doc_types, top_k)
    )
    logger.info("rag run registered run_id = %s", run_id)
    return run

async def _work(
    run: AskRun,
    service,
    question: str,
    vehicle: dict | None,
    required_doc_types: list[str] | None,
    top_k: int | None,
) -> dict | None:
    try:
        if top_k is not None:
            result = await service.retrieve_only(question, vehicle, top_k)
        else:
            result = await service.ask(question, vehicle, required_doc_types or [])

        if run.stop_requested:
            run.status = "stopped"
            logger.info("rag run stopped run_id = %s", run.run_id)
            return None
        run.status = "completed"
        logger.info("rag run completed run_id = %s", run.run_id)
        return result
    except asyncio.CancelledError:
        run.status = "stopped"
        logger.info("rag run stopped run_id = %s", run.run_id)
        return None
    except Exception:
        run.status = "failed"
        logger.exception("rag run failed run_id = %s", run.run_id)
        raise

async def wait(run: AskRun) -> dict | None:
    """等待结束，被停止时返回 None"""
    try:
        result = await asyncio.shield(run.task)
    except asyncio.CancelledError:
        if not run.stop_requested:
            raise
        run.status = "stopped"
        return None
    if run.status == "stopped":
        return None
    return result

async def cancel_all() -> None:
    """服务关闭，取消所有活跃任务"""
    active = [r for r in runs.values() if r.status in ["running", "stopping"]]
    for run in active:
        if not run.stop_requested:
            run.stop_requested = True
            run.status = "stopping"
            if run.task is not None:
                run.task.cancel()
    tasks = [r.task for r in active if r.task is not None]
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)

async def cancel(run_id: str) -> str:
    """按 run_id 停止任务，并等待运行状态收口。"""
    run = runs.get(run_id)
    if run is None or run.status == "failed":
        return "not_running"

    if run.status in {"running", "stopping"}:
        if not run.stop_requested:
            run.stop_requested = True
            run.status = "stopping"
            if run.task is not None:
                run.task.cancel()
            logging.info("rag stop requested run_id = %s", run.run_id)

        if run.task is not None:
            try:
                await asyncio.shield(run.task)
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

            # 首次调度前取消时，_work 不会执行，由这里完成收口
            if run.task.cancelled():
                run.status = "stopped"

    return run.status
