from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# 终态 run 保留时长与总条目上限（防止长跑内存泄漏）
_RUN_RETENTION = float(os.getenv("RUN_RETENTION_SECONDS", "600"))
_RUN_MAX = int(os.getenv("RUN_MAX_ENTRIES", "1000"))
_TERMINAL = {"completed", "failed", "stopped"}


@dataclass
class AskRun:
    run_id: str
    owner: str = "anonymous"
    kind: str = "ask"          # "ask" | "retrieve"
    question: str = ""
    vehicle: dict | None = None
    required_doc_types: list[str] | None = None
    top_k: int | None = None
    status: str = "running"
    task: asyncio.Task | None = None
    stop_requested: bool = False
    stop_event: threading.Event | None = None
    finished_at: float | None = None


class RunConflict(Exception):
    """同一 run_id 正在运行（不同调用者或不同请求）。"""


class NotRunOwner(Exception):
    """调用者不是该 run 的所有者。"""


runs: dict[str, AskRun] = {}
_lock = asyncio.Lock()


def _finish(run: AskRun, status: str) -> None:
    run.status = status
    run.finished_at = time.monotonic()


def _purge_locked() -> None:
    """持锁状态下清理终态 run：先按 TTL，再按容量上限。"""
    now = time.monotonic()
    for rid in list(runs):
        r = runs[rid]
        if r.status in _TERMINAL and r.finished_at is not None and now - r.finished_at >= _RUN_RETENTION:
            runs.pop(rid, None)
    if len(runs) > _RUN_MAX:
        terminal = sorted(
            (r for r in runs.values() if r.status in _TERMINAL),
            key=lambda r: r.finished_at or 0.0,
        )
        for r in terminal:
            if len(runs) <= _RUN_MAX:
                break
            runs.pop(r.run_id, None)


async def start(
    *,
    service,
    run_id: str,
    owner: str = "anonymous",
    kind: str = "ask",
    question: str,
    vehicle: dict | None = None,
    required_doc_types: list[str] | None = None,
    top_k: int | None = None,
) -> AskRun:
    async with _lock:
        _purge_locked()
        req_docs = sorted(required_doc_types or [])
        current = runs.get(run_id)
        if current is not None and current.status in {"running", "stopping"}:
            # 同调用者 + 同请求（含车型/文档类型/top_k）→ 幂等 join，便于客户端安全重试
            if (
                current.owner == owner
                and current.kind == kind
                and current.question == question
                and (current.vehicle or {}) == (vehicle or {})
                and sorted(current.required_doc_types or []) == req_docs
                and current.top_k == top_k
            ):
                logger.info("rag run join run_id = %s owner = %s", run_id, owner)
                return current
            raise RunConflict(run_id)

        run = AskRun(
            run_id=run_id,
            owner=owner,
            kind=kind,
            question=question,
            vehicle=vehicle,
            required_doc_types=req_docs,
            top_k=top_k,
        )
        run.stop_event = threading.Event()
        runs[run_id] = run
        run.task = asyncio.create_task(
            _work(run, service, question, vehicle, required_doc_types, top_k)
        )
        logger.info("rag run registered run_id = %s owner = %s", run_id, owner)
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
            result = await service.retrieve_only(question, vehicle, top_k, stop_event=run.stop_event)
        else:
            result = await service.ask(
                question, vehicle, required_doc_types or [], stop_event=run.stop_event
            )

        if run.stop_requested:
            _finish(run, "stopped")
            logger.info("rag run stopped run_id = %s", run.run_id)
            return None
        _finish(run, "completed")
        logger.info("rag run completed run_id = %s", run.run_id)
        return result
    except asyncio.CancelledError:
        _finish(run, "stopped")
        logger.info("rag run stopped run_id = %s", run.run_id)
        return None
    except Exception:
        _finish(run, "failed")
        logger.exception("rag run failed run_id = %s", run.run_id)
        raise


async def wait(run: AskRun) -> dict | None:
    """等待结束，被停止时返回 None"""
    try:
        result = await asyncio.shield(run.task)
    except asyncio.CancelledError:
        if not run.stop_requested:
            raise
        _finish(run, "stopped")
        return None
    if run.status == "stopped":
        return None
    return result


def _request_stop(run: AskRun) -> None:
    run.stop_requested = True
    run.status = "stopping"
    if run.stop_event is not None:
        run.stop_event.set()
    if run.task is not None:
        run.task.cancel()


async def cancel_all() -> None:
    """服务关闭，取消所有活跃任务"""
    active = [r for r in runs.values() if r.status in ["running", "stopping"]]
    for run in active:
        if not run.stop_requested:
            _request_stop(run)
    tasks = [r.task for r in active if r.task is not None]
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


async def cancel(run_id: str, requester: str | None = None) -> str:
    """按 run_id 停止任务，并等待运行状态收口。

    requester 非空时校验所有者（LAN 多客户端下防止停他人任务）。
    """
    run = runs.get(run_id)
    if run is None or run.status == "failed":
        return "not_running"

    if requester is not None and run.owner != requester:
        raise NotRunOwner(run_id)

    if run.status in {"running", "stopping"}:
        if not run.stop_requested:
            _request_stop(run)
            logger.info("rag stop requested run_id = %s", run.run_id)

        if run.task is not None:
            try:
                await asyncio.shield(run.task)
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

            # 首次调度前取消时，_work 不会执行，由这里完成收口
            if run.task.cancelled():
                _finish(run, "stopped")

    return run.status
