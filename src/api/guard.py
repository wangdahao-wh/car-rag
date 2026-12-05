"""单 worker / 单进程守卫。

本服务依赖进程内 runs 注册表（dict + asyncio.Task）实现 run_id 去重与 stop；
多 worker / 多进程会各持一份独立状态，导致 stop 跨进程失效、run_id 去重静默失效。
"""

from __future__ import annotations

import os


def assert_single_worker() -> None:
    for name in ("WEB_CONCURRENCY", "UVICORN_WORKERS"):
        raw = os.getenv(name)
        if raw and raw.strip().isdigit() and int(raw) > 1:
            raise RuntimeError(
                f"{name}={raw}：本服务依赖进程内 runs 注册表，必须单 worker/单进程运行。"
                "请使用 --workers 1 或移除多 worker 配置。"
            )
