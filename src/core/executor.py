"""实时检索/生成的线程池与过载信号。

- 有界线程池 + 信号量（在 RAGService 内）做背压，避免 LAN 并发打满默认线程池。
- Overloaded 由 API 层映射为 503（检索繁忙）。
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

_search_executor: ThreadPoolExecutor | None = None
_generate_executor: ThreadPoolExecutor | None = None


class Overloaded(Exception):
    """并发超出容量。"""


def get_realtime_executor() -> ThreadPoolExecutor:
    global _search_executor
    if _search_executor is None:
        workers = int(os.getenv("SEARCH_EXECUTOR_WORKERS", "4"))
        _search_executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="rag-search"
        )
    return _search_executor


def get_generate_executor() -> ThreadPoolExecutor:
    global _generate_executor
    if _generate_executor is None:
        workers = int(os.getenv("GENERATE_EXECUTOR_WORKERS", "4"))
        _generate_executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="rag-gen"
        )
    return _generate_executor


def shutdown_executors() -> None:
    global _search_executor, _generate_executor
    for ex in (_search_executor, _generate_executor):
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)
    _search_executor = None
    _generate_executor = None
