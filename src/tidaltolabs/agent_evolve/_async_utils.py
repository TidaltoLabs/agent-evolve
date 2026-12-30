"""同步/异步端口统一调度辅助函数（零三方依赖）。"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable
from typing import TypeVar

T = TypeVar("T")


async def maybe_await(value: T | Awaitable[T]) -> T:
    """统一调度同步返回值或异步可等待对象，支持窄端口双模实现。"""
    if inspect.isawaitable(value):
        return await value
    return value


_maybe_await = maybe_await

__all__ = ["_maybe_await", "maybe_await"]
