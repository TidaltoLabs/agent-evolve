"""Markdown 闭合代码围栏行惰性索引（基于迭代式最大值线段树，查询严格 `O(log k)`）。"""

from __future__ import annotations

import re
from bisect import bisect_left

_FENCE_CLOSE_LINE_RE = re.compile(r"(?m)^[ \t]*(?P<ticks>`{3,})[ \t]*(?:\r?\n|$)")


class _FenceCloseIndex:
    """单遍预建闭合围栏行偏移与反引号长度线段树，消除递减未闭合围栏的 `O(k*M)` 退化。"""

    __slots__ = ("_ends", "_size", "_starts", "_tree")

    def __init__(self, text: str) -> None:
        starts: list[int] = []
        ends: list[int] = []
        ticks: list[int] = []
        for match in _FENCE_CLOSE_LINE_RE.finditer(text):
            starts.append(match.start())
            ends.append(match.end())
            ticks.append(len(match.group("ticks")))
        count = len(starts)
        size = 1
        while size < count:
            size <<= 1
        tree = [0] * (size << 1)
        if count:
            tree[size : size + count] = ticks
            for i in range(size - 1, 0, -1):
                left = tree[i << 1]
                right = tree[i << 1 | 1]
                tree[i] = left if left >= right else right
        self._starts = starts
        self._ends = ends
        self._size = size
        self._tree = tree

    def find(self, start: int, fence_len: int) -> tuple[int, int] | None:
        """返回偏移 `>= start` 且反引号数 `>= fence_len` 的首个闭合围栏行区间。"""
        lo = bisect_left(self._starts, start)
        if lo >= len(self._starts):
            return None
        tree = self._tree
        size = self._size
        if tree[1] < fence_len:
            return None
        node = lo + size
        if tree[node] >= fence_len:
            return (self._starts[lo], self._ends[lo])
        while node > 1:
            if (node & 1) == 0 and tree[node + 1] >= fence_len:
                cur = node + 1
                while cur < size:
                    left_child = cur << 1
                    cur = left_child if tree[left_child] >= fence_len else (left_child | 1)
                idx = cur - size
                return (self._starts[idx], self._ends[idx])
            node >>= 1
        return None


def _find_fence_close_line(
    text: str,
    start: int,
    fence_len: int,
    *,
    fence_cache: list[_FenceCloseIndex | None] | None = None,
) -> tuple[int, int] | None:
    """从 `start` 起查找至少 `fence_len` 个反引号构成的独占闭合围栏行（支持惰性索引）。"""
    if fence_cache is not None:
        index = fence_cache[0]
        if index is None:
            index = _FenceCloseIndex(text)
            fence_cache[0] = index
        return index.find(start, fence_len)
    scan = start
    while True:
        close_match = _FENCE_CLOSE_LINE_RE.search(text, scan)
        if close_match is None:
            return None
        if len(close_match.group("ticks")) >= fence_len:
            return (close_match.start(), close_match.end())
        scan = close_match.end()


__all__ = ["_FENCE_CLOSE_LINE_RE", "_FenceCloseIndex", "_find_fence_close_line"]
