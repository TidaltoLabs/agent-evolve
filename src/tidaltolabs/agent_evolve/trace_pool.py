"""持久化 Trace 样本池、确定性互斥三集划分与冷启动安全回填原语。"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Awaitable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from tidaltolabs.agent_evolve._async_utils import maybe_await
from tidaltolabs.agent_evolve.target import TraceCase


@runtime_checkable
class TracePoolPort(Protocol):
    """存储无关的 Trace 样本池窄端口（同时兼容同步与异步实现）。"""

    def load(self) -> list[TraceCase] | Awaitable[list[TraceCase]]: ...

    def add_cases(self, cases: Sequence[TraceCase]) -> list[TraceCase] | Awaitable[list[TraceCase]]: ...


@runtime_checkable
class TraceSourcePort(Protocol):
    """只读 Trace 拉取源窄端口（`RestTraceSource` 天然满足）。"""

    async def fetch_all(
        self,
        *,
        cursor: str | None = None,
        max_cases: int | None = None,
        persist_cursor: bool = True,
    ) -> list[TraceCase]: ...

# macOS 系统顶层软链白名单（/var -> /private/var、/tmp -> /private/tmp、/etc -> /private/etc）
_SYSTEM_SYMLINK_DIRS: frozenset[str] = frozenset({"/var", "/tmp", "/etc"})


def _validate_positive_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} 必须为 >= 1 的整数")
    return value


def _validate_non_negative_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} 必须为 >= 0 的整数")
    return value


def _case_signal_key(case: TraceCase, recency: int) -> tuple[int, int, int]:
    """计算高信号淘汰/优先排序键：`(has_error_or_tags, step_count, recency)`。"""
    has_error_or_tags = int(case.tool_error_count > 0 or bool(case.error_tags))
    step_count = case.step_count if case.step_count > 0 else len(case.trajectory)
    return (has_error_or_tags, step_count, recency)


def _bucket_for_case(salt: str, case_id: str) -> int:
    """基于 SHA-256 的永久确定性三桶哈希映射（0=diag, 1=regression, 2=holdout）。"""
    digest = hashlib.sha256(f"{salt}|{case_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 3


def _order_digest(salt: str, case_id: str) -> bytes:
    """生成与输入顺序无关的确定性桶内排序摘要。"""
    return hashlib.sha256(f"{salt}|order|{case_id}".encode()).digest()


class TracePoolStore:
    """基于 JSONL 的原子持久化 Trace 样本池（防符号链接与高信号容量淘汰）。"""

    def __init__(self, pool_path: str | Path, *, max_pool_size: int = 200) -> None:
        self.pool_path = Path(pool_path)
        self.max_pool_size = _validate_positive_int(max_pool_size, name="max_pool_size")
        self._assert_no_symlink()

    def _assert_no_symlink(self) -> None:
        """拒绝目标文件或其任意非系统白名单祖先目录为符号链接，防止写入逃逸。"""
        # 保留原始 `..` 分段与相对路径展开，避免 `resolve()` / `abspath()` 折叠掩盖祖先软链
        anchored = self.pool_path if self.pool_path.is_absolute() else (Path(os.getcwd()) / self.pool_path)
        parts = anchored.parts
        for idx in range(1, len(parts) + 1):
            candidate = Path(*parts[:idx])
            if candidate.name == ".." or str(candidate) in _SYSTEM_SYMLINK_DIRS:
                continue
            if candidate.is_symlink():
                kind = "路径" if idx == len(parts) else "祖先目录"
                raise ValueError(f"trace pool {kind}严禁为符号链接: {candidate}")

    def load(self) -> list[TraceCase]:
        """从 JSONL 文件加载全部已落盘样本（文件不存在时返回空列表）。"""
        self._assert_no_symlink()
        if not self.pool_path.is_file():
            return []
        cases: list[TraceCase] = []
        for raw_line in self.pool_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                cases.append(TraceCase.from_dict(item))
        return cases

    def add_cases(self, cases: Sequence[TraceCase]) -> list[TraceCase]:
        """按 `case_id` 去重合并新样本、按高信号淘汰超限旧样本，并原子写回 JSONL。"""
        self._assert_no_symlink()
        existing = self.load()
        merged: dict[str, tuple[TraceCase, int]] = {}
        seq = 0
        for case in existing:
            merged[case.case_id] = (case, seq)
            seq += 1
        for case in cases:
            merged[case.case_id] = (case, seq)
            seq += 1

        ranked = sorted(
            merged.values(),
            key=lambda pair: _case_signal_key(pair[0], pair[1]),
            reverse=True,
        )
        kept = sorted(ranked[: self.max_pool_size], key=lambda pair: pair[1])
        final_cases = [pair[0] for pair in kept]

        self.pool_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".trace_pool_",
            suffix=".tmp",
            dir=str(self.pool_path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                for case in final_cases:
                    fh.write(json.dumps(case.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
            os.replace(tmp_path, self.pool_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return final_cases


@dataclass(frozen=True, kw_only=True)
class ThreeSetSplitResult:
    """确定性互斥三集划分结果（含未被抽中的富余样本）。"""

    diag: tuple[TraceCase, ...]
    regression: tuple[TraceCase, ...]
    holdout: tuple[TraceCase, ...]
    unused: tuple[TraceCase, ...]


def split_three_sets(
    cases: Sequence[TraceCase],
    *,
    salt: str,
    sample_per_set: int = 10,
    min_holdout_samples: int = 10,
) -> ThreeSetSplitResult:
    """基于 `SHA-256(salt|case_id) % 3` 执行永久互斥三集划分与高信号补齐。

    - `0 -> diag`（优先选高信号报错/多步样本）、`1 -> regression`、`2 -> holdout`；
    - 桶不足时仅从未使用富余样本按 `holdout -> regression -> diag` 顺序互斥补齐，
      确保 `holdout` 目标下限为 `max(min_holdout_samples, sample_per_set)`；
    - 返回前显式断言三集 `case_id` 两两交集为空。
    """
    if not isinstance(salt, str) or not salt.strip():
        raise ValueError("salt 必须为非空字符串")
    per_set = _validate_non_negative_int(sample_per_set, name="sample_per_set")
    min_holdout = _validate_non_negative_int(min_holdout_samples, name="min_holdout_samples")

    dedup: dict[str, tuple[TraceCase, int]] = {}
    for idx, case in enumerate(cases):
        dedup[case.case_id] = (case, idx)

    diag_bucket: list[tuple[TraceCase, int]] = []
    reg_bucket: list[tuple[TraceCase, int]] = []
    holdout_bucket: list[tuple[TraceCase, int]] = []
    for case, idx in dedup.values():
        bucket = _bucket_for_case(salt, case.case_id)
        if bucket == 0:
            diag_bucket.append((case, idx))
        elif bucket == 1:
            reg_bucket.append((case, idx))
        else:
            holdout_bucket.append((case, idx))

    diag_bucket.sort(
        key=lambda pair: (
            int(pair[0].tool_error_count > 0 or bool(pair[0].error_tags)),
            pair[0].step_count if pair[0].step_count > 0 else len(pair[0].trajectory),
            _order_digest(salt, pair[0].case_id),
            pair[0].case_id,
        ),
        reverse=True,
    )
    reg_bucket.sort(key=lambda pair: (_order_digest(salt, pair[0].case_id), pair[0].case_id))
    holdout_bucket.sort(key=lambda pair: (_order_digest(salt, pair[0].case_id), pair[0].case_id))

    diag_target = per_set
    reg_target = per_set
    holdout_target = max(min_holdout, per_set)

    diag_picked = [pair[0] for pair in diag_bucket[:diag_target]]
    reg_picked = [pair[0] for pair in reg_bucket[:reg_target]]
    holdout_picked = [pair[0] for pair in holdout_bucket[:holdout_target]]

    surplus: list[tuple[TraceCase, int]] = [
        *diag_bucket[diag_target:],
        *reg_bucket[reg_target:],
        *holdout_bucket[holdout_target:],
    ]
    surplus.sort(key=lambda pair: (_order_digest(salt, pair[0].case_id), pair[0].case_id))

    # 严格按 holdout -> regression -> diag 顺序从未使用富余样本互斥补齐
    while len(holdout_picked) < holdout_target and surplus:
        holdout_picked.append(surplus.pop(0)[0])
    while len(reg_picked) < reg_target and surplus:
        reg_picked.append(surplus.pop(0)[0])
    if len(diag_picked) < diag_target and surplus:
        surplus.sort(
            key=lambda pair: (
                int(pair[0].tool_error_count > 0 or bool(pair[0].error_tags)),
                pair[0].step_count if pair[0].step_count > 0 else len(pair[0].trajectory),
                _order_digest(salt, pair[0].case_id),
                pair[0].case_id,
            ),
            reverse=True,
        )
        while len(diag_picked) < diag_target and surplus:
            diag_picked.append(surplus.pop(0)[0])

    unused_cases = tuple(pair[0] for pair in surplus)
    diag_ids = {c.case_id for c in diag_picked}
    reg_ids = {c.case_id for c in reg_picked}
    holdout_ids = {c.case_id for c in holdout_picked}
    assert not (diag_ids & reg_ids), "diag 与 regression 集合存在样本重叠"
    assert not (diag_ids & holdout_ids), "diag 与 holdout 集合存在样本重叠"
    assert not (reg_ids & holdout_ids), "regression 与 holdout 集合存在样本重叠"

    return ThreeSetSplitResult(
        diag=tuple(diag_picked),
        regression=tuple(reg_picked),
        holdout=tuple(holdout_picked),
        unused=unused_cases,
    )


@dataclass(frozen=True, kw_only=True)
class CollectionDecision:
    """增量拉取与冷启动回填决策结果。"""

    fetched_cases: tuple[TraceCase, ...]
    new_case_count: int
    backfilled_count: int
    pool_cases: tuple[TraceCase, ...]
    should_skip: bool
    reason: str


async def _invoke_source_fetch(
    source: TraceSourcePort | Any,
    *,
    cursor: str | None,
    max_cases: int | None,
    persist_cursor: bool,
) -> list[TraceCase]:
    """兼容 `RestTraceSource.fetch_all(...)` 与通用 `source.fetch(...)` 接口（支持同步/异步）。"""
    if hasattr(source, "fetch_all") and callable(source.fetch_all):
        res = await maybe_await(
            source.fetch_all(
                cursor=cursor,
                max_cases=max_cases,
                persist_cursor=persist_cursor,
            )
        )
        return list(res)
    if hasattr(source, "fetch") and callable(source.fetch):
        res = await maybe_await(
            source.fetch(
                cursor=cursor,
                max_cases=max_cases,
                persist_cursor=persist_cursor,
            )
        )
        return list(res)
    raise TypeError("source 必须实现 fetch_all(...) 或 fetch(...) 方法")


async def collect_with_backfill(
    source: TraceSourcePort | Any,
    pool_store: TracePoolPort,
    *,
    min_new_cases: int = 1,
    min_pool_size: int = 0,
    max_cases: int | None = None,
    backfill_cursor: str | None = None,
    backfill_max_cases: int | None = None,
    persist_cursor: bool = True,
) -> CollectionDecision:
    """执行增量 Trace 拉取、可选有界冷启动回填与零 Token 跳过判定。

    安全约束：触发冷启动回填时强制向 `source` 传递 `persist_cursor=False`，
    严防回填拉取覆盖并回退持久增量游标。
    """
    min_new = _validate_non_negative_int(min_new_cases, name="min_new_cases")
    min_pool = _validate_non_negative_int(min_pool_size, name="min_pool_size")
    if backfill_max_cases is not None:
        _validate_positive_int(backfill_max_cases, name="backfill_max_cases")

    existing = await maybe_await(pool_store.load())
    existing_ids = {c.case_id for c in existing}

    incremental = await _invoke_source_fetch(
        source,
        cursor=None,
        max_cases=max_cases,
        persist_cursor=persist_cursor,
    )
    inc_new_ids = {c.case_id for c in incremental} - existing_ids
    pool_cases = await maybe_await(pool_store.add_cases(incremental))
    pool_after_inc_ids = {c.case_id for c in pool_cases}

    backfilled: list[TraceCase] = []
    backfilled_count = 0
    need_backfill = (
        backfill_max_cases is not None
        and (len(pool_cases) < min_pool if min_pool > 0 else len(pool_cases) == 0)
    )
    if need_backfill and backfill_max_cases is not None:
        remaining = max(1, min_pool - len(pool_cases)) if min_pool > 0 else backfill_max_cases
        limit = min(backfill_max_cases, remaining)
        # 冷启动回填必须传递 persist_cursor=False，严防覆盖持久增量游标
        backfilled = await _invoke_source_fetch(
            source,
            cursor="" if backfill_cursor is None else backfill_cursor,
            max_cases=limit,
            persist_cursor=False,
        )
        backfilled_count = len({c.case_id for c in backfilled} - pool_after_inc_ids)
        pool_cases = await maybe_await(pool_store.add_cases(backfilled))

    combined_fetched = tuple([*incremental, *backfilled])
    total_new_count = len({c.case_id for c in combined_fetched} - existing_ids)
    should_skip = total_new_count < min_new
    if should_skip:
        reason = f"新增去重样本 {total_new_count} 条低于阈值 min_new_cases={min_new}，执行零 Token 跳过。"
    elif backfilled_count > 0:
        reason = f"增量新增 {len(inc_new_ids)} 条，冷启动回填新增 {backfilled_count} 条，进入演进。"
    else:
        reason = f"增量新增 {len(inc_new_ids)} 条，达到阈值 min_new_cases={min_new}，进入演进。"

    return CollectionDecision(
        fetched_cases=combined_fetched,
        new_case_count=len(inc_new_ids),
        backfilled_count=backfilled_count,
        pool_cases=tuple(pool_cases),
        should_skip=should_skip,
        reason=reason,
    )


__all__ = [
    "CollectionDecision",
    "ThreeSetSplitResult",
    "TracePoolPort",
    "TracePoolStore",
    "TraceSourcePort",
    "collect_with_backfill",
    "split_three_sets",
]
