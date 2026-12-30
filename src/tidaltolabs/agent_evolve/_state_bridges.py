"""基于 `EvolveStateStore` 的 5 类纯内存零落盘领域桥接适配器（412 并集重试 <= 3 次）。"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from tidaltolabs.agent_core.checkpoint import validate_runtime_key
from tidaltolabs.agent_eval import DEFAULT_VERDICT_MARKERS
from tidaltolabs.agent_eval import sanitize_verdict_markers as _sanitize_verdict_markers

from tidaltolabs.agent_evolve._state_core import (
    _MAX_CAS_RETRIES,
    EvolveStateConflictError,
    EvolveStateDecodeError,
    EvolveStateObject,
    EvolveStateStore,
    _looks_like_http_error_envelope,
    _parse_iso_utc,
    _utc_now_iso,
    validate_state_namespace,
)
from tidaltolabs.agent_evolve.epoch_git import EpochState
from tidaltolabs.agent_evolve.library import (
    NO_ENTRY_SENTINEL,
    ExperienceEntry,
    HumanReviewEntry,
    _validate_domain,
)
from tidaltolabs.agent_evolve.target import TraceCase, validate_tenant_scope
from tidaltolabs.agent_evolve.trace_pool import _case_signal_key


async def _cas_update(
    store: EvolveStateStore,
    *,
    runtime_key: str,
    tenant_scope: str,
    namespace: str,
    merge_fn: Callable[[bytes | None], bytes],
    content_type: str = "application/json",
    max_retries: int = _MAX_CAS_RETRIES,
) -> EvolveStateObject:
    """在遇 `EvolveStateConflictError` 时于内存中重读合并并重试最多 `max_retries` 次。"""
    last_exc: EvolveStateConflictError | None = None
    for _ in range(max_retries + 1):
        current = await store.get_state(runtime_key, namespace, tenant_scope=tenant_scope)
        merged = merge_fn(current.payload if current is not None else None)
        try:
            if current is None:
                return await store.put_state(
                    runtime_key,
                    namespace,
                    merged,
                    tenant_scope=tenant_scope,
                    content_type=content_type,
                    create_only=True,
                )
            return await store.put_state(
                runtime_key,
                namespace,
                merged,
                tenant_scope=tenant_scope,
                content_type=content_type,
                expected_etag=current.etag,
            )
        except EvolveStateConflictError as exc:
            last_exc = exc
            continue
    assert last_exc is not None
    raise last_exc


class StateStoreTraceCursorStore:
    """基于 `EvolveStateStore` 的零落盘 Trace 游标桥接适配器（412 保留较新值重试）。"""

    def __init__(self, store: EvolveStateStore, *, namespace: str = "trace_cursor") -> None:
        self._store = store
        self.namespace = validate_state_namespace(namespace)

    @staticmethod
    def _entry_key(runtime_key: str, tenant_scope: str) -> str:
        return runtime_key if tenant_scope == "global" else f"{runtime_key}::{tenant_scope}"

    async def load_cursor(self, runtime_key: str, *, tenant_scope: str = "global") -> str | None:
        rk = validate_runtime_key(runtime_key)
        ts = validate_tenant_scope(tenant_scope)
        obj = await self._store.get_state(rk, self.namespace, tenant_scope=ts)
        if obj is None or not obj.payload.strip():
            return None
        parsed = json.loads(obj.payload.decode("utf-8"))
        if not isinstance(parsed, Mapping):
            return None
        rec = parsed.get(self._entry_key(rk, ts))
        if isinstance(rec, Mapping):
            raw = rec.get("cursor")
            return str(raw) if isinstance(raw, str) and raw else None
        return str(rec) if isinstance(rec, str) and rec else None

    async def save_cursor(self, runtime_key: str, cursor: str | None, *, tenant_scope: str = "global") -> None:
        rk = validate_runtime_key(runtime_key)
        ts = validate_tenant_scope(tenant_scope)
        key = self._entry_key(rk, ts)
        now_iso = _utc_now_iso()

        def _merge(existing: bytes | None) -> bytes:
            data: dict[str, Any] = {}
            if existing and existing.strip():
                loaded = json.loads(existing.decode("utf-8"))
                if isinstance(loaded, Mapping):
                    data = dict(loaded)
            prev = data.get(key)
            prev_ts = _parse_iso_utc(prev.get("updated_at")) if isinstance(prev, Mapping) else None
            now_dt = _parse_iso_utc(now_iso)
            if prev_ts is None or (now_dt is not None and now_dt >= prev_ts):
                data[key] = {"cursor": cursor, "updated_at": now_iso}
            return json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")

        await _cas_update(
            self._store,
            runtime_key=rk,
            tenant_scope=ts,
            namespace=self.namespace,
            merge_fn=_merge,
            content_type="application/json",
        )


class StateStoreTracePoolStore:
    """基于 `EvolveStateStore` 的零落盘 Trace 样本池桥接适配器（412 按 `case_id` 并集去重）。"""

    def __init__(
        self,
        store: EvolveStateStore,
        runtime_key: str,
        *,
        tenant_scope: str = "global",
        max_pool_size: int = 200,
        namespace: str = "trace_pool",
    ) -> None:
        if isinstance(max_pool_size, bool) or not isinstance(max_pool_size, int) or max_pool_size < 1:
            raise ValueError("max_pool_size 必须为 >= 1 的整数")
        self._store = store
        self.runtime_key = validate_runtime_key(runtime_key)
        self.tenant_scope = validate_tenant_scope(tenant_scope)
        self.max_pool_size = max_pool_size
        self.namespace = validate_state_namespace(namespace)

    @staticmethod
    def _decode_jsonl(
        payload: bytes | None,
        *,
        runtime_key: str | None = None,
        namespace: str | None = None,
        content_type: str | None = None,
    ) -> list[TraceCase]:
        if not payload:
            return []
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise EvolveStateDecodeError(
                f"trace_pool 载荷 UTF-8 解码失败: {exc}",
                runtime_key=runtime_key,
                namespace=namespace,
                content_type=content_type,
            ) from exc
        stripped = text.strip()
        if not stripped:
            return []
        if stripped.startswith("{"):
            try:
                whole = json.loads(stripped)
            except ValueError:
                whole = None
            if _looks_like_http_error_envelope(whole, expected_keys=("case_id", "caseId")):
                raise EvolveStateDecodeError(
                    "trace_pool 载荷疑似 HTTP 错误信封而非 JSONL 样本；请检查服务端 HTTP 状态码与 Content-Type。",
                    runtime_key=runtime_key,
                    namespace=namespace,
                    content_type=content_type,
                )
        cases: list[TraceCase] = []
        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except ValueError as exc:
                raise EvolveStateDecodeError(
                    f"trace_pool 第 {line_no} 行 JSON 解析失败: {exc}",
                    runtime_key=runtime_key,
                    namespace=namespace,
                    content_type=content_type,
                ) from exc
            if not isinstance(item, dict):
                raise EvolveStateDecodeError(
                    f"trace_pool 第 {line_no} 行必须为 JSON 对象，实际为 {type(item).__name__}。",
                    runtime_key=runtime_key,
                    namespace=namespace,
                    content_type=content_type,
                )
            if _looks_like_http_error_envelope(item, expected_keys=("case_id", "caseId")):
                raise EvolveStateDecodeError(
                    f"trace_pool 第 {line_no} 行疑似 HTTP 错误信封（缺有效 case_id）；"
                    "请检查服务端 HTTP 状态码与 Content-Type。",
                    runtime_key=runtime_key,
                    namespace=namespace,
                    content_type=content_type,
                )
            cases.append(TraceCase.from_dict(item))
        return cases

    async def load(self) -> list[TraceCase]:
        obj = await self._store.get_state(self.runtime_key, self.namespace, tenant_scope=self.tenant_scope)
        if obj is None:
            return []
        return self._decode_jsonl(
            obj.payload,
            runtime_key=self.runtime_key,
            namespace=self.namespace,
            content_type=obj.content_type,
        )

    async def add_cases(self, cases: Sequence[TraceCase]) -> list[TraceCase]:
        final_holder: list[TraceCase] = []

        def _merge(existing: bytes | None) -> bytes:
            merged: dict[str, tuple[TraceCase, int]] = {}
            seq = 0
            for c in self._decode_jsonl(existing):
                merged[c.case_id] = (c, seq)
                seq += 1
            for c in cases:
                merged[c.case_id] = (c, seq)
                seq += 1
            ranked = sorted(merged.values(), key=lambda pair: _case_signal_key(pair[0], pair[1]), reverse=True)
            kept = sorted(ranked[: self.max_pool_size], key=lambda pair: pair[1])
            final_cases = [pair[0] for pair in kept]
            final_holder[:] = final_cases
            return (
                "\n".join(json.dumps(c.to_dict(), ensure_ascii=False, sort_keys=True) for c in final_cases)
                + ("\n" if final_cases else "")
            ).encode("utf-8")

        await _cas_update(
            self._store,
            runtime_key=self.runtime_key,
            tenant_scope=self.tenant_scope,
            namespace=self.namespace,
            merge_fn=_merge,
            content_type="application/x-ndjson",
        )
        return final_holder


class StateStoreExperienceLibrary:
    """基于 `EvolveStateStore` 的零落盘经验库桥接适配器（412 按 `entry_id` 并集去重）。"""

    def __init__(
        self,
        store: EvolveStateStore,
        runtime_key: str,
        *,
        tenant_scope: str = "global",
        namespace: str = "experience_library",
        sanitize_verdict_markers: bool = True,
        verdict_markers: tuple[str, ...] = DEFAULT_VERDICT_MARKERS,
    ) -> None:
        self._store = store
        self.runtime_key = validate_runtime_key(runtime_key)
        self.tenant_scope = validate_tenant_scope(tenant_scope)
        self.namespace = validate_state_namespace(namespace)
        self.sanitize_verdict_markers = bool(sanitize_verdict_markers)
        self.verdict_markers = tuple(verdict_markers)

    def _clean(self, text: str) -> str:
        """按配置清洗评判标记词，防止经验库与索引引发下一轮防泄密永久自锁 DoS。"""
        if not self.sanitize_verdict_markers or not self.verdict_markers:
            return text
        return _sanitize_verdict_markers(text, self.verdict_markers)

    @staticmethod
    def _decode_records(
        payload: bytes | None,
        *,
        runtime_key: str | None = None,
        namespace: str | None = None,
        content_type: str | None = None,
    ) -> list[dict[str, Any]]:
        if not payload:
            return []
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise EvolveStateDecodeError(
                f"experience_library 载荷 UTF-8 解码失败: {exc}",
                runtime_key=runtime_key,
                namespace=namespace,
                content_type=content_type,
            ) from exc
        stripped = text.strip()
        if not stripped:
            return []
        expected_keys = ("kind", "entry_id", "checkpoint_id")
        if stripped.startswith("{"):
            try:
                whole = json.loads(stripped)
            except ValueError:
                whole = None
            if _looks_like_http_error_envelope(whole, expected_keys=expected_keys):
                raise EvolveStateDecodeError(
                    "experience_library 载荷疑似 HTTP 错误信封而非 JSONL 记录；"
                    "请检查服务端 HTTP 状态码与 Content-Type。",
                    runtime_key=runtime_key,
                    namespace=namespace,
                    content_type=content_type,
                )
        out: list[dict[str, Any]] = []
        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except ValueError as exc:
                raise EvolveStateDecodeError(
                    f"experience_library 第 {line_no} 行 JSON 解析失败: {exc}",
                    runtime_key=runtime_key,
                    namespace=namespace,
                    content_type=content_type,
                ) from exc
            if not isinstance(item, dict):
                raise EvolveStateDecodeError(
                    f"experience_library 第 {line_no} 行必须为 JSON 对象，实际为 {type(item).__name__}。",
                    runtime_key=runtime_key,
                    namespace=namespace,
                    content_type=content_type,
                )
            if _looks_like_http_error_envelope(item, expected_keys=expected_keys):
                raise EvolveStateDecodeError(
                    f"experience_library 第 {line_no} 行疑似 HTTP 错误信封；"
                    "请检查服务端 HTTP 状态码与 Content-Type。",
                    runtime_key=runtime_key,
                    namespace=namespace,
                    content_type=content_type,
                )
            out.append(item)
        return out

    @staticmethod
    def _record_dedup_key(item: Mapping[str, Any]) -> str:
        kind = str(item.get("kind") or "")
        if kind == "experience":
            parts: list[Any] = ["experience", item.get("entry_id")]
        elif kind == "human_review":
            parts = [
                "human_review",
                item.get("checkpoint_id"),
                item.get("approved"),
                item.get("reviewer"),
                item.get("note"),
            ]
        else:
            parts = [
                "no_entry",
                item.get("domain"),
                item.get("checkpoint_id"),
                item.get("epoch_id"),
                item.get("reason"),
            ]
        return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))

    async def _append_record(self, record: dict[str, Any]) -> None:
        def _merge(existing: bytes | None) -> bytes:
            seen: dict[str, dict[str, Any]] = {}
            for item in self._decode_records(
                existing,
                runtime_key=self.runtime_key,
                namespace=self.namespace,
            ):
                seen[self._record_dedup_key(item)] = item
            seen[self._record_dedup_key(record)] = record
            lines = [json.dumps(val, ensure_ascii=False, sort_keys=True) for val in seen.values()]
            return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")

        await _cas_update(
            self._store,
            runtime_key=self.runtime_key,
            tenant_scope=self.tenant_scope,
            namespace=self.namespace,
            merge_fn=_merge,
            content_type="application/x-ndjson",
        )

    async def record_entry(self, entry: ExperienceEntry) -> str:
        payload = entry.to_dict()
        payload["summary"] = self._clean(str(payload["summary"]))
        await self._append_record(payload)
        return entry.entry_id

    async def record_no_entry(
        self,
        *,
        domain: str,
        checkpoint_id: str,
        epoch_id: str,
        reason: str = "证据不足以归纳可复用经验",
    ) -> str:
        _validate_domain(domain)
        await self._append_record(
            {
                "kind": NO_ENTRY_SENTINEL,
                "domain": domain,
                "checkpoint_id": checkpoint_id,
                "epoch_id": epoch_id,
                "reason": self._clean(reason.strip() or NO_ENTRY_SENTINEL),
                "created_at": _utc_now_iso(),
            }
        )
        return NO_ENTRY_SENTINEL

    async def record_human_review(
        self,
        checkpoint_id: str,
        approved: bool,
        note: str,
        *,
        domain: str | None = None,
        reviewer: str = "human",
    ) -> HumanReviewEntry:
        target_domain = domain or "general"
        if domain is None:
            for item in await self.list_entries():
                if item.get("checkpoint_id") == checkpoint_id and isinstance(item.get("domain"), str):
                    target_domain = item["domain"]
                    break
        review = HumanReviewEntry(
            checkpoint_id=checkpoint_id,
            domain=target_domain,
            approved=bool(approved),
            note=self._clean(note.strip()),
            reviewer=reviewer.strip() or "human",
        )
        await self._append_record(review.to_dict())
        return review

    async def list_entries(self, domain: str | None = None) -> list[dict[str, Any]]:
        obj = await self._store.get_state(self.runtime_key, self.namespace, tenant_scope=self.tenant_scope)
        records = [
            r
            for r in self._decode_records(
                obj.payload if obj is not None else None,
                runtime_key=self.runtime_key,
                namespace=self.namespace,
                content_type=obj.content_type if obj is not None else None,
            )
            if r.get("kind") == "experience"
        ]
        if domain is not None:
            return [r for r in records if r.get("domain") == domain]
        return records

    async def render_index_markdown(self, *, max_items_per_domain: int = 8) -> str:
        obj = await self._store.get_state(self.runtime_key, self.namespace, tenant_scope=self.tenant_scope)
        records = self._decode_records(
            obj.payload if obj is not None else None,
            runtime_key=self.runtime_key,
            namespace=self.namespace,
            content_type=obj.content_type if obj is not None else None,
        )
        lines = [
            f"# ExperienceLibrary 索引（`{self._clean(self.runtime_key)}`）",
            "",
            "> 本文件仅保存轻量摘要；完整证据与批注托管于状态存储。",
            "",
        ]
        domains = sorted({str(r.get("domain") or "general") for r in records})
        if not domains:
            lines.append("_暂无领域经验记录。_")
            return "\n".join(lines).rstrip() + "\n"
        for dom in domains:
            entries = [r for r in records if r.get("kind") == "experience" and r.get("domain") == dom]
            reviews = [r for r in records if r.get("kind") == "human_review" and r.get("domain") == dom]
            no_entries = [r for r in records if r.get("kind") == NO_ENTRY_SENTINEL and r.get("domain") == dom]
            rejected = sum(1 for r in reviews if not r.get("approved"))
            lines.append(
                f"## {self._clean(dom)}（经验 {len(entries)} 条 / 人工批注 {len(reviews)} 条"
                f" / 驳回 {rejected} 次 / NO_ENTRY {len(no_entries)} 条）"
            )
            lines.append("")
            for item in entries[-max_items_per_domain:]:
                short_sum = self._clean(str(item.get("summary", ""))).replace("\n", " ")[:100]
                ckpt = self._clean(str(item.get("checkpoint_id", "")))
                lines.append(f"- [{item.get('attribution', '')}] `{ckpt}`: {short_sum}")
            for rev in reviews[-max_items_per_domain:]:
                tag = "APPROVED" if rev.get("approved") else "REJECTED"
                short_note = self._clean(str(rev.get("note", ""))).replace("\n", " ")[:100]
                ckpt = self._clean(str(rev.get("checkpoint_id", "")))
                lines.append(f"- [HUMAN:{tag}] `{ckpt}`: {short_note}")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"


class StateStoreReviewSyncState:
    """基于 `EvolveStateStore` 的零落盘人工审阅同步状态桥接适配器（412 并集去重 + 较新游标）。"""

    def __init__(
        self,
        store: EvolveStateStore,
        runtime_key: str,
        *,
        tenant_scope: str = "global",
        namespace: str = "review_cursor",
    ) -> None:
        self._store = store
        self.runtime_key = validate_runtime_key(runtime_key)
        self.tenant_scope = validate_tenant_scope(tenant_scope)
        self.namespace = validate_state_namespace(namespace)

    @staticmethod
    def _pick_newer_cursor(a: str | None, b: str | None) -> str | None:
        if not a:
            return b
        if not b:
            return a
        dt_a, dt_b = _parse_iso_utc(a), _parse_iso_utc(b)
        if dt_a is not None and dt_b is not None:
            return a if dt_a >= dt_b else b
        return a if a >= b else b

    async def load(self) -> tuple[str | None, set[str]]:
        obj = await self._store.get_state(self.runtime_key, self.namespace, tenant_scope=self.tenant_scope)
        if obj is None or not obj.payload.strip():
            return None, set()
        raw = json.loads(obj.payload.decode("utf-8"))
        if not isinstance(raw, Mapping):
            return None, set()
        since = str(raw["since"]) if isinstance(raw.get("since"), str) and raw["since"].strip() else None
        raw_proc = raw.get("processed")
        processed = {str(x) for x in raw_proc if isinstance(x, str) and x} if isinstance(raw_proc, list) else set()
        return since, processed

    async def save(self, since: str | None, processed: set[str]) -> None:
        def _merge(existing: bytes | None) -> bytes:
            old_since: str | None = None
            old_proc: set[str] = set()
            if existing and existing.strip():
                loaded = json.loads(existing.decode("utf-8"))
                if isinstance(loaded, Mapping):
                    raw_s = loaded.get("since")
                    old_since = str(raw_s) if isinstance(raw_s, str) and raw_s.strip() else None
                    raw_p = loaded.get("processed")
                    if isinstance(raw_p, list):
                        old_proc = {str(x) for x in raw_p if isinstance(x, str) and x}
            merged_since = self._pick_newer_cursor(since, old_since)
            merged_proc = sorted(old_proc | set(processed))
            return json.dumps(
                {"since": merged_since, "processed": merged_proc},
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")

        await _cas_update(
            self._store,
            runtime_key=self.runtime_key,
            tenant_scope=self.tenant_scope,
            namespace=self.namespace,
            merge_fn=_merge,
            content_type="application/json",
        )


class StateStoreEpochState:
    """基于 `EvolveStateStore` 的世代元数据桥接适配器（非幂等元数据，412 直接抛冲突）。"""

    def __init__(
        self,
        store: EvolveStateStore,
        runtime_key: str,
        *,
        tenant_scope: str = "global",
        namespace: str = "epoch_meta",
    ) -> None:
        self._store = store
        self.runtime_key = validate_runtime_key(runtime_key)
        self.tenant_scope = validate_tenant_scope(tenant_scope)
        self.namespace = validate_state_namespace(namespace)
        self._last_etag: str | None = None

    async def load_state(self) -> EpochState | None:
        obj = await self._store.get_state(self.runtime_key, self.namespace, tenant_scope=self.tenant_scope)
        if obj is None:
            self._last_etag = None
            return None
        self._last_etag = obj.etag
        raw = json.loads(obj.payload.decode("utf-8"))
        if not isinstance(raw, Mapping):
            return None
        return EpochState.from_dict(raw)

    async def save_state(self, state: EpochState) -> None:
        payload = json.dumps(state.to_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8")
        # 非幂等元数据：直接携带 expected_etag 或 create_only，冲突时立即向上抛出 EvolveStateConflictError
        if self._last_etag is None:
            saved = await self._store.put_state(
                self.runtime_key,
                self.namespace,
                payload,
                tenant_scope=self.tenant_scope,
                content_type="application/json",
                create_only=True,
            )
        else:
            saved = await self._store.put_state(
                self.runtime_key,
                self.namespace,
                payload,
                tenant_scope=self.tenant_scope,
                content_type="application/json",
                expected_etag=self._last_etag,
            )
        self._last_etag = saved.etag



__all__ = [
    "StateStoreEpochState",
    "StateStoreExperienceLibrary",
    "StateStoreReviewSyncState",
    "StateStoreTraceCursorStore",
    "StateStoreTracePoolStore",
]
