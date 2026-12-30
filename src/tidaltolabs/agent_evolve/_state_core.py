"""存储无关的演进状态对象窄端口、平权适配器与纯内存桥接层（严守 C100）。

契约与 `agent_runtime.evolve_state_ports` 完全鸭子兼容：
- 零 `sqlalchemy` / `fastapi` / `agent_runtime` / 云 SDK 依赖；
- 5 个标准命名空间：`experience_library` / `trace_cursor` / `trace_pool` / `review_cursor` / `epoch_meta`；
- 平权适配器（无强制默认）：`InMemory` / `File` / `Rest` / `ObjectStorage`；
- 桥接适配器遇 `EvolveStateConflictError` 在内存中合并重试 `<= 3` 次；
- 通用迁移 `copy_evolve_state` 无预设方向，内置体积与防泄密预检。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from tidaltolabs.agent_core.checkpoint import validate_runtime_key

from tidaltolabs.agent_evolve._scan_helpers import scan_bytes_and_json_markers
from tidaltolabs.agent_evolve.target import validate_tenant_scope

VALID_STATE_NAMESPACES: frozenset[str] = frozenset(
    {
        "experience_library",
        "trace_cursor",
        "trace_pool",
        "review_cursor",
        "epoch_meta",
    }
)
DEFAULT_MAX_STATE_BYTES: int = 4 * 1024 * 1024
HARD_MAX_STATE_BYTES: int = 16 * 1024 * 1024
_MAX_CAS_RETRIES = 3

_STATE_NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith(("Z", "z")):
        text = f"{text[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


class EvolveStateError(RuntimeError):
    """演进状态存储基础异常。"""

    def __init__(self, code: str, message: str, *, status_code: int = 500) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class EvolveStateNotFoundError(EvolveStateError):
    """请求的演进状态对象不存在（HTTP 404）。"""

    def __init__(
        self,
        message: str = "指定的演进状态对象不存在。",
        *,
        runtime_key: str | None = None,
        namespace: str | None = None,
    ) -> None:
        super().__init__("EVOLVE_STATE_NOT_FOUND", message, status_code=404)
        self.runtime_key = runtime_key
        self.namespace = namespace


class EvolveStateConflictError(EvolveStateError):
    """演进状态对象 ETag CAS 冲突或仅新建冲突（HTTP 412）。"""

    def __init__(
        self,
        message: str = "演进状态对象 ETag 校验冲突，请重新拉取后再写入。",
        *,
        runtime_key: str | None = None,
        namespace: str | None = None,
        expected_etag: str | None = None,
        actual_etag: str | None = None,
    ) -> None:
        super().__init__("STATE_ETAG_CONFLICT", message, status_code=412)
        self.runtime_key = runtime_key
        self.namespace = namespace
        self.expected_etag = expected_etag
        self.actual_etag = actual_etag


class EvolveStateTooLargeError(EvolveStateError):
    """演进状态对象体积超过允许上限（HTTP 413）。"""

    def __init__(
        self,
        message: str = "演进状态对象体积超过允许上限。",
        *,
        size_bytes: int | None = None,
        max_bytes: int | None = None,
    ) -> None:
        super().__init__("EVOLVE_STATE_TOO_LARGE", message, status_code=413)
        self.size_bytes = size_bytes
        self.max_bytes = max_bytes


class EvolveStateLeakageError(EvolveStateError):
    """演进状态载荷命中防泄密标记词或私钥模式（HTTP 422）。"""

    def __init__(
        self,
        message: str = "演进状态载荷命中防泄密安全规则，已拒绝写入。",
        *,
        namespace: str | None = None,
    ) -> None:
        super().__init__("STATE_LEAKAGE_DETECTED", message, status_code=422)
        self.namespace = namespace


class EvolveStateDecodeError(EvolveStateError):
    """演进状态响应体内容类型或 JSON/JSONL 载荷结构非法（HTTP 502）。"""

    def __init__(
        self,
        message: str = "演进状态响应体解码失败或疑似错误信封。",
        *,
        runtime_key: str | None = None,
        namespace: str | None = None,
        content_type: str | None = None,
    ) -> None:
        super().__init__("STATE_PAYLOAD_DECODE_ERROR", message, status_code=502)
        self.runtime_key = runtime_key
        self.namespace = namespace
        self.content_type = content_type


_ERROR_ENV_MSG_KEYS: frozenset[str] = frozenset({"message", "msg", "error", "detail"})
_ERROR_ENV_STATUS_MSG_KEYS: frozenset[str] = frozenset({"message", "msg", "error", "detail", "title"})


def _has_present_key(obj: Mapping[str, Any], key: str) -> bool:
    if key not in obj:
        return False
    val = obj[key]
    if val is None or (isinstance(val, str) and not val.strip()):
        return False
    return True


def _looks_like_http_error_envelope(
    obj: Any,
    *,
    expected_keys: Sequence[str] = (),
) -> bool:
    """判定 JSON 对象是否疑似被误降级为 HTTP 200 的 API 错误信封（防误杀含扩展键的合法对象）。"""
    if not isinstance(obj, Mapping):
        return False
    if expected_keys and any(_has_present_key(obj, k) for k in expected_keys):
        return False
    if "code" in obj and any(k in obj for k in _ERROR_ENV_MSG_KEYS):
        return True
    raw_status = obj["status"] if "status" in obj else obj.get("statusCode")
    if (
        isinstance(raw_status, int)
        and not isinstance(raw_status, bool)
        and 400 <= raw_status <= 599
        and any(k in obj for k in _ERROR_ENV_STATUS_MSG_KEYS)
    ):
        return True
    if "detail" in obj and isinstance(obj["detail"], str) and obj["detail"].strip():
        return True
    return False


def _has_control_char(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F or 0x80 <= ord(ch) <= 0x9F for ch in value)


def validate_state_namespace(ns: str) -> str:
    """严格校验演进状态命名空间（禁止路径穿越、控制字符与非法字符）。"""
    if not isinstance(ns, str):
        raise ValueError("state namespace 必须为字符串。")
    if not ns or ns != ns.strip():
        raise ValueError("state namespace 不能为空且不得包含首尾空白。")
    if _has_control_char(ns) or "/" in ns or "\\" in ns or ".." in ns or ":" in ns:
        raise ValueError(f"state namespace 包含非法字符或路径穿越片段: {ns!r}")
    if ns.endswith("."):
        raise ValueError(f"state namespace 不得以 '.' 结尾: {ns!r}")
    if not _STATE_NAMESPACE_RE.fullmatch(ns):
        raise ValueError(f"state namespace 格式非法: {ns!r}")
    return ns


def effective_max_state_bytes(max_state_bytes: int | None = None) -> int:
    """计算受 `HARD_MAX_STATE_BYTES` 钳位的有效体积上限。"""
    if max_state_bytes is None:
        return DEFAULT_MAX_STATE_BYTES
    if isinstance(max_state_bytes, bool) or not isinstance(max_state_bytes, int) or max_state_bytes <= 0:
        raise ValueError(f"max_state_bytes 必须为正整数或 None: {max_state_bytes!r}")
    return min(max_state_bytes, HARD_MAX_STATE_BYTES)


def compute_state_sha256_and_etag(payload: bytes) -> tuple[str, str]:
    """计算状态载荷 SHA-256 与规范化强 ETag（裸十六进制摘要）。"""
    digest = hashlib.sha256(payload).hexdigest()
    return digest, digest


def normalize_etag(raw_etag: str | None) -> str | None:
    """宽松归一化 HTTP 响应 `ETag` 展示值（剥离弱前缀与首尾双引号）。"""
    if raw_etag is None:
        return None
    cleaned = raw_etag.strip()
    if not cleaned:
        return None
    if cleaned.startswith(("W/", "w/")):
        cleaned = cleaned[2:].strip()
    if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
        cleaned = cleaned[1:-1]
    return cleaned.strip() or None


def parse_strict_cas_etag(
    raw_etag: str | None,
    *,
    runtime_key: str | None = None,
    namespace: str | None = None,
) -> str | None:
    """严格解析 CAS `expected_etag`：拒绝空引号 `""`、纯空白与弱 ETag（`W/`）。"""
    if raw_etag is None:
        return None
    if not isinstance(raw_etag, str):
        raise EvolveStateConflictError(
            "expected_etag 必须为强 ETag 字符串。",
            runtime_key=runtime_key,
            namespace=namespace,
        )
    cleaned = raw_etag.strip()
    if not cleaned:
        raise EvolveStateConflictError(
            "expected_etag 不能为空或纯空白。",
            runtime_key=runtime_key,
            namespace=namespace,
            expected_etag=raw_etag,
        )
    if cleaned.startswith(("W/", "w/")):
        raise EvolveStateConflictError(
            "CAS 校验拒绝弱 ETag（W/）。",
            runtime_key=runtime_key,
            namespace=namespace,
            expected_etag=raw_etag,
        )
    if cleaned.startswith('"') or cleaned.endswith('"'):
        if len(cleaned) < 2 or not (cleaned.startswith('"') and cleaned.endswith('"')):
            raise EvolveStateConflictError(
                "expected_etag 双引号格式非法。",
                runtime_key=runtime_key,
                namespace=namespace,
                expected_etag=raw_etag,
            )
        cleaned = cleaned[1:-1].strip()
    if not cleaned or '"' in cleaned or any(ch.isspace() for ch in cleaned):
        raise EvolveStateConflictError(
            "expected_etag 必须为非空强 ETag（严禁空引号跳过 CAS）。",
            runtime_key=runtime_key,
            namespace=namespace,
            expected_etag=raw_etag,
        )
    return cleaned


def scan_state_leak_markers(
    payload: bytes,
    markers: Sequence[str] = (),
    *,
    namespace: str | None = None,
) -> None:
    """执行字节正则、严格 UTF-8 拒收、JSON Unicode 转义展开与大小写不敏感标记词扫描。"""
    scan_bytes_and_json_markers(
        payload,
        markers=markers,
        reject_invalid_utf8=True,
        check_markers=True,
        error_factory=lambda msg: EvolveStateLeakageError(msg, namespace=namespace),
        label=f"演进状态载荷({namespace or 'state'})",
    )


@dataclass(frozen=True, slots=True)
class EvolveStateObject:
    """存储无关的演进状态对象快照（与 `agent_runtime` 完全同构）。"""

    runtime_key: str
    tenant_scope: str
    namespace: str
    content_type: str
    payload: bytes
    sha256: str
    etag: str
    size_bytes: int
    schema_version: int
    updated_by: str | None
    updated_at: datetime


@runtime_checkable
class EvolveStateStore(Protocol):
    """存储无关的 Harness² 演进状态对象窄端口（ETag 乐观并发控制）。"""

    async def get_state(
        self,
        runtime_key: str,
        namespace: str,
        *,
        tenant_scope: str = "global",
    ) -> EvolveStateObject | None: ...

    async def put_state(
        self,
        runtime_key: str,
        namespace: str,
        payload: bytes,
        *,
        tenant_scope: str = "global",
        content_type: str = "application/json",
        schema_version: int = 1,
        updated_by: str | None = None,
        expected_etag: str | None = None,
        create_only: bool = False,
        max_bytes: int = DEFAULT_MAX_STATE_BYTES,
    ) -> EvolveStateObject: ...

    async def delete_state(
        self,
        runtime_key: str,
        namespace: str,
        *,
        tenant_scope: str = "global",
        expected_etag: str | None = None,
    ) -> bool: ...


def _check_cas_and_guards(
    *,
    runtime_key: str,
    namespace: str,
    payload: bytes,
    existing: EvolveStateObject | None,
    expected_etag: str | None,
    create_only: bool,
    max_bytes: int,
    leak_markers: Sequence[str],
) -> tuple[str, str]:
    eff_max = effective_max_state_bytes(max_bytes)
    if create_only and expected_etag is not None:
        raise ValueError("create_only=True 与 expected_etag 不能同时指定。")
    if len(payload) > eff_max:
        raise EvolveStateTooLargeError(
            f"演进状态 {namespace} 体积 {len(payload)} 字节超过上限 {eff_max} 字节。",
            size_bytes=len(payload),
            max_bytes=eff_max,
        )
    scan_state_leak_markers(payload, leak_markers, namespace=namespace)
    norm_expected = parse_strict_cas_etag(expected_etag, runtime_key=runtime_key, namespace=namespace)
    if create_only and existing is not None:
        raise EvolveStateConflictError(
            f"演进状态 {namespace} 已存在，If-None-Match 仅新建写入冲突。",
            runtime_key=runtime_key,
            namespace=namespace,
            expected_etag=None,
            actual_etag=existing.etag,
        )
    if norm_expected is not None:
        actual_strict = (
            parse_strict_cas_etag(existing.etag, runtime_key=runtime_key, namespace=namespace)
            if existing is not None
            else None
        )
        if existing is None or actual_strict != norm_expected:
            raise EvolveStateConflictError(
                f"演进状态 {namespace} ETag 不匹配。",
                runtime_key=runtime_key,
                namespace=namespace,
                expected_etag=norm_expected,
                actual_etag=existing.etag if existing is not None else None,
            )
    return compute_state_sha256_and_etag(payload)


class InMemoryEvolveStateStore:
    """纯内存 `EvolveStateStore` 适配器（进程内 `asyncio.Lock` 强一致 CAS）。"""

    def __init__(self, *, leak_markers: Sequence[str] = ()) -> None:
        self._items: dict[tuple[str, str, str], EvolveStateObject] = {}
        self._lock = asyncio.Lock()
        self._leak_markers = tuple(m for m in leak_markers if m)

    async def get_state(
        self,
        runtime_key: str,
        namespace: str,
        *,
        tenant_scope: str = "global",
    ) -> EvolveStateObject | None:
        rk = validate_runtime_key(runtime_key)
        ts = validate_tenant_scope(tenant_scope)
        ns = validate_state_namespace(namespace)
        async with self._lock:
            return self._items.get((rk, ts, ns))

    async def put_state(
        self,
        runtime_key: str,
        namespace: str,
        payload: bytes,
        *,
        tenant_scope: str = "global",
        content_type: str = "application/json",
        schema_version: int = 1,
        updated_by: str | None = None,
        expected_etag: str | None = None,
        create_only: bool = False,
        max_bytes: int = DEFAULT_MAX_STATE_BYTES,
    ) -> EvolveStateObject:
        rk = validate_runtime_key(runtime_key)
        ts = validate_tenant_scope(tenant_scope)
        ns = validate_state_namespace(namespace)
        raw = bytes(payload)
        async with self._lock:
            existing = self._items.get((rk, ts, ns))
            sha256, etag = _check_cas_and_guards(
                runtime_key=rk,
                namespace=ns,
                payload=raw,
                existing=existing,
                expected_etag=expected_etag,
                create_only=create_only,
                max_bytes=max_bytes,
                leak_markers=self._leak_markers,
            )
            obj = EvolveStateObject(
                runtime_key=rk,
                tenant_scope=ts,
                namespace=ns,
                content_type=content_type or "application/json",
                payload=raw,
                sha256=sha256,
                etag=etag,
                size_bytes=len(raw),
                schema_version=schema_version,
                updated_by=updated_by,
                updated_at=_utc_now(),
            )
            self._items[(rk, ts, ns)] = obj
            return obj

    async def delete_state(
        self,
        runtime_key: str,
        namespace: str,
        *,
        tenant_scope: str = "global",
        expected_etag: str | None = None,
    ) -> bool:
        rk = validate_runtime_key(runtime_key)
        ts = validate_tenant_scope(tenant_scope)
        ns = validate_state_namespace(namespace)
        norm_expected = parse_strict_cas_etag(expected_etag, runtime_key=rk, namespace=ns)
        async with self._lock:
            existing = self._items.get((rk, ts, ns))
            if existing is None:
                return False
            if (
                norm_expected is not None
                and parse_strict_cas_etag(existing.etag, runtime_key=rk, namespace=ns) != norm_expected
            ):
                raise EvolveStateConflictError(
                    f"删除演进状态 {ns} ETag 不匹配。",
                    runtime_key=rk,
                    namespace=ns,
                    expected_etag=norm_expected,
                    actual_etag=existing.etag,
                )
            del self._items[(rk, ts, ns)]
            return True


class FileEvolveStateStore:
    """基于本地目录原子写与防软链校验的 `EvolveStateStore` 适配器。"""

    def __init__(self, root_dir: str | Path, *, leak_markers: Sequence[str] = ()) -> None:
        raw = Path(root_dir)
        if raw.is_symlink():
            raise ValueError(f"state_store root_dir 严禁为符号链接: {raw}")
        self.root_dir = raw.resolve()
        self._leak_markers = tuple(m for m in leak_markers if m)
        self._lock = asyncio.Lock()

    def _paths(self, rk: str, ts: str, ns: str) -> tuple[Path, Path]:
        base = self.root_dir / rk / ts
        data_path = base / f"{ns}.bin"
        meta_path = base / f"{ns}.meta.json"
        for p in (self.root_dir, self.root_dir / rk, base, data_path, meta_path):
            if p.is_symlink():
                raise ValueError(f"state_store 路径严禁为符号链接: {p}")
        resolved_data = data_path.resolve()
        resolved_meta = meta_path.resolve()
        resolved_data.relative_to(self.root_dir)
        resolved_meta.relative_to(self.root_dir)
        return resolved_data, resolved_meta

    @staticmethod
    def _atomic_write(path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".estate_", suffix=".tmp", dir=str(path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(content)
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def _read_locked(self, rk: str, ts: str, ns: str) -> EvolveStateObject | None:
        data_path, meta_path = self._paths(rk, ts, ns)
        if not data_path.is_file():
            return None
        payload = data_path.read_bytes()
        sha256, etag = compute_state_sha256_and_etag(payload)
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except (OSError, ValueError):
                meta = {}
        updated_at = _parse_iso_utc(meta.get("updated_at")) or _utc_now()
        return EvolveStateObject(
            runtime_key=rk,
            tenant_scope=ts,
            namespace=ns,
            content_type=str(meta.get("content_type") or "application/json"),
            payload=payload,
            sha256=sha256,
            etag=str(meta.get("etag") or etag),
            size_bytes=len(payload),
            schema_version=int(meta.get("schema_version") or 1),
            updated_by=str(meta["updated_by"]) if meta.get("updated_by") else None,
            updated_at=updated_at,
        )

    async def get_state(
        self,
        runtime_key: str,
        namespace: str,
        *,
        tenant_scope: str = "global",
    ) -> EvolveStateObject | None:
        rk = validate_runtime_key(runtime_key)
        ts = validate_tenant_scope(tenant_scope)
        ns = validate_state_namespace(namespace)
        async with self._lock:
            return self._read_locked(rk, ts, ns)

    async def put_state(
        self,
        runtime_key: str,
        namespace: str,
        payload: bytes,
        *,
        tenant_scope: str = "global",
        content_type: str = "application/json",
        schema_version: int = 1,
        updated_by: str | None = None,
        expected_etag: str | None = None,
        create_only: bool = False,
        max_bytes: int = DEFAULT_MAX_STATE_BYTES,
    ) -> EvolveStateObject:
        rk = validate_runtime_key(runtime_key)
        ts = validate_tenant_scope(tenant_scope)
        ns = validate_state_namespace(namespace)
        raw = bytes(payload)
        async with self._lock:
            existing = self._read_locked(rk, ts, ns)
            sha256, etag = _check_cas_and_guards(
                runtime_key=rk,
                namespace=ns,
                payload=raw,
                existing=existing,
                expected_etag=expected_etag,
                create_only=create_only,
                max_bytes=max_bytes,
                leak_markers=self._leak_markers,
            )
            now = _utc_now()
            data_path, meta_path = self._paths(rk, ts, ns)
            self._atomic_write(data_path, raw)
            meta_bytes = json.dumps(
                {
                    "content_type": content_type or "application/json",
                    "sha256": sha256,
                    "etag": etag,
                    "schema_version": schema_version,
                    "updated_by": updated_by,
                    "updated_at": now.isoformat(),
                },
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
            self._atomic_write(meta_path, meta_bytes)
            return EvolveStateObject(
                runtime_key=rk,
                tenant_scope=ts,
                namespace=ns,
                content_type=content_type or "application/json",
                payload=raw,
                sha256=sha256,
                etag=etag,
                size_bytes=len(raw),
                schema_version=schema_version,
                updated_by=updated_by,
                updated_at=now,
            )

    async def delete_state(
        self,
        runtime_key: str,
        namespace: str,
        *,
        tenant_scope: str = "global",
        expected_etag: str | None = None,
    ) -> bool:
        rk = validate_runtime_key(runtime_key)
        ts = validate_tenant_scope(tenant_scope)
        ns = validate_state_namespace(namespace)
        norm_expected = parse_strict_cas_etag(expected_etag, runtime_key=rk, namespace=ns)
        async with self._lock:
            existing = self._read_locked(rk, ts, ns)
            if existing is None:
                return False
            if (
                norm_expected is not None
                and parse_strict_cas_etag(existing.etag, runtime_key=rk, namespace=ns) != norm_expected
            ):
                raise EvolveStateConflictError(
                    f"删除演进状态 {ns} ETag 不匹配。",
                    runtime_key=rk,
                    namespace=ns,
                    expected_etag=norm_expected,
                    actual_etag=existing.etag,
                )
            data_path, meta_path = self._paths(rk, ts, ns)
            data_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            return True


async def copy_evolve_state(
    source_store: EvolveStateStore,
    target_store: EvolveStateStore,
    *,
    runtime_key: str,
    tenant_scope: str = "global",
    namespaces: Sequence[str] | None = None,
    dry_run: bool = False,
    max_bytes: int = DEFAULT_MAX_STATE_BYTES,
    leak_markers: Sequence[str] = (),
    expected_etags: Mapping[str, str] | None = None,
    create_only: bool = False,
) -> dict[str, Any]:
    """无预设方向的通用状态迁移工具（两阶段预检后再写入，支持可选目标 CAS 保护）。"""
    if create_only and expected_etags:
        raise ValueError("create_only=True 与 expected_etags 不能同时指定。")
    rk = validate_runtime_key(runtime_key)
    ts = validate_tenant_scope(tenant_scope)
    eff_max = effective_max_state_bytes(max_bytes)
    target_ns_list = tuple(
        validate_state_namespace(ns)
        for ns in (namespaces if namespaces is not None else sorted(VALID_STATE_NAMESPACES))
    )

    # 阶段 1：全量读取与体积/防泄密/CAS 参数预检，任一项失败时目标存储保持零写入
    staged: list[tuple[str, EvolveStateObject, str | None]] = []
    skipped_missing: list[str] = []
    details: dict[str, dict[str, Any]] = {}
    for ns in target_ns_list:
        obj = await source_store.get_state(rk, ns, tenant_scope=ts)
        if obj is None:
            skipped_missing.append(ns)
            continue
        if len(obj.payload) > eff_max:
            raise EvolveStateTooLargeError(
                f"迁移命名空间 {ns} 体积 {len(obj.payload)} 字节超过上限 {eff_max} 字节。",
                size_bytes=len(obj.payload),
                max_bytes=eff_max,
            )
        scan_state_leak_markers(obj.payload, leak_markers, namespace=ns)
        raw_exp = expected_etags.get(ns) if expected_etags is not None else None
        norm_exp = parse_strict_cas_etag(raw_exp, runtime_key=rk, namespace=ns)
        details[ns] = {"size_bytes": len(obj.payload), "sha256": obj.sha256, "dry_run": dry_run}
        staged.append((ns, obj, norm_exp))

    # 阶段 2：全量预检通过后才执行目标写入
    copied: list[str] = []
    for ns, obj, norm_exp in staged:
        if not dry_run:
            saved = await target_store.put_state(
                rk,
                ns,
                obj.payload,
                tenant_scope=ts,
                content_type=obj.content_type,
                schema_version=obj.schema_version,
                updated_by=obj.updated_by,
                expected_etag=norm_exp,
                create_only=create_only,
                max_bytes=eff_max,
            )
            details[ns]["target_etag"] = saved.etag
        copied.append(ns)

    return {
        "runtime_key": rk,
        "tenant_scope": ts,
        "dry_run": dry_run,
        "copied": copied,
        "skipped_missing": skipped_missing,
        "details": details,
    }

__all__ = [
    "DEFAULT_MAX_STATE_BYTES",
    "EvolveStateConflictError",
    "EvolveStateDecodeError",
    "EvolveStateError",
    "EvolveStateLeakageError",
    "EvolveStateNotFoundError",
    "EvolveStateObject",
    "EvolveStateStore",
    "EvolveStateTooLargeError",
    "FileEvolveStateStore",
    "HARD_MAX_STATE_BYTES",
    "InMemoryEvolveStateStore",
    "VALID_STATE_NAMESPACES",
    "_looks_like_http_error_envelope",
    "compute_state_sha256_and_etag",
    "copy_evolve_state",
    "effective_max_state_bytes",
    "normalize_etag",
    "parse_strict_cas_etag",
    "scan_state_leak_markers",
    "validate_state_namespace",
]
