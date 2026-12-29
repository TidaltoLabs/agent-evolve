"""受 Bearer / HMAC 鉴权的只读分页 REST Trace 拉取器（含退避重试、游标续拉与防泄密清洗）。"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from tidaltolabs.agent_eval import DEFAULT_VERDICT_MARKERS, LeakageError, LeakageTripwire

from tidaltolabs.agent_evolve.target import TraceCase

AuthMode = Literal["bearer", "hmac"]
SleepFn = Callable[[float], Awaitable[None]]


@dataclass(frozen=True, kw_only=True)
class RestTraceSourceConfig:
    """内部只读脱敏 Trace REST 拉取配置。"""

    base_url: str
    runtime_key: str
    endpoint_path: str = "/internal/evolve/traces"
    auth_mode: AuthMode = "bearer"
    auth_token: str = ""
    hmac_secret: str = ""
    hmac_key_id: str = "evolve-worker"
    page_size: int = 50
    max_pages: int = 100
    timeout_sec: float = 30.0
    max_retries: int = 4
    backoff_base_sec: float = 0.25
    backoff_max_sec: float = 8.0
    extra_verdict_markers: tuple[str, ...] = ()
    ignore_fields: tuple[str, ...] = ()
    drop_leaked_cases: bool = False
    extra_headers: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ValueError("base_url 不能为空")
        if not self.runtime_key.strip():
            raise ValueError("runtime_key 不能为空")
        if self.auth_mode == "bearer" and not self.auth_token.strip():
            raise ValueError("bearer 鉴权模式下 auth_token 不能为空")
        if self.auth_mode == "hmac" and not self.hmac_secret.strip():
            raise ValueError("hmac 鉴权模式下 hmac_secret 不能为空")
        if self.page_size < 1:
            raise ValueError("page_size 必须 >= 1")
        if self.max_pages < 1:
            raise ValueError("max_pages 必须 >= 1")
        if self.max_retries < 0:
            raise ValueError("max_retries 不能为负数")


@dataclass(frozen=True, kw_only=True)
class TracePage:
    """单页 Trace 拉取结果。"""

    cases: tuple[TraceCase, ...]
    next_cursor: str | None = None
    has_more: bool = False
    dropped_leaked_count: int = 0


@runtime_checkable
class TraceCursorStore(Protocol):
    """游标断点续拉持久化窄端口。"""

    def load_cursor(self, runtime_key: str) -> str | None: ...

    def save_cursor(self, runtime_key: str, cursor: str | None) -> None: ...


class FileTraceCursorStore:
    """基于本地 JSON 文件的游标持久化存储。"""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def load_cursor(self, runtime_key: str) -> str | None:
        """读取指定 runtime_key 的上次拉取游标。"""
        if not self._path.is_file():
            return None
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, Mapping):
            return None
        value = raw.get(runtime_key)
        return str(value) if isinstance(value, str) and value else None

    def save_cursor(self, runtime_key: str, cursor: str | None) -> None:
        """原子更新指定 runtime_key 的拉取游标。"""
        data: dict[str, str | None] = {}
        if self._path.is_file():
            try:
                loaded = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(loaded, Mapping):
                    data = {str(k): (str(v) if isinstance(v, str) else None) for k, v in loaded.items()}
            except (OSError, ValueError):
                data = {}
        data[runtime_key] = cursor
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
        tmp.replace(self._path)


def build_hmac_headers(
    *,
    method: str,
    path_with_query: str,
    secret: str,
    key_id: str,
    timestamp: int | None = None,
    body: bytes = b"",
) -> dict[str, str]:
    """为内部只读 REST 请求生成 HMAC-SHA256 签名请求头。"""
    ts = str(int(time.time()) if timestamp is None else int(timestamp))
    body_sha = hashlib.sha256(body).hexdigest()
    canonical = f"{method.upper()}\n{path_with_query}\n{ts}\n{body_sha}"
    sig = hmac.new(secret.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256).hexdigest()
    return {
        "X-Evolve-Key-Id": key_id,
        "X-Evolve-Timestamp": ts,
        "X-Evolve-Signature": f"sha256={sig}",
    }


def _parse_retry_after(header_value: str | None) -> float | None:
    """解析 HTTP `Retry-After` 数值秒数；无效或日期格式返回 None。"""
    if not header_value:
        return None
    try:
        delay = float(header_value.strip())
    except ValueError:
        return None
    return delay if delay >= 0.0 else None


class RestTraceSource:
    """通过受鉴权只读内部 REST 拉取脱敏 Trace 样本的客户端。"""

    def __init__(
        self,
        config: RestTraceSourceConfig,
        *,
        cursor_store: TraceCursorStore | None = None,
        client: httpx.AsyncClient | None = None,
        sleep_fn: SleepFn = asyncio.sleep,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self._cursor_store = cursor_store
        self._external_client = client
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn

    def _build_headers(self, full_path_with_query: str) -> dict[str, str]:
        headers = {str(k): str(v) for k, v in self.config.extra_headers.items()}
        headers["Accept"] = "application/json"
        if self.config.auth_mode == "bearer":
            headers["Authorization"] = f"Bearer {self.config.auth_token}"
        else:
            headers.update(
                build_hmac_headers(
                    method="GET",
                    path_with_query=full_path_with_query,
                    secret=self.config.hmac_secret,
                    key_id=self.config.hmac_key_id,
                    timestamp=int(self._clock_fn()),
                )
            )
        return headers

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        if retry_after is not None:
            return min(retry_after, self.config.backoff_max_sec)
        exp = float(self.config.backoff_base_sec * (2**attempt))
        return min(exp, self.config.backoff_max_sec)

    async def _request_json(self, client: httpx.AsyncClient, *, cursor: str | None, limit: int) -> dict[str, Any]:
        params: dict[str, str] = {
            "runtime_key": self.config.runtime_key,
            "limit": str(limit),
        }
        if cursor:
            params["cursor"] = cursor
        url = httpx.URL(self.config.endpoint_path, params=params)
        path_with_query = str(url)

        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            headers = self._build_headers(path_with_query)
            try:
                resp = await client.get(path_with_query, headers=headers)
            except httpx.TransportError as exc:
                last_error = exc
                if attempt >= self.config.max_retries:
                    break
                await self._sleep_fn(self._compute_backoff(attempt))
                continue

            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                last_error = httpx.HTTPStatusError(
                    f"REST trace source returned HTTP {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
                if attempt >= self.config.max_retries:
                    break
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                await self._sleep_fn(self._compute_backoff(attempt, retry_after))
                continue

            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                raise ValueError("REST trace source response must be a JSON object")
            return payload

        assert last_error is not None
        raise last_error

    def _sanitize_cases(self, raw_items: Sequence[Any]) -> tuple[tuple[TraceCase, ...], int]:
        """执行入站 `LeakageTripwire` 清洗，拦截夹带评判标记或答案的样本。"""
        accepted: list[TraceCase] = []
        dropped = 0
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            try:
                LeakageTripwire.assert_no_verdict_markers(
                    item,
                    extra_markers=self.config.extra_verdict_markers,
                    ignore_fields=self.config.ignore_fields,
                    base_markers=DEFAULT_VERDICT_MARKERS,
                )
            except LeakageError:
                if self.config.drop_leaked_cases:
                    dropped += 1
                    continue
                raise
            accepted.append(TraceCase.from_dict(item, default_runtime_key=self.config.runtime_key))
        return tuple(accepted), dropped

    async def fetch_page(
        self,
        *,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> TracePage:
        """拉取单页脱敏 Trace 并执行入站 `LeakageTripwire` 校验。"""
        eff_limit = int(limit if limit is not None else self.config.page_size)
        if self._external_client is not None:
            payload = await self._request_json(self._external_client, cursor=cursor, limit=eff_limit)
        else:
            async with httpx.AsyncClient(
                base_url=self.config.base_url,
                timeout=self.config.timeout_sec,
            ) as client:
                payload = await self._request_json(client, cursor=cursor, limit=eff_limit)

        raw_items = payload.get("items")
        if raw_items is None:
            raw_items = payload.get("cases") or ()
        if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
            raise ValueError("REST trace source items must be a JSON array")

        cases, dropped = self._sanitize_cases(raw_items)
        raw_next = payload.get("next_cursor") if "next_cursor" in payload else payload.get("nextCursor")
        next_cursor = str(raw_next) if isinstance(raw_next, str) and raw_next else None
        has_more = bool(payload.get("has_more", payload.get("hasMore", next_cursor is not None)))
        return TracePage(
            cases=cases,
            next_cursor=next_cursor,
            has_more=has_more,
            dropped_leaked_count=dropped,
        )

    async def fetch_all(
        self,
        *,
        cursor: str | None = None,
        max_cases: int | None = None,
        persist_cursor: bool = True,
    ) -> list[TraceCase]:
        """按游标分页拉取全部可用 Trace（支持断点续拉与单次上限控制）。"""
        current_cursor = cursor
        if current_cursor is None and self._cursor_store is not None:
            current_cursor = self._cursor_store.load_cursor(self.config.runtime_key)

        collected: list[TraceCase] = []
        seen_cursors: set[str] = set()
        for _ in range(self.config.max_pages):
            remaining = None if max_cases is None else max(0, max_cases - len(collected))
            if remaining == 0:
                break
            req_limit = self.config.page_size if remaining is None else min(self.config.page_size, remaining)
            page = await self.fetch_page(cursor=current_cursor, limit=req_limit)
            collected.extend(page.cases)
            if page.next_cursor and page.next_cursor in seen_cursors:
                break
            if page.next_cursor:
                seen_cursors.add(page.next_cursor)
            current_cursor = page.next_cursor
            if persist_cursor and self._cursor_store is not None and current_cursor is not None:
                self._cursor_store.save_cursor(self.config.runtime_key, current_cursor)
            if not page.has_more or not current_cursor:
                break
        return collected


__all__ = [
    "AuthMode",
    "FileTraceCursorStore",
    "RestTraceSource",
    "RestTraceSourceConfig",
    "TraceCursorStore",
    "TracePage",
    "build_hmac_headers",
]
