"""Harness² Worker 双向控制面客户端：Checkpoint 注册与人工审阅回执同步经验库。"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from tidaltolabs.agent_core.checkpoint import (
    HarnessBundle,
    canonical_json_dumps,
    validate_checkpoint_id,
    validate_runtime_key,
)

from tidaltolabs.agent_evolve._async_utils import maybe_await
from tidaltolabs.agent_evolve.library import ExperienceLibraryPort
from tidaltolabs.agent_evolve.target import validate_tenant_scope
from tidaltolabs.agent_evolve.trace_source import (
    AuthMode,
    assert_same_origin,
    build_hmac_headers,
    validate_endpoint_path,
    validate_internal_base_url,
)

_APPROVED_STATUSES: frozenset[str] = frozenset({"approved", "canary", "active"})
_REJECTED_STATUSES: frozenset[str] = frozenset({"rejected"})


def _parse_utc_timestamp(raw: str) -> datetime | None:
    """将 ISO-8601 时间戳解析为 UTC aware datetime（兼容 Z / 偏移量，无时区默认 UTC）。"""
    text = raw.strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = f"{text[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _compute_bundle_sha256(bundle: Mapping[str, Any]) -> str:
    """计算声明式 bundle 规范化 JSON 的 SHA-256 摘要（与 `agent_runtime.compute_bundle_sha256` 同构）。"""
    return hashlib.sha256(canonical_json_dumps(dict(bundle)).encode("utf-8")).hexdigest()


def _sanitize_request_error(
    status_code: int,
    method: str,
    url: httpx.URL,
    label: str,
) -> httpx.HTTPStatusError:
    """构造不含 Authorization / HMAC 凭据头的 HTTP 状态异常。"""
    return httpx.HTTPStatusError(
        f"{label} returned HTTP {status_code}",
        request=httpx.Request(method, url),
        response=httpx.Response(status_code),
    )


async def _read_bounded_json(
    resp: httpx.Response,
    *,
    max_response_bytes: int,
    label: str,
) -> Any:
    """流式读取响应并强制执行字节上限后解析 JSON。"""
    chunks: list[bytes] = []
    total_bytes = 0
    async for chunk in resp.aiter_bytes():
        total_bytes += len(chunk)
        if total_bytes > max_response_bytes:
            raise ValueError(f"{label} response exceeds max_response_bytes ({max_response_bytes})")
        chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw.strip():
        return None
    return json.loads(raw.decode("utf-8"))


@dataclass(frozen=True, kw_only=True)
class ControlPlaneClientConfig:
    """控制面内部 REST 客户端统一配置（强制 SSRF/同源校验与凭据脱敏）。"""

    base_url: str
    auth_mode: AuthMode = "bearer"
    auth_token: str = field(default="", repr=False)
    hmac_secret: str = field(default="", repr=False)
    hmac_key_id: str = "evolve-worker"
    allow_insecure_http: bool = False
    timeout_seconds: float = 30.0
    max_response_bytes: int = 16_777_216
    default_upload_mode: Literal["base64", "multipart"] = "base64"

    def __post_init__(self) -> None:
        validate_internal_base_url(self.base_url, allow_insecure_http=self.allow_insecure_http)
        if self.auth_mode == "bearer" and not self.auth_token.strip():
            raise ValueError("bearer 鉴权模式下 auth_token 不能为空")
        if self.auth_mode == "hmac" and not self.hmac_secret.strip():
            raise ValueError("hmac 鉴权模式下 hmac_secret 不能为空")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds 必须 > 0")
        if self.max_response_bytes < 1:
            raise ValueError("max_response_bytes 必须 >= 1")
        if self.default_upload_mode not in ("base64", "multipart"):
            raise ValueError(
                f"default_upload_mode 仅支持 'base64' 或 'multipart'，实际为: {self.default_upload_mode!r}"
            )

    def build_headers(
        self,
        *,
        method: str,
        path_with_query: str,
        body: bytes = b"",
        timestamp: int | None = None,
    ) -> dict[str, str]:
        """构造 Bearer 或 HMAC-SHA256 鉴权请求头（对请求体字节精确签名）。"""
        headers: dict[str, str] = {"Accept": "application/json"}
        if body:
            headers["Content-Type"] = "application/json"
        if self.auth_mode == "bearer":
            headers["Authorization"] = f"Bearer {self.auth_token}"
        else:
            headers.update(
                build_hmac_headers(
                    method=method,
                    path_with_query=path_with_query,
                    secret=self.hmac_secret,
                    key_id=self.hmac_key_id,
                    timestamp=timestamp,
                    body=body,
                )
            )
        return headers


def _unwrap_checkpoint_response(parsed: Mapping[str, Any]) -> dict[str, Any]:
    """兼容宿主 `response_wrapper` 将响应包裹在 `data` 信封中的情况。"""
    data = parsed.get("data")
    if isinstance(data, Mapping):
        has_top_core = any(
            k in parsed
            for k in (
                "archiveUri",
                "archive_uri",
                "archiveSha256",
                "archive_sha256",
                "checkpointId",
                "checkpoint_id",
            )
        )
        if not has_top_core:
            return dict(data)
    return dict(parsed)


def _normalize_eval_summary(eval_summary: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """确保 `eval_summary` 中嵌套 `gate_verdict.passed` 与顶层 `gatePassed` 双写一致。"""
    if eval_summary is None:
        return None
    normalized = dict(eval_summary)
    gate_verdict = normalized.get("gate_verdict")
    if "gatePassed" not in normalized and isinstance(gate_verdict, Mapping):
        raw_passed = gate_verdict.get("passed")
        if isinstance(raw_passed, bool):
            normalized["gatePassed"] = raw_passed
    return normalized


@runtime_checkable
class CheckpointPublisher(Protocol):
    """存储无关的候选 Checkpoint 注册发布窄端口。"""

    async def register_checkpoint(
        self,
        *,
        runtime_key: str,
        checkpoint_id: str,
        bundle: Mapping[str, Any] | HarnessBundle,
        tenant_scope: str = "global",
        app_version: str = "0.0.0",
        app_base_commit: str = "",
        min_code_version: str = "0.0.0",
        parent_id: str | None = None,
        origin: str = "harness2_evolve",
        evolve_run_id: str | None = None,
        content_sha256: str | None = None,
        eval_summary: Mapping[str, Any] | None = None,
        archive_path: str | Path | None = None,
        archive_bytes: bytes | None = None,
        archive_uri: str | None = None,
        archive_sha256: str | None = None,
        status: Literal["draft", "eval_passed"] = "eval_passed",
        upload_mode: Literal["base64", "multipart"] | None = None,
    ) -> dict[str, Any]: ...


@runtime_checkable
class ReviewFeedbackSyncer(Protocol):
    """存储无关的人工审阅回执同步窄端口。"""

    async def sync(
        self,
        *,
        since: str | None = None,
        limit: int | None = None,
    ) -> ReviewSyncResult: ...


@runtime_checkable
class ReviewSyncStatePort(Protocol):
    """人工审阅同步游标与去重集合持久化窄端口（同时兼容同步与异步实现）。"""

    def load(self) -> tuple[str | None, set[str]] | Awaitable[tuple[str | None, set[str]]]: ...

    def save(self, since: str | None, processed: set[str]) -> None | Awaitable[None]: ...


class FileReviewSyncStateStore:
    """基于本地 JSON 文件的防软链原子审阅同步状态存储。"""

    def __init__(self, state_path: str | Path) -> None:
        self.state_path = Path(state_path)

    def load(self) -> tuple[str | None, set[str]]:
        if self.state_path.is_symlink():
            raise ValueError(f"state_path 严禁为符号链接: {self.state_path}")
        if not self.state_path.is_file():
            return None, set()
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None, set()
        if not isinstance(raw, Mapping):
            return None, set()
        raw_since = raw.get("since")
        since = str(raw_since) if isinstance(raw_since, str) and raw_since.strip() else None
        raw_processed = raw.get("processed")
        processed = (
            {str(item) for item in raw_processed if isinstance(item, str) and item}
            if isinstance(raw_processed, list)
            else set()
        )
        return since, processed

    def save(self, since: str | None, processed: set[str]) -> None:
        if self.state_path.is_symlink():
            raise ValueError(f"state_path 严禁为符号链接: {self.state_path}")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "since": since,
                "processed": sorted(processed),
            },
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        fd, tmp_name = tempfile.mkstemp(
            prefix=".review_sync_",
            suffix=".tmp",
            dir=str(self.state_path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_path, self.state_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise


class RestCheckpointPublisher:
    """向控制面 `POST /internal/evolve/checkpoints` 幂等注册候选 Checkpoint。"""

    def __init__(
        self,
        config: ControlPlaneClientConfig,
        *,
        endpoint_path: str = "/internal/evolve/checkpoints",
        client: httpx.AsyncClient | None = None,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self.endpoint_path = validate_endpoint_path(endpoint_path)
        self._base_origin = validate_internal_base_url(
            config.base_url,
            allow_insecure_http=config.allow_insecure_http,
        )
        self._client = client
        self._clock_fn = clock_fn

    def __repr__(self) -> str:
        return (
            f"RestCheckpointPublisher(base_url={self.config.base_url!r}, "
            f"endpoint_path={self.endpoint_path!r}, auth_mode={self.config.auth_mode!r}, "
            f"allow_insecure_http={self.config.allow_insecure_http!r})"
        )

    async def register_checkpoint(
        self,
        *,
        runtime_key: str,
        checkpoint_id: str,
        bundle: Mapping[str, Any] | HarnessBundle,
        tenant_scope: str = "global",
        app_version: str = "0.0.0",
        app_base_commit: str = "",
        min_code_version: str = "0.0.0",
        parent_id: str | None = None,
        origin: str = "harness2_evolve",
        evolve_run_id: str | None = None,
        content_sha256: str | None = None,
        eval_summary: Mapping[str, Any] | None = None,
        archive_path: str | Path | None = None,
        archive_bytes: bytes | None = None,
        archive_uri: str | None = None,
        archive_sha256: str | None = None,
        status: Literal["draft", "eval_passed"] = "eval_passed",
        upload_mode: Literal["base64", "multipart"] | None = None,
    ) -> dict[str, Any]:
        """构造对齐 `WorkerCheckpointRegisterBody` 的载荷并幂等注册候选 Checkpoint。"""
        eff_upload_mode = self.config.default_upload_mode if upload_mode is None else upload_mode
        if eff_upload_mode not in ("base64", "multipart"):
            raise ValueError(f"upload_mode 仅支持 'base64' 或 'multipart'，实际为: {eff_upload_mode!r}")
        if archive_path is not None and archive_bytes is not None:
            raise ValueError("archive_path 与 archive_bytes 不得同时提供")

        clean_rk = validate_runtime_key(runtime_key)
        clean_cid = validate_checkpoint_id(checkpoint_id)
        clean_scope = validate_tenant_scope(tenant_scope)
        if parent_id is not None:
            validate_checkpoint_id(parent_id)

        bundle_dict = bundle.to_dict() if isinstance(bundle, HarnessBundle) else dict(bundle)
        computed_sha = _compute_bundle_sha256(bundle_dict)
        if content_sha256 is not None:
            actual_sha = content_sha256.strip().lower()
            if actual_sha != computed_sha:
                raise ValueError("content_sha256 与 bundle 规范化 SHA-256 摘要不一致")
            final_content_sha = actual_sha
        else:
            final_content_sha = computed_sha

        final_archive_sha = archive_sha256.strip().lower() if archive_sha256 else None
        raw_archive: bytes | None = None
        archive_base64: str | None = None
        if archive_bytes is not None:
            raw_archive = bytes(archive_bytes)
            computed_arch_sha = hashlib.sha256(raw_archive).hexdigest()
            if final_archive_sha is not None and final_archive_sha != computed_arch_sha:
                raise ValueError("archive_sha256 与内存归档字节实际 SHA-256 不一致")
            final_archive_sha = computed_arch_sha
            if eff_upload_mode == "base64":
                archive_base64 = base64.b64encode(raw_archive).decode("ascii")
        elif archive_path is not None:
            path = Path(archive_path)
            if path.is_symlink():
                raise ValueError(f"archive_path 严禁为符号链接: {path}")
            if not path.is_file():
                raise ValueError(f"archive_path 不存在或不是普通文件: {path}")
            raw_archive = path.read_bytes()
            computed_arch_sha = hashlib.sha256(raw_archive).hexdigest()
            if final_archive_sha is not None and final_archive_sha != computed_arch_sha:
                raise ValueError("archive_sha256 与本地归档文件实际 SHA-256 不一致")
            final_archive_sha = computed_arch_sha
            if eff_upload_mode == "base64":
                archive_base64 = base64.b64encode(raw_archive).decode("ascii")

        payload: dict[str, Any] = {
            "runtimeKey": clean_rk,
            "checkpointId": clean_cid,
            "tenantScope": clean_scope,
            "appVersion": app_version,
            "appBaseCommit": app_base_commit,
            "minCodeVersion": min_code_version,
            "parentId": parent_id,
            "origin": origin,
            "evolveRunId": evolve_run_id,
            "bundle": bundle_dict,
            "contentSha256": final_content_sha,
            "evalSummary": _normalize_eval_summary(eval_summary),
            "archiveUri": archive_uri,
            "archiveSha256": final_archive_sha,
            "status": status,
        }
        if eff_upload_mode == "base64":
            payload["archiveBase64"] = archive_base64

        endpoint = validate_endpoint_path(self.endpoint_path)

        async def _send(client: httpx.AsyncClient) -> dict[str, Any]:
            if eff_upload_mode == "multipart":
                payload_json = json.dumps(payload, ensure_ascii=False)
                if raw_archive is not None:
                    tmp_req = client.build_request(
                        "POST",
                        endpoint,
                        data={"payload": payload_json},
                        files={"archive": (f"{clean_cid}.tar.gz", raw_archive, "application/gzip")},
                    )
                else:
                    # 仅传 payload 字段时仍以 multipart/form-data 编码，避免退化为 form-urlencoded
                    tmp_req = client.build_request(
                        "POST",
                        endpoint,
                        files={"payload": (None, payload_json)},
                    )
                exact_body_bytes = tmp_req.read()
                multipart_content_type = tmp_req.headers["Content-Type"]
                headers = self.config.build_headers(
                    method="POST",
                    path_with_query=endpoint,
                    body=exact_body_bytes,
                    timestamp=int(self._clock_fn()),
                )
                # 保留 multipart 生成的 boundary Content-Type，严禁被 application/json 覆写
                headers["Content-Type"] = multipart_content_type
                req = client.build_request("POST", endpoint, content=exact_body_bytes, headers=headers)
            else:
                body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                headers = self.config.build_headers(
                    method="POST",
                    path_with_query=endpoint,
                    body=body_bytes,
                    timestamp=int(self._clock_fn()),
                )
                req = client.build_request("POST", endpoint, content=body_bytes, headers=headers)
            assert_same_origin(self._base_origin, req.url)
            resp = await client.send(req, stream=True, follow_redirects=False)
            try:
                assert_same_origin(self._base_origin, resp.url)
                if 300 <= resp.status_code < 400:
                    location = resp.headers.get("location")
                    if location:
                        assert_same_origin(self._base_origin, resp.url.join(location))
                    raise _sanitize_request_error(
                        resp.status_code,
                        req.method,
                        req.url,
                        "REST checkpoint publisher redirect rejected",
                    )
                if resp.status_code >= 400:
                    raise _sanitize_request_error(
                        resp.status_code,
                        req.method,
                        req.url,
                        "REST checkpoint publisher",
                    )
                parsed = await _read_bounded_json(
                    resp,
                    max_response_bytes=self.config.max_response_bytes,
                    label="REST checkpoint publisher",
                )
            finally:
                await resp.aclose()
            if parsed is None:
                return {}
            if not isinstance(parsed, Mapping):
                raise ValueError("REST checkpoint publisher response must be a JSON object")
            return _unwrap_checkpoint_response(parsed)

        if self._client is not None:
            return await _send(self._client)
        async with httpx.AsyncClient(
            base_url=self.config.base_url,
            timeout=self.config.timeout_seconds,
            follow_redirects=False,
        ) as client:
            return await _send(client)


@dataclass(frozen=True, kw_only=True)
class ReviewSyncResult:
    """人工审阅批注同步回流经验库的结果摘要。"""

    fetched_count: int = 0
    applied_count: int = 0
    skipped_count: int = 0
    last_cursor: str | None = None


def _review_dedup_key(checkpoint_id: str, status: str, reviewed_at: str) -> str:
    return json.dumps([checkpoint_id, status, reviewed_at], ensure_ascii=False, separators=(",", ":"))


class RestReviewFeedbackSyncer:
    """从控制面 `GET /internal/evolve/reviews` 幂等拉取人工审阅批注并回流 `ExperienceLibrary`。"""

    def __init__(
        self,
        config: ControlPlaneClientConfig,
        library: ExperienceLibraryPort,
        *,
        runtime_key: str,
        tenant_scope: str = "global",
        state_path: str | Path | None = None,
        state_store: ReviewSyncStatePort | None = None,
        endpoint_path: str = "/internal/evolve/reviews",
        page_limit: int = 50,
        client: httpx.AsyncClient | None = None,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self.library = library
        self.runtime_key = validate_runtime_key(runtime_key)
        self.tenant_scope = validate_tenant_scope(tenant_scope)
        self.endpoint_path = validate_endpoint_path(endpoint_path)
        self._base_origin = validate_internal_base_url(
            config.base_url,
            allow_insecure_http=config.allow_insecure_http,
        )
        if page_limit < 1 or page_limit > 200:
            raise ValueError("page_limit 必须在 [1, 200] 区间内")
        self.page_limit = page_limit
        if state_store is not None:
            self._state_store: ReviewSyncStatePort = state_store
            self.state_path: Path | None = Path(state_path) if state_path is not None else None
        elif state_path is not None:
            self.state_path = Path(state_path)
            self._state_store = FileReviewSyncStateStore(self.state_path)
        elif hasattr(library, "library_dir"):
            lib_dir = library.library_dir
            self.state_path = Path(lib_dir) / f".review_sync_state_{self.tenant_scope}.json"
            self._state_store = FileReviewSyncStateStore(self.state_path)
        else:
            raise ValueError("无本地 library_dir 的经验库必须显式注入 state_store 或 state_path")
        self._client = client
        self._clock_fn = clock_fn

    def __repr__(self) -> str:
        return (
            f"RestReviewFeedbackSyncer(base_url={self.config.base_url!r}, "
            f"runtime_key={self.runtime_key!r}, tenant_scope={self.tenant_scope!r}, "
            f"endpoint_path={self.endpoint_path!r}, auth_mode={self.config.auth_mode!r})"
        )

    def _load_state(self) -> tuple[str | None, set[str]]:
        if self.state_path is None:
            raise RuntimeError("当前 syncer 使用外部 state_store，请通过异步 sync() 访问")
        return FileReviewSyncStateStore(self.state_path).load()

    def _save_state(self, since: str | None, processed: set[str]) -> None:
        if self.state_path is None:
            raise RuntimeError("当前 syncer 使用外部 state_store，请通过异步 sync() 访问")
        FileReviewSyncStateStore(self.state_path).save(since, processed)

    @staticmethod
    def _extract_items(parsed: Any) -> list[Mapping[str, Any]]:
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, Mapping)]
        if isinstance(parsed, Mapping):
            for key in ("items", "data", "reviews"):
                candidate = parsed.get(key)
                if isinstance(candidate, list):
                    return [item for item in candidate if isinstance(item, Mapping)]
        raise ValueError("REST review feedback response must be a JSON array or wrapped list object")

    async def sync(
        self,
        *,
        since: str | None = None,
        limit: int | None = None,
    ) -> ReviewSyncResult:
        """拉取人工审阅回执，按 `(checkpoint_id, status, reviewed_at)` 去重后写入经验库。"""
        saved_since, processed_raw = await maybe_await(self._state_store.load())
        processed = set(processed_raw)
        eff_since = since if since is not None else saved_since
        eff_limit = int(limit if limit is not None else self.page_limit)
        if eff_limit < 1 or eff_limit > 200:
            raise ValueError("limit 必须在 [1, 200] 区间内")

        endpoint = validate_endpoint_path(self.endpoint_path)
        params: dict[str, str] = {
            "runtimeKey": self.runtime_key,
            "tenantScope": self.tenant_scope,
            "limit": str(eff_limit),
        }
        if eff_since:
            params["since"] = eff_since
        url = httpx.URL(endpoint, params=params)
        path_with_query = str(url)
        headers = self.config.build_headers(
            method="GET",
            path_with_query=path_with_query,
            timestamp=int(self._clock_fn()),
        )

        async def _fetch(client: httpx.AsyncClient) -> Any:
            req = client.build_request("GET", path_with_query, headers=headers)
            assert_same_origin(self._base_origin, req.url)
            resp = await client.send(req, stream=True, follow_redirects=False)
            try:
                assert_same_origin(self._base_origin, resp.url)
                if 300 <= resp.status_code < 400:
                    location = resp.headers.get("location")
                    if location:
                        assert_same_origin(self._base_origin, resp.url.join(location))
                    raise _sanitize_request_error(
                        resp.status_code,
                        req.method,
                        req.url,
                        "REST review feedback syncer redirect rejected",
                    )
                if resp.status_code >= 400:
                    raise _sanitize_request_error(
                        resp.status_code,
                        req.method,
                        req.url,
                        "REST review feedback syncer",
                    )
                return await _read_bounded_json(
                    resp,
                    max_response_bytes=self.config.max_response_bytes,
                    label="REST review feedback syncer",
                )
            finally:
                await resp.aclose()

        if self._client is not None:
            parsed = await _fetch(self._client)
        else:
            async with httpx.AsyncClient(
                base_url=self.config.base_url,
                timeout=self.config.timeout_seconds,
                follow_redirects=False,
            ) as client:
                parsed = await _fetch(client)

        items = self._extract_items(parsed)
        applied = 0
        skipped = 0
        next_cursor = eff_since
        next_cursor_dt = _parse_utc_timestamp(next_cursor) if next_cursor is not None else None

        for item in items:
            raw_rk = item.get("runtimeKey") or item.get("runtime_key")
            if raw_rk is not None and str(raw_rk).strip() != self.runtime_key:
                raise ValueError(
                    f"审阅回执 runtime_key 不匹配（拒绝跨运行时数据）: "
                    f"expected={self.runtime_key!r}, actual={str(raw_rk)!r}"
                )
            raw_scope = item.get("tenantScope") or item.get("tenant_scope")
            if raw_scope is not None and str(raw_scope).strip() != self.tenant_scope:
                raise ValueError(
                    f"审阅回执 tenant_scope 不匹配（拒绝跨租户数据）: "
                    f"expected={self.tenant_scope!r}, actual={str(raw_scope)!r}"
                )
            checkpoint_id = str(item.get("checkpointId") or item.get("checkpoint_id") or "").strip()
            status = str(item.get("status") or "").strip().lower()
            reviewed_at = str(item.get("reviewedAt") or item.get("reviewed_at") or "").strip()
            if not checkpoint_id or not status or not reviewed_at:
                skipped += 1
                continue

            reviewed_dt = _parse_utc_timestamp(reviewed_at)
            if next_cursor is None:
                next_cursor = reviewed_at
                next_cursor_dt = reviewed_dt
            elif reviewed_dt is not None and next_cursor_dt is not None:
                if reviewed_dt > next_cursor_dt:
                    next_cursor = reviewed_at
                    next_cursor_dt = reviewed_dt
            elif reviewed_at > next_cursor:
                next_cursor = reviewed_at
                next_cursor_dt = reviewed_dt

            dedup_key = _review_dedup_key(checkpoint_id, status, reviewed_at)
            if dedup_key in processed:
                skipped += 1
                continue

            if status in _APPROVED_STATUSES:
                approved = True
            elif status in _REJECTED_STATUSES:
                approved = False
            else:
                skipped += 1
                continue

            raw_note = item.get("reviewNote") if "reviewNote" in item else item.get("review_note")
            note = str(raw_note or "").strip() or f"状态变更为 {status}"
            raw_reviewer = (
                item.get("reviewedByName")
                or item.get("reviewed_by_name")
                or item.get("reviewedBy")
                or item.get("reviewed_by")
                or "human"
            )
            reviewer = str(raw_reviewer).strip() or "human"

            await maybe_await(
                self.library.record_human_review(
                    checkpoint_id,
                    approved=approved,
                    note=note,
                    reviewer=reviewer,
                )
            )
            processed.add(dedup_key)
            applied += 1

        if items or (eff_since is not None and saved_since != eff_since):
            await maybe_await(self._state_store.save(next_cursor, processed))

        return ReviewSyncResult(
            fetched_count=len(items),
            applied_count=applied,
            skipped_count=skipped,
            last_cursor=next_cursor,
        )


__all__ = [
    "CheckpointPublisher",
    "ControlPlaneClientConfig",
    "FileReviewSyncStateStore",
    "RestCheckpointPublisher",
    "RestReviewFeedbackSyncer",
    "ReviewFeedbackSyncer",
    "ReviewSyncResult",
    "ReviewSyncStatePort",
]
