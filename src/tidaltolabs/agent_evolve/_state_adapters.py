"""远端 REST 与对象存储 `EvolveStateStore` 平权适配器（严守 C100）。"""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx
from tidaltolabs.agent_core.checkpoint import validate_runtime_key

from tidaltolabs.agent_evolve._async_utils import maybe_await
from tidaltolabs.agent_evolve._state_core import (
    DEFAULT_MAX_STATE_BYTES,
    HARD_MAX_STATE_BYTES,
    EvolveStateConflictError,
    EvolveStateDecodeError,
    EvolveStateError,
    EvolveStateLeakageError,
    EvolveStateObject,
    EvolveStateTooLargeError,
    _check_cas_and_guards,
    _looks_like_http_error_envelope,
    _parse_iso_utc,
    _utc_now,
    compute_state_sha256_and_etag,
    effective_max_state_bytes,
    normalize_etag,
    parse_strict_cas_etag,
    validate_state_namespace,
)
from tidaltolabs.agent_evolve.target import validate_tenant_scope
from tidaltolabs.agent_evolve.trace_source import (
    AuthMode,
    assert_same_origin,
    build_hmac_headers,
    validate_endpoint_path,
    validate_internal_base_url,
)


class RestEvolveStateStore:
    """面向控制面 `GET/PUT /internal/evolve/state/{namespace}` 的 `EvolveStateStore` 适配器。"""

    def __init__(
        self,
        *,
        base_url: str,
        endpoint_prefix: str = "/internal/evolve/state",
        auth_mode: AuthMode = "bearer",
        auth_token: str = "",
        hmac_secret: str = "",
        hmac_key_id: str = "evolve-worker",
        allow_insecure_http: bool = False,
        timeout_seconds: float = 30.0,
        max_response_bytes: int = HARD_MAX_STATE_BYTES,
        client: httpx.AsyncClient | None = None,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.base_url = base_url
        self._base_origin = validate_internal_base_url(base_url, allow_insecure_http=allow_insecure_http)
        self.endpoint_prefix = validate_endpoint_path(endpoint_prefix).rstrip("/")
        self.auth_mode: AuthMode = auth_mode
        self._auth_token = auth_token
        self._hmac_secret = hmac_secret
        self.hmac_key_id = hmac_key_id
        self.allow_insecure_http = allow_insecure_http
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds 必须为有限且 > 0 的数值")
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes < 1
        ):
            raise ValueError("max_response_bytes 必须为 >= 1 的整数")
        self.timeout_seconds = float(timeout_seconds)
        self.max_response_bytes = max_response_bytes
        self._client = client
        self._clock_fn = clock_fn
        if auth_mode == "bearer" and not auth_token.strip():
            raise ValueError("bearer 鉴权模式下 auth_token 不能为空")
        if auth_mode == "hmac" and not hmac_secret.strip():
            raise ValueError("hmac 鉴权模式下 hmac_secret 不能为空")

    def __repr__(self) -> str:
        return (
            f"RestEvolveStateStore(base_url={self.base_url!r}, "
            f"endpoint_prefix={self.endpoint_prefix!r}, auth_mode={self.auth_mode!r})"
        )

    def _build_headers(
        self,
        *,
        method: str,
        path_with_query: str,
        body: bytes = b"",
        content_type: str | None = None,
        extra: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if content_type:
            headers["Content-Type"] = content_type
        if self.auth_mode == "bearer":
            headers["Authorization"] = f"Bearer {self._auth_token}"
        else:
            headers.update(
                build_hmac_headers(
                    method=method,
                    path_with_query=path_with_query,
                    secret=self._hmac_secret,
                    key_id=self.hmac_key_id,
                    timestamp=int(self._clock_fn()),
                    body=body,
                )
            )
        if extra:
            headers.update(extra)
        return headers

    async def _send_bounded(
        self,
        req_builder: Callable[[httpx.AsyncClient], httpx.Request],
    ) -> tuple[int, httpx.Headers, bytes]:
        async def _do(client: httpx.AsyncClient) -> tuple[int, httpx.Headers, bytes]:
            req = req_builder(client)
            assert_same_origin(self._base_origin, req.url)
            resp = await client.send(req, stream=True, follow_redirects=False)
            try:
                assert_same_origin(self._base_origin, resp.url)
                if 300 <= resp.status_code < 400:
                    location = resp.headers.get("location")
                    if location:
                        assert_same_origin(self._base_origin, resp.url.join(location))
                    raise EvolveStateError(
                        "STATE_REDIRECT_REJECTED",
                        f"远端状态服务重定向被拒绝 (HTTP {resp.status_code})。",
                        status_code=resp.status_code,
                    )
                buf = bytearray()
                async for chunk in resp.aiter_bytes():
                    if len(buf) + len(chunk) > self.max_response_bytes:
                        raise EvolveStateTooLargeError(
                            f"状态接口响应超过上限 {self.max_response_bytes} 字节。",
                            max_bytes=self.max_response_bytes,
                        )
                    buf.extend(chunk)
                return resp.status_code, resp.headers, bytes(buf)
            finally:
                await resp.aclose()

        if self._client is not None:
            return await _do(self._client)
        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout_seconds,
            follow_redirects=False,
        ) as client:
            return await _do(client)

    @staticmethod
    def _map_error(status: int, rk: str, ns: str, body: bytes) -> None:
        if status == 412:
            raise EvolveStateConflictError(f"远端状态 {ns} ETag 校验冲突 (HTTP 412)。", runtime_key=rk, namespace=ns)
        if status == 413:
            raise EvolveStateTooLargeError(f"远端状态 {ns} 体积超限 (HTTP 413)。")
        if status == 422:
            detail = ""
            try:
                parsed = json.loads(body.decode("utf-8"))
                if isinstance(parsed, Mapping):
                    detail = str(parsed.get("code") or parsed.get("error") or parsed.get("message") or "")
            except Exception:
                detail = ""
            if "LEAK" in detail.upper() or "泄密" in detail or "PRIVATE KEY" in detail.upper():
                raise EvolveStateLeakageError(f"远端状态 {ns} 命中防泄密规则 (HTTP 422)。", namespace=ns)
            raise EvolveStateLeakageError(f"远端状态 {ns} 校验拒绝 (HTTP 422)。", namespace=ns)
        if status >= 400:
            raise EvolveStateError("STATE_HTTP_ERROR", f"远端状态服务返回 HTTP {status}。", status_code=status)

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
        endpoint = f"{self.endpoint_prefix}/{ns}"
        path_with_query = str(httpx.URL(endpoint, params={"runtimeKey": rk, "tenantScope": ts}))
        headers = self._build_headers(method="GET", path_with_query=path_with_query)
        status, resp_headers, body = await self._send_bounded(
            lambda c: c.build_request("GET", path_with_query, headers=headers)
        )
        if status == 404:
            return None
        self._map_error(status, rk, ns, body)
        sha256, fallback_etag = compute_state_sha256_and_etag(body)
        etag = normalize_etag(resp_headers.get("ETag")) or resp_headers.get("X-Content-Sha256") or fallback_etag
        raw_ver = resp_headers.get("X-Schema-Version") or "1"
        try:
            schema_version = int(raw_ver)
        except ValueError:
            schema_version = 1
        updated_at = _parse_iso_utc(resp_headers.get("X-Updated-At")) or _utc_now()
        ctype = (resp_headers.get("Content-Type") or "application/json").split(";", 1)[0].strip().lower()
        if ctype in ("text/html", "application/problem+json"):
            raise EvolveStateDecodeError(
                f"远端状态 {ns} 返回不支持的 Content-Type={ctype}（请检查服务端 HTTP 状态码与路由映射）。",
                runtime_key=rk,
                namespace=ns,
                content_type=ctype,
            )
        if body.strip():
            jsonl_expected: dict[str, tuple[str, ...]] = {
                "trace_pool": ("case_id", "caseId"),
                "experience_library": ("kind", "entry_id", "checkpoint_id"),
            }
            json_expected: dict[str, tuple[str, ...]] = {
                "trace_cursor": (rk, f"{rk}::{ts}", "cursor", "last_cursor", "version", "entries"),
                "review_cursor": ("since", "processed", "cursor", "last_cursor", "version", "entries"),
                "epoch_meta": (
                    "epoch_id",
                    "runtime_key",
                    "app_version",
                    "app_base_commit",
                    "initial_commit",
                    "version",
                    "entries",
                ),
            }
            if ns in jsonl_expected and (
                ctype in ("application/json", "application/x-ndjson", "application/ndjson", "text/plain")
                or ctype.endswith("json")
            ):
                try:
                    decoded_text = body.decode("utf-8-sig").strip()
                    parsed_body = json.loads(decoded_text) if decoded_text.startswith("{") else None
                except (UnicodeDecodeError, ValueError):
                    parsed_body = None
                if _looks_like_http_error_envelope(parsed_body, expected_keys=jsonl_expected[ns]):
                    raise EvolveStateDecodeError(
                        f"远端状态 {ns} 返回 Content-Type={ctype} 且主体疑似 HTTP 错误信封；"
                        "请检查服务端 HTTP 状态码与 Content-Type（例如 404 被误降级为 HTTP 200）。",
                        runtime_key=rk,
                        namespace=ns,
                        content_type=ctype,
                    )
            elif ns in json_expected and ctype.endswith("json"):
                try:
                    parsed_body = json.loads(body.decode("utf-8-sig"))
                except (UnicodeDecodeError, ValueError):
                    parsed_body = None
                if _looks_like_http_error_envelope(parsed_body, expected_keys=json_expected[ns]):
                    raise EvolveStateDecodeError(
                        f"远端状态 {ns} 返回主体疑似 HTTP 错误信封；"
                        "请检查服务端 HTTP 状态码与 Content-Type（例如 404 被误降级为 HTTP 200）。",
                        runtime_key=rk,
                        namespace=ns,
                        content_type=ctype,
                    )
        return EvolveStateObject(
            runtime_key=rk,
            tenant_scope=ts,
            namespace=ns,
            content_type=ctype or "application/json",
            payload=body,
            sha256=resp_headers.get("X-Content-Sha256") or sha256,
            etag=etag,
            size_bytes=len(body),
            schema_version=schema_version,
            updated_by=resp_headers.get("X-Updated-By"),
            updated_at=updated_at,
        )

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
        _ = updated_by
        rk = validate_runtime_key(runtime_key)
        ts = validate_tenant_scope(tenant_scope)
        ns = validate_state_namespace(namespace)
        raw = bytes(payload)
        eff_max = effective_max_state_bytes(max_bytes)
        if len(raw) > eff_max:
            raise EvolveStateTooLargeError(
                f"演进状态 {ns} 体积 {len(raw)} 字节超过上限 {eff_max} 字节。",
                size_bytes=len(raw),
                max_bytes=eff_max,
            )
        endpoint = f"{self.endpoint_prefix}/{ns}"
        path_with_query = str(
            httpx.URL(
                endpoint,
                params={"runtimeKey": rk, "tenantScope": ts, "schemaVersion": str(schema_version)},
            )
        )
        extra_headers: dict[str, str] = {}
        if create_only and expected_etag is not None:
            raise ValueError("create_only=True 与 expected_etag 不能同时指定。")
        if create_only:
            extra_headers["If-None-Match"] = "*"
        elif expected_etag is not None:
            strict_etag = parse_strict_cas_etag(expected_etag, runtime_key=rk, namespace=ns)
            assert strict_etag is not None
            extra_headers["If-Match"] = f'"{strict_etag}"'
        headers = self._build_headers(
            method="PUT",
            path_with_query=path_with_query,
            body=raw,
            content_type=content_type or "application/json",
            extra=extra_headers,
        )
        status, resp_headers, body = await self._send_bounded(
            lambda c: c.build_request("PUT", path_with_query, content=raw, headers=headers)
        )
        self._map_error(status, rk, ns, body)
        parsed = json.loads(body.decode("utf-8")) if body.strip() else {}
        data = parsed.get("data", parsed) if isinstance(parsed, Mapping) else {}
        if not isinstance(data, Mapping):
            data = {}
        sha256, fallback_etag = compute_state_sha256_and_etag(raw)
        etag = normalize_etag(str(data.get("etag") or resp_headers.get("ETag") or "")) or fallback_etag
        updated_at = _parse_iso_utc(str(data.get("updatedAt") or "")) or _utc_now()
        return EvolveStateObject(
            runtime_key=rk,
            tenant_scope=ts,
            namespace=ns,
            content_type=str(data.get("contentType") or content_type or "application/json"),
            payload=raw,
            sha256=str(data.get("sha256") or sha256),
            etag=etag,
            size_bytes=len(raw),
            schema_version=int(data.get("schemaVersion") or schema_version),
            updated_by=str(data["updatedBy"]) if data.get("updatedBy") else None,
            updated_at=updated_at,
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
        endpoint = f"{self.endpoint_prefix}/{ns}"
        path_with_query = str(httpx.URL(endpoint, params={"runtimeKey": rk, "tenantScope": ts}))
        extra: dict[str, str] = {}
        norm_expected = parse_strict_cas_etag(expected_etag, runtime_key=rk, namespace=ns)
        if norm_expected is not None:
            extra["If-Match"] = f'"{norm_expected}"'
        headers = self._build_headers(method="DELETE", path_with_query=path_with_query, extra=extra)
        status, _, body = await self._send_bounded(
            lambda c: c.build_request("DELETE", path_with_query, headers=headers)
        )
        if status == 404:
            return False
        self._map_error(status, rk, ns, body)
        return True


def _validate_object_prefix(prefix: str) -> str:
    """校验对象存储前缀，严禁空串、绝对路径、反斜杠、控制字符与 `..` 穿越段。"""
    if not isinstance(prefix, str):
        raise ValueError("ObjectStorageEvolveStateStore.prefix 必须为字符串")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in prefix) or "\\" in prefix:
        raise ValueError(f"对象存储前缀包含非法字符: {prefix!r}")
    stripped = prefix.strip("/")
    if not stripped:
        raise ValueError("ObjectStorageEvolveStateStore.prefix 不能为空")
    parts = stripped.split("/")
    for part in parts:
        if not part or part in (".", ".."):
            raise ValueError(f"对象存储前缀包含非法路径段: {prefix!r}")
    return "/".join(parts)


class ObjectStorageEvolveStateStore:
    """鸭子兼容对象存储后端（`put_bytes`/`get_bytes`/`delete_object`）的状态适配器，零 `agent_runtime` 导入。"""

    def __init__(
        self,
        backend: Any,
        *,
        prefix: str = "evolve-state",
        leak_markers: Sequence[str] = (),
        max_read_bytes: int = HARD_MAX_STATE_BYTES,
    ) -> None:
        self._backend = backend
        self.prefix = _validate_object_prefix(prefix)
        self._leak_markers = tuple(m for m in leak_markers if m)
        self._max_read_bytes = effective_max_state_bytes(max_read_bytes)
        self._lock = asyncio.Lock()

    def _key(self, rk: str, ts: str, ns: str) -> str:
        return f"{self.prefix}/{rk}/{ts}/{ns}.json"

    def _meta_key(self, rk: str, ts: str, ns: str) -> str:
        return f"{self.prefix}/{rk}/{ts}/{ns}.meta.json"

    async def _read_meta(self, rk: str, ts: str, ns: str) -> dict[str, Any]:
        try:
            raw_meta = await maybe_await(self._backend.get_bytes(self._meta_key(rk, ts, ns)))
        except (FileNotFoundError, KeyError):
            return {}
        if not raw_meta:
            return {}
        try:
            parsed = json.loads(bytes(raw_meta).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}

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
        try:
            raw = await maybe_await(self._backend.get_bytes(self._key(rk, ts, ns)))
        except (FileNotFoundError, KeyError):
            return None
        if raw is None:
            return None
        payload = bytes(raw)
        if len(payload) > self._max_read_bytes:
            raise EvolveStateTooLargeError(
                f"对象存储状态 {ns} 体积 {len(payload)} 字节超过读取上限 {self._max_read_bytes} 字节。",
                size_bytes=len(payload),
                max_bytes=self._max_read_bytes,
            )
        meta = await self._read_meta(rk, ts, ns)
        sha256, etag = compute_state_sha256_and_etag(payload)
        updated_at = _parse_iso_utc(str(meta.get("updated_at") or "")) or _utc_now()
        raw_ver = meta.get("schema_version")
        try:
            schema_version = int(raw_ver) if raw_ver is not None else 1
        except (TypeError, ValueError):
            schema_version = 1
        return EvolveStateObject(
            runtime_key=rk,
            tenant_scope=ts,
            namespace=ns,
            content_type=str(meta.get("content_type") or "application/json"),
            payload=payload,
            sha256=sha256,
            etag=etag,
            size_bytes=len(payload),
            schema_version=schema_version,
            updated_by=str(meta["updated_by"]) if meta.get("updated_by") else None,
            updated_at=updated_at,
        )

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
            existing = await self.get_state(rk, ns, tenant_scope=ts)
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
            eff_ctype = content_type or "application/json"
            now = _utc_now()
            await maybe_await(
                self._backend.put_bytes(
                    self._key(rk, ts, ns),
                    raw,
                    content_type=eff_ctype,
                )
            )
            meta_bytes = json.dumps(
                {
                    "content_type": eff_ctype,
                    "schema_version": schema_version,
                    "updated_by": updated_by,
                    "updated_at": now.isoformat(),
                    "sha256": sha256,
                    "etag": etag,
                },
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
            await maybe_await(
                self._backend.put_bytes(
                    self._meta_key(rk, ts, ns),
                    meta_bytes,
                    content_type="application/json",
                )
            )
            return EvolveStateObject(
                runtime_key=rk,
                tenant_scope=ts,
                namespace=ns,
                content_type=eff_ctype,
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
            if norm_expected is not None:
                existing = await self.get_state(rk, ns, tenant_scope=ts)
                if existing is None:
                    return False
                if parse_strict_cas_etag(existing.etag, runtime_key=rk, namespace=ns) != norm_expected:
                    raise EvolveStateConflictError(
                        f"删除演进状态 {ns} ETag 不匹配。",
                        runtime_key=rk,
                        namespace=ns,
                        expected_etag=norm_expected,
                        actual_etag=existing.etag,
                    )
            deleted = bool(await maybe_await(self._backend.delete_object(self._key(rk, ts, ns))))
            try:
                await maybe_await(self._backend.delete_object(self._meta_key(rk, ts, ns)))
            except (FileNotFoundError, KeyError):
                pass
            return deleted



__all__ = ["ObjectStorageEvolveStateStore", "RestEvolveStateStore"]
