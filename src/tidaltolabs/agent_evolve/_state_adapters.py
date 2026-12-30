"""远端 REST 与对象存储 `EvolveStateStore` 平权适配器（严守 C100）。"""

from __future__ import annotations

import asyncio
import json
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
    EvolveStateError,
    EvolveStateLeakageError,
    EvolveStateObject,
    EvolveStateTooLargeError,
    _check_cas_and_guards,
    _parse_iso_utc,
    _utc_now,
    compute_state_sha256_and_etag,
    effective_max_state_bytes,
    normalize_etag,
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
        self.timeout_seconds = timeout_seconds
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
            resp = await client.send(req, stream=True)
            try:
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
        async with httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout_seconds) as client:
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
        ctype = (resp_headers.get("Content-Type") or "application/json").split(";", 1)[0].strip()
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
        if create_only:
            extra_headers["If-None-Match"] = "*"
        elif expected_etag is not None and normalize_etag(expected_etag):
            extra_headers["If-Match"] = f'"{normalize_etag(expected_etag)}"'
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
        norm_expected = normalize_etag(expected_etag)
        if norm_expected:
            extra["If-Match"] = f'"{norm_expected}"'
        headers = self._build_headers(method="DELETE", path_with_query=path_with_query, extra=extra)
        status, _, body = await self._send_bounded(
            lambda c: c.build_request("DELETE", path_with_query, headers=headers)
        )
        if status == 404:
            return False
        self._map_error(status, rk, ns, body)
        return True


class ObjectStorageEvolveStateStore:
    """鸭子兼容对象存储后端（`put_bytes`/`get_bytes`/`delete_object`）的状态适配器，零 `agent_runtime` 导入。"""

    def __init__(
        self,
        backend: Any,
        *,
        prefix: str = "evolve-state",
        leak_markers: Sequence[str] = (),
    ) -> None:
        self._backend = backend
        self.prefix = prefix.strip("/") or "evolve-state"
        self._leak_markers = tuple(m for m in leak_markers if m)
        self._lock = asyncio.Lock()

    def _key(self, rk: str, ts: str, ns: str) -> str:
        return f"{self.prefix}/{rk}/{ts}/{ns}.json"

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
        sha256, etag = compute_state_sha256_and_etag(payload)
        return EvolveStateObject(
            runtime_key=rk,
            tenant_scope=ts,
            namespace=ns,
            content_type="application/json",
            payload=payload,
            sha256=sha256,
            etag=etag,
            size_bytes=len(payload),
            schema_version=1,
            updated_by=None,
            updated_at=_utc_now(),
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
            await maybe_await(
                self._backend.put_bytes(
                    self._key(rk, ts, ns),
                    raw,
                    content_type=content_type or "application/json",
                )
            )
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
                updated_at=_utc_now(),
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
        norm_expected = normalize_etag(expected_etag)
        async with self._lock:
            if norm_expected is not None:
                existing = await self.get_state(rk, ns, tenant_scope=ts)
                if existing is None:
                    return False
                if normalize_etag(existing.etag) != norm_expected:
                    raise EvolveStateConflictError(
                        f"删除演进状态 {ns} ETag 不匹配。",
                        runtime_key=rk,
                        namespace=ns,
                        expected_etag=norm_expected,
                        actual_etag=existing.etag,
                    )
            return bool(await maybe_await(self._backend.delete_object(self._key(rk, ts, ns))))



__all__ = ["ObjectStorageEvolveStateStore", "RestEvolveStateStore"]
