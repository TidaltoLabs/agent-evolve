"""受 Bearer / HMAC 鉴权的只读分页 REST Trace 拉取器（含退避重试、游标续拉与防泄密清洗）。"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import os
import re
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from tidaltolabs.agent_core.checkpoint import validate_runtime_key
from tidaltolabs.agent_eval import DEFAULT_VERDICT_MARKERS, LeakageError, LeakageFinding, LeakageTripwire

from tidaltolabs.agent_evolve._async_utils import maybe_await
from tidaltolabs.agent_evolve.target import TraceCase, validate_tenant_scope

AuthMode = Literal["bearer", "hmac"]
SleepFn = Callable[[float], Awaitable[None]]

DEFAULT_SENSITIVE_TRACE_KEYS: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "access_token",
    "refresh_token",
    "authorization",
    "cookie",
    "credential",
    "client_secret",
    "private_key",
    "x_api_key",
    "set_cookie",
    "id_token",
    "auth_token",
    "session_id",
    "dsn",
    "raw_token",
)
SQL_BI_FORBIDDEN_TRACE_KEYS: tuple[str, ...] = (
    *DEFAULT_SENSITIVE_TRACE_KEYS,
    "sql",
    "sql_text",
    "sql_content",
    "rows",
    "raw_rows",
)
NETWORK_PRIVACY_TRACE_KEYS: tuple[str, ...] = (
    "ip",
    "client_ip",
    "remote_addr",
    "x_forwarded_for",
    "user_agent",
)

_METADATA_HOSTS: frozenset[str] = frozenset(
    {
        "metadata",
        "metadata.goog",
        "metadata.google.internal",
    }
)
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
_RESERVED_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "accept",
        "authorization",
        "x-evolve-key-id",
        "x-evolve-timestamp",
        "x-evolve-signature",
    }
)
# 用于拦截非规范 IPv4 字面量（十进制整数 / 十六进制 / 八进制分段，如 0xa9fea9fe、2852039166、0177.0.0.1）
_NON_CANONICAL_IPV4_LABEL = re.compile(r"^(?:0[xX][0-9a-fA-F]+|[0-9]+)$")
# 用于大小写不敏感 + camelCase / PascalCase / kebab-case 分词归一化键名
_CAMEL_BOUNDARY_ACRONYM = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_WORD = re.compile(r"([a-z0-9])([A-Z])")
_NON_ALNUM_SEP = re.compile(r"[^a-zA-Z0-9]+")


def _normalize_key_name(raw: str) -> str:
    """将键名归一化为小写蛇形分词格式（兼容 camelCase、kebab-case 与大写形式）。"""
    text = raw.strip()
    if not text:
        return ""
    text = _CAMEL_BOUNDARY_ACRONYM.sub(r"\1_\2", text)
    text = _CAMEL_BOUNDARY_WORD.sub(r"\1_\2", text)
    text = _NON_ALNUM_SEP.sub("_", text)
    return text.strip("_").lower()


def _is_non_canonical_ipv4_literal(host: str) -> bool:
    """检测 inet_aton 风格的十六进制/八进制/十进制整数 IPv4 绕过字面量。"""
    parts = host.split(".")
    if not (1 <= len(parts) <= 4):
        return False
    return all(bool(part) and bool(_NON_CANONICAL_IPV4_LABEL.match(part)) for part in parts)


def _has_control_char(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def _normalized_port(url: httpx.URL) -> int | None:
    if url.port is not None:
        return url.port
    if url.scheme == "https":
        return 443
    if url.scheme == "http":
        return 80
    return None


def _is_metadata_or_disallowed_ip(host: str) -> str | None:
    """拦截云元数据主机名与链路本地/未指定 IP 地址（防 SSRF）。"""
    host_norm = host.strip().lower().rstrip(".")
    if not host_norm:
        return "主机名不能为空"
    if host_norm in _METADATA_HOSTS or host_norm.endswith(".metadata.google.internal"):
        return f"禁止访问云元数据主机: {host!r}"
    raw_ip = host_norm.strip("[]")
    if "%" in raw_ip:
        raw_ip = raw_ip.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(raw_ip)
    except ValueError:
        if _is_non_canonical_ipv4_literal(raw_ip):
            return f"禁止使用非规范 IPv4 字面量（十进制/十六进制/八进制）: {host!r}"
        return None
    check_addr: ipaddress.IPv4Address | ipaddress.IPv6Address = addr
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        check_addr = addr.ipv4_mapped
    if check_addr.is_link_local:
        return f"禁止访问链路本地/元数据网段地址: {host!r}"
    if check_addr.is_unspecified:
        return f"禁止访问未指定地址: {host!r}"
    return None


def _is_loopback_host(host: str) -> bool:
    host_norm = host.strip().lower().rstrip(".")
    if host_norm in _LOOPBACK_HOSTS:
        return True
    raw_ip = host_norm.strip("[]")
    if "%" in raw_ip:
        raw_ip = raw_ip.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(raw_ip)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return addr.is_loopback


def validate_internal_base_url(base_url: str, *, allow_insecure_http: bool = False) -> httpx.URL:
    """严格校验内部 REST 服务 `base_url`：默认仅允许 `https://`，拒绝 userinfo 与云元数据地址。"""
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url 不能为空")
    if _has_control_char(base_url):
        raise ValueError(f"base_url 包含控制字符: {base_url!r}")
    cleaned = base_url.strip()
    try:
        parsed = httpx.URL(cleaned)
    except httpx.InvalidURL as exc:
        raise ValueError(f"base_url 不是合法 URL: {base_url!r}") from exc
    if parsed.scheme not in ("https", "http"):
        raise ValueError(f"base_url 仅支持 https://（或受控 http://），实际为: {parsed.scheme!r}")
    if parsed.userinfo or parsed.username or parsed.password:
        raise ValueError("base_url 禁止包含 userinfo（username/password）")
    if not parsed.host:
        raise ValueError(f"base_url 缺少主机名: {base_url!r}")
    if parsed.query or parsed.fragment:
        raise ValueError("base_url 禁止包含 query 或 fragment")
    ip_err = _is_metadata_or_disallowed_ip(parsed.host)
    if ip_err is not None:
        raise ValueError(ip_err)
    if parsed.scheme == "http" and not (allow_insecure_http or _is_loopback_host(parsed.host)):
        raise ValueError(
            "默认禁止明文 http:// 传输凭据；仅允许 https://、本机回环地址，或显式设置 allow_insecure_http=True"
        )
    return parsed


def validate_endpoint_path(endpoint_path: str) -> str:
    """严格校验相对 `endpoint_path`：必须以单个 `/` 开头，禁 `//`、`://`、`?`、`#` 与控制字符。"""
    if not isinstance(endpoint_path, str) or not endpoint_path:
        raise ValueError("endpoint_path 不能为空")
    if _has_control_char(endpoint_path):
        raise ValueError(f"endpoint_path 包含控制字符: {endpoint_path!r}")
    if not endpoint_path.startswith("/") or endpoint_path.startswith("//"):
        raise ValueError(f"endpoint_path 必须以单个 '/' 开头（拒绝绝对 URL 与协议相对路径）: {endpoint_path!r}")
    if "://" in endpoint_path or "?" in endpoint_path or "#" in endpoint_path or "\\" in endpoint_path:
        raise ValueError(f"endpoint_path 禁止包含 '://'、'?'、'#' 或 '\\\\': {endpoint_path!r}")
    return endpoint_path


def assert_same_origin(base_url: httpx.URL, request_url: httpx.URL) -> None:
    """断言最终构造出的请求 URL 与配置 `base_url` 保持严格同源（scheme/host/port 一致）。"""
    if (
        request_url.scheme != base_url.scheme
        or request_url.host.lower().rstrip(".") != base_url.host.lower().rstrip(".")
        or _normalized_port(request_url) != _normalized_port(base_url)
    ):
        raise ValueError(
            f"请求 URL 越出 base_url 同源边界（防 SSRF/凭据外泄）: "
            f"expected={base_url.scheme}://{base_url.host}:{_normalized_port(base_url)}, "
            f"actual={request_url.scheme}://{request_url.host}:{_normalized_port(request_url)}"
        )


@dataclass(frozen=True, kw_only=True)
class RestTraceSourceConfig:
    """内部只读脱敏 Trace REST 拉取配置。"""

    base_url: str
    runtime_key: str
    tenant_scope: str = "global"
    endpoint_path: str = "/internal/evolve/traces"
    auth_mode: AuthMode = "bearer"
    auth_token: str = field(default="", repr=False)
    hmac_secret: str = field(default="", repr=False)
    hmac_key_id: str = "evolve-worker"
    allow_insecure_http: bool = False
    max_response_bytes: int = 16 * 1024 * 1024
    page_size: int = 50
    max_pages: int = 100
    cursor_commit_every_pages: int = 1
    timeout_sec: float = 30.0
    max_retries: int = 4
    backoff_base_sec: float = 0.25
    backoff_max_sec: float = 8.0
    extra_verdict_markers: tuple[str, ...] = ()
    forbidden_keys: tuple[str, ...] = ()
    ignore_fields: tuple[str, ...] = ()
    drop_leaked_cases: bool = False
    extra_headers: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_internal_base_url(self.base_url, allow_insecure_http=self.allow_insecure_http)
        validate_endpoint_path(self.endpoint_path)
        validate_runtime_key(self.runtime_key)
        validate_tenant_scope(self.tenant_scope)
        if self.auth_mode == "bearer" and not self.auth_token.strip():
            raise ValueError("bearer 鉴权模式下 auth_token 不能为空")
        if self.auth_mode == "hmac" and not self.hmac_secret.strip():
            raise ValueError("hmac 鉴权模式下 hmac_secret 不能为空")
        if self.max_response_bytes < 1:
            raise ValueError("max_response_bytes 必须 >= 1")
        if self.page_size < 1:
            raise ValueError("page_size 必须 >= 1")
        if self.max_pages < 1:
            raise ValueError("max_pages 必须 >= 1")
        if (
            isinstance(self.cursor_commit_every_pages, bool)
            or not isinstance(self.cursor_commit_every_pages, int)
            or self.cursor_commit_every_pages < 1
        ):
            raise ValueError("cursor_commit_every_pages 必须为 >= 1 的整数")
        if self.max_retries < 0:
            raise ValueError("max_retries 不能为负数")


@dataclass(frozen=True, kw_only=True)
class TracePage:
    """单页 Trace 拉取结果。"""

    cases: tuple[TraceCase, ...]
    next_cursor: str | None = None
    has_more: bool = False
    dropped_leaked_count: int = 0


def _cursor_storage_key(runtime_key: str, tenant_scope: str) -> str:
    """构造游标存储键：`global` 沿用旧格式 `runtime_key`，非 `global` 使用无碰撞复合键。"""
    clean_scope = validate_tenant_scope(tenant_scope)
    if clean_scope == "global":
        return runtime_key
    return f"{runtime_key}::{clean_scope}"


def _scan_forbidden_keys(
    value: Any,
    forbidden: frozenset[str],
    *,
    location: str,
    field_path: str = "$",
) -> list[LeakageFinding]:
    """递归扫描对象键名，拦截命中 `forbidden_keys` 的敏感明细行字段（绝不回显正文）。"""
    findings: list[LeakageFinding] = []
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            key_str = str(raw_key)
            child_path = f"{field_path}.{key_str}"
            if _normalize_key_name(key_str) in forbidden:
                val_len = len(str(child)) if child is not None else 0
                findings.append(
                    LeakageFinding(
                        kind="marker",
                        location=location,
                        marker=f"forbidden_key:{key_str}",
                        field_path=child_path,
                        value_len=val_len,
                    )
                )
            else:
                findings.extend(
                    _scan_forbidden_keys(child, forbidden, location=location, field_path=child_path)
                )
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for idx, elem in enumerate(value):
            findings.extend(
                _scan_forbidden_keys(elem, forbidden, location=location, field_path=f"{field_path}[{idx}]")
            )
    return findings


@runtime_checkable
class TraceCursorStore(Protocol):
    """游标断点续拉持久化窄端口（同时兼容同步与异步实现）。"""

    def load_cursor(
        self,
        runtime_key: str,
        *,
        tenant_scope: str = "global",
    ) -> str | None | Awaitable[str | None]: ...

    def save_cursor(
        self,
        runtime_key: str,
        cursor: str | None,
        *,
        tenant_scope: str = "global",
    ) -> None | Awaitable[None]: ...


class FileTraceCursorStore:
    """基于本地 JSON 文件的游标持久化存储（支持 `(runtime_key, tenant_scope)` 隔离）。"""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def _assert_no_symlink(self) -> None:
        """拒绝目标文件或其直接父目录为符号链接，防止写入逃逸。"""
        if self._path.is_symlink():
            raise ValueError(f"cursor path 严禁为符号链接: {self._path}")
        if self._path.parent.is_symlink():
            raise ValueError(f"cursor 父目录严禁为符号链接: {self._path.parent}")

    def load_cursor(self, runtime_key: str, *, tenant_scope: str = "global") -> str | None:
        """读取指定 `(runtime_key, tenant_scope)` 的上次拉取游标。"""
        self._assert_no_symlink()
        if not self._path.is_file():
            return None
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, Mapping):
            return None
        key = _cursor_storage_key(runtime_key, tenant_scope)
        value = raw.get(key)
        return str(value) if isinstance(value, str) and value else None

    def save_cursor(self, runtime_key: str, cursor: str | None, *, tenant_scope: str = "global") -> None:
        """原子更新指定 `(runtime_key, tenant_scope)` 的拉取游标（防符号链接与并发截断）。"""
        self._assert_no_symlink()
        key = _cursor_storage_key(runtime_key, tenant_scope)
        data: dict[str, str | None] = {}
        if self._path.is_file():
            try:
                loaded = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(loaded, Mapping):
                    data = {str(k): (str(v) if isinstance(v, str) else None) for k, v in loaded.items()}
            except (OSError, ValueError):
                data = {}
        data[key] = cursor
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # mkstemp 避免可预测临时文件名与符号链接覆盖攻击
        fd, tmp_name = tempfile.mkstemp(
            prefix=".trace_cursor_",
            suffix=".tmp",
            dir=str(self._path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2))
            os.replace(tmp_path, self._path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise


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
        headers: dict[str, str] = {}
        for k, v in self.config.extra_headers.items():
            key_str = str(k).strip()
            if key_str.lower() in _RESERVED_HEADER_NAMES:
                continue
            headers[key_str] = str(v)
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
        base_origin = validate_internal_base_url(
            self.config.base_url,
            allow_insecure_http=self.config.allow_insecure_http,
        )
        endpoint = validate_endpoint_path(self.config.endpoint_path)
        params: dict[str, str] = {
            "runtime_key": self.config.runtime_key,
            "tenant_scope": self.config.tenant_scope,
            "limit": str(limit),
        }
        if cursor:
            params["cursor"] = cursor
        url = httpx.URL(endpoint, params=params)
        path_with_query = str(url)

        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            headers = self._build_headers(path_with_query)
            request = client.build_request("GET", path_with_query, headers=headers)
            assert_same_origin(base_origin, request.url)
            try:
                resp = await client.send(request, stream=True, follow_redirects=False)
            except httpx.TransportError as exc:
                last_error = exc
                if attempt >= self.config.max_retries:
                    break
                await self._sleep_fn(self._compute_backoff(attempt))
                continue

            try:
                assert_same_origin(base_origin, resp.url)
                if 300 <= resp.status_code < 400:
                    location = resp.headers.get("location")
                    if location:
                        assert_same_origin(base_origin, resp.url.join(location))
                    raise httpx.HTTPStatusError(
                        f"REST trace source redirect rejected (HTTP {resp.status_code})",
                        request=httpx.Request(request.method, request.url),
                        response=httpx.Response(resp.status_code),
                    )
                if resp.status_code == 429 or 500 <= resp.status_code < 600:
                    # 构造不含 Authorization/HMAC 凭据头的错误对象
                    last_error = httpx.HTTPStatusError(
                        f"REST trace source returned HTTP {resp.status_code}",
                        request=httpx.Request(request.method, request.url),
                        response=httpx.Response(resp.status_code),
                    )
                    if attempt >= self.config.max_retries:
                        break
                    retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                    await self._sleep_fn(self._compute_backoff(attempt, retry_after))
                    continue

                if resp.status_code >= 400:
                    raise httpx.HTTPStatusError(
                        f"REST trace source returned HTTP {resp.status_code}",
                        request=httpx.Request(request.method, request.url),
                        response=httpx.Response(resp.status_code),
                    )

                chunks: list[bytes] = []
                total_bytes = 0
                async for chunk in resp.aiter_bytes():
                    total_bytes += len(chunk)
                    if total_bytes > self.config.max_response_bytes:
                        raise ValueError(
                            f"REST trace source response exceeds max_response_bytes "
                            f"({self.config.max_response_bytes})"
                        )
                    chunks.append(chunk)
                raw_body = b"".join(chunks)
            finally:
                await resp.aclose()

            payload = json.loads(raw_body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("REST trace source response must be a JSON object")
            return payload

        assert last_error is not None
        raise last_error

    def _sanitize_cases(self, raw_items: Sequence[Any]) -> tuple[tuple[TraceCase, ...], int]:
        """执行入站 `LeakageTripwire`、`forbidden_keys` 敏感键拦截与运行时/租户归属校验。"""
        accepted: list[TraceCase] = []
        dropped = 0
        forbidden = frozenset(
            norm for k in self.config.forbidden_keys if (norm := _normalize_key_name(k))
        )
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
                if forbidden:
                    case_loc = str(item.get("case_id") or item.get("caseId") or "unknown_case")
                    key_findings = _scan_forbidden_keys(item, forbidden, location=f"trace:{case_loc}")
                    if key_findings:
                        raise LeakageError(
                            key_findings,
                            message=f"检测到 {len(key_findings)} 处禁止传入的敏感明细键名（正文已脱敏）：",
                        )
            except LeakageError:
                if self.config.drop_leaked_cases:
                    dropped += 1
                    continue
                raise
            case = TraceCase.from_dict(
                item,
                default_runtime_key=self.config.runtime_key,
                default_tenant_scope=self.config.tenant_scope,
            )
            if case.runtime_key != self.config.runtime_key:
                raise ValueError(
                    f"TraceCase runtime_key 不匹配（拒绝跨运行时样本）: "
                    f"expected={self.config.runtime_key!r}, actual={case.runtime_key!r}"
                )
            if case.tenant_scope != self.config.tenant_scope:
                raise ValueError(
                    f"TraceCase tenant_scope 不匹配（拒绝跨租户样本）: "
                    f"expected={self.config.tenant_scope!r}, actual={case.tenant_scope!r}"
                )
            accepted.append(case)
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
                follow_redirects=False,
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
            current_cursor = await maybe_await(
                self._cursor_store.load_cursor(
                    self.config.runtime_key,
                    tenant_scope=self.config.tenant_scope,
                )
            )

        collected: list[TraceCase] = []
        seen_cursors: set[str] = {current_cursor} if current_cursor else set()
        pages_fetched = 0
        last_success_cursor: str | None = None
        last_committed_cursor: str | None = None
        commit_every = self.config.cursor_commit_every_pages
        failed = False
        save_failed = False
        try:
            for _ in range(self.config.max_pages):
                remaining = None if max_cases is None else max(0, max_cases - len(collected))
                if remaining == 0:
                    break
                req_limit = self.config.page_size if remaining is None else min(self.config.page_size, remaining)
                page = await self.fetch_page(cursor=current_cursor, limit=req_limit)
                collected.extend(page.cases)
                pages_fetched += 1
                if page.next_cursor and page.next_cursor in seen_cursors:
                    break
                if page.next_cursor:
                    seen_cursors.add(page.next_cursor)
                    last_success_cursor = page.next_cursor
                current_cursor = page.next_cursor
                if (
                    persist_cursor
                    and self._cursor_store is not None
                    and last_success_cursor is not None
                    and last_success_cursor != last_committed_cursor
                    and pages_fetched % commit_every == 0
                ):
                    try:
                        await maybe_await(
                            self._cursor_store.save_cursor(
                                self.config.runtime_key,
                                last_success_cursor,
                                tenant_scope=self.config.tenant_scope,
                            )
                        )
                    except BaseException:
                        save_failed = True
                        raise
                    last_committed_cursor = last_success_cursor
                if not page.has_more or not current_cursor:
                    break
        except BaseException:
            failed = True
            raise
        finally:
            if (
                persist_cursor
                and self._cursor_store is not None
                and not save_failed
                and last_success_cursor is not None
                and last_success_cursor != last_committed_cursor
            ):
                if failed:
                    # 异常退出时尽最大努力落盘最后一个成功页游标，避免掩盖原始 fetch 异常
                    try:
                        await maybe_await(
                            self._cursor_store.save_cursor(
                                self.config.runtime_key,
                                last_success_cursor,
                                tenant_scope=self.config.tenant_scope,
                            )
                        )
                    except Exception:
                        pass
                else:
                    await maybe_await(
                        self._cursor_store.save_cursor(
                            self.config.runtime_key,
                            last_success_cursor,
                            tenant_scope=self.config.tenant_scope,
                        )
                    )
        return collected


__all__ = [
    "AuthMode",
    "DEFAULT_SENSITIVE_TRACE_KEYS",
    "FileTraceCursorStore",
    "NETWORK_PRIVACY_TRACE_KEYS",
    "RestTraceSource",
    "RestTraceSourceConfig",
    "SQL_BI_FORBIDDEN_TRACE_KEYS",
    "TraceCursorStore",
    "TracePage",
    "assert_same_origin",
    "build_hmac_headers",
    "validate_endpoint_path",
    "validate_internal_base_url",
]
