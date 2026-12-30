"""零新增三方依赖的 OpenAI 兼容流式演进客户端（含 SSE 解析、预算预检与 504 单次降档）。"""

from __future__ import annotations

import codecs
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable
from urllib.parse import unquote

import httpx
from tidaltolabs.agent_llm import ChatOptions, EvolveBudgetGuard, TokenUsage, coerce_llm_message

from tidaltolabs.agent_evolve.trace_source import (
    assert_same_origin,
    validate_endpoint_path,
    validate_internal_base_url,
)


def _as_non_negative_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    iv = int(value)
    return iv if iv >= 0 else 0


def _parse_token_usage(raw_usage: Mapping[str, Any] | None) -> TokenUsage:
    """精准解析 OpenAI 兼容 `usage` 块（含 `cached_tokens` 与 `reasoning_tokens`）。"""
    if not raw_usage:
        return TokenUsage()
    prompt_tokens = _as_non_negative_int(raw_usage.get("prompt_tokens"))
    completion_tokens = _as_non_negative_int(raw_usage.get("completion_tokens"))
    total_tokens = _as_non_negative_int(raw_usage.get("total_tokens"))
    if total_tokens == 0 and (prompt_tokens > 0 or completion_tokens > 0):
        total_tokens = prompt_tokens + completion_tokens

    prompt_details = raw_usage.get("prompt_tokens_details")
    cached_tokens = (
        _as_non_negative_int(prompt_details.get("cached_tokens"))
        if isinstance(prompt_details, Mapping)
        else 0
    )
    completion_details = raw_usage.get("completion_tokens_details")
    reasoning_tokens = (
        _as_non_negative_int(completion_details.get("reasoning_tokens"))
        if isinstance(completion_details, Mapping)
        else 0
    )
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cached_tokens=cached_tokens,
        reasoning_tokens=reasoning_tokens,
    )


def _extract_delta_text(raw: Any) -> str:
    """兼容纯字符串与多模态片段列表（`str` 或含字符串 `text` 的 `Mapping`）的文本提取。"""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text_val = item.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
        return "".join(parts)
    return ""


_MAX_URL_UNQUOTE_ROUNDS = 8
_ENCODED_TRAVERSAL_TOKENS: tuple[str, ...] = ("%2e", "%2f", "%5c", "%25")


def _assert_safe_url_path_text(raw_path: str, label: str) -> None:
    """循环解码 URL 路径直至收敛，严防单/多重编码的 `..`、`//`、`\\` 与控制字符绕过。"""
    cur = raw_path
    converged = False
    for _ in range(_MAX_URL_UNQUOTE_ROUNDS):
        nxt = unquote(cur)
        if nxt == cur:
            converged = True
            break
        cur = nxt
    if not converged:
        raise ValueError(f"{label} URL 编码层数超过上限（{_MAX_URL_UNQUOTE_ROUNDS}），拒绝请求: {raw_path!r}")
    lowered = cur.lower()
    if any(tok in lowered for tok in _ENCODED_TRAVERSAL_TOKENS):
        raise ValueError(f"{label} 包含残余危险编码片段: {raw_path!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cur):
        raise ValueError(f"{label} 解码后包含控制字符: {raw_path!r}")
    if "\\" in cur or "?" in cur or "#" in cur:
        raise ValueError(f"{label} 解码后包含非法字符（'\\\\'、'?' 或 '#'）: {raw_path!r}")
    check_path = cur if cur.startswith("/") else f"/{cur}"
    if "//" in check_path or any(seg == ".." for seg in check_path.split("/")):
        raise ValueError(f"{label} 包含非法路径片段（'//' 或 '..'）: {raw_path!r}")


def normalize_openai_compat_url(
    base_url: str,
    endpoint_path: str = "/v1/chat/completions",
    *,
    allow_insecure_http: bool = False,
) -> tuple[str, str]:
    """归一化 OpenAI 兼容 `base_url` 与 `endpoint_path`，返回 `(origin, effective_path)`。

    - 先执行 `validate_internal_base_url` 与 `validate_endpoint_path`；
    - 在 `httpx.URL` 规范化前循环解码原始 `base_url` 路径与 `endpoint_path`，拒绝编码穿越与 `//`/`\\`；
    - 保留反向代理子路径，并对 `/v1` + `/v1/...` 与完整 `endpoint_path` 执行幂等归一化；
    - 对最终 `effective_path` 二次校验并严禁 `..` 路径段与重复 `//`。
    """
    parsed = validate_internal_base_url(base_url, allow_insecure_http=allow_insecure_http)
    ep = validate_endpoint_path(endpoint_path)
    raw_after_scheme = base_url.strip().split("://", 1)[1] if "://" in base_url else ""
    raw_base_path = raw_after_scheme.split("/", 1)[1] if "/" in raw_after_scheme else ""
    if raw_base_path:
        _assert_safe_url_path_text(f"/{raw_base_path}", "base_url 路径")
    _assert_safe_url_path_text(ep, "endpoint_path")
    origin = str(parsed.copy_with(path="", query=None, fragment=None))
    base_path = parsed.path.rstrip("/")
    if not base_path:
        effective_path = ep
    elif base_path == ep or base_path.endswith(ep):
        effective_path = base_path
    elif base_path.endswith("/v1") and ep == "/v1":
        effective_path = base_path
    elif base_path.endswith("/v1") and ep.startswith("/v1/"):
        effective_path = f"{base_path}{ep[3:]}"
    else:
        effective_path = f"{base_path}{ep}"
    effective_path = validate_endpoint_path(effective_path)
    _assert_safe_url_path_text(effective_path, "归一化 endpoint_path")
    return origin, effective_path


@dataclass(frozen=True, kw_only=True)
class OpenAiCompatConfig:
    """OpenAI 兼容内部 LLM 端点配置（强制 SSRF / 同源与流式响应体积上限）。"""

    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    endpoint_path: str = "/v1/chat/completions"
    allow_insecure_http: bool = False
    reasoning_effort: str | None = None
    service_tier: str | None = None
    downgrade_chain: tuple[str, ...] = ("xhigh", "high")
    timeout_sec: float = 120.0
    max_response_bytes: int = 16_777_216

    def __post_init__(self) -> None:
        normalize_openai_compat_url(
            self.base_url,
            self.endpoint_path,
            allow_insecure_http=self.allow_insecure_http,
        )
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("OpenAiCompatConfig.model 不能为空")
        if self.service_tier is not None and (not isinstance(self.service_tier, str) or not self.service_tier.strip()):
            raise ValueError("OpenAiCompatConfig.service_tier 若指定则必须为非空白字符串")
        if (
            isinstance(self.timeout_sec, bool)
            or not isinstance(self.timeout_sec, (int, float))
            or not math.isfinite(self.timeout_sec)
            or self.timeout_sec <= 0
        ):
            raise ValueError("OpenAiCompatConfig.timeout_sec 必须为有限且 > 0 的数值")
        if isinstance(self.max_response_bytes, bool) or not isinstance(self.max_response_bytes, int):
            raise ValueError("OpenAiCompatConfig.max_response_bytes 必须为整数")
        if self.max_response_bytes < 1:
            raise ValueError("OpenAiCompatConfig.max_response_bytes 必须 >= 1")

    @property
    def resolved_endpoint_path(self) -> str:
        """返回经 `/v1` 去重与反代子路径安全归一化后的请求路径。"""
        _, effective_path = normalize_openai_compat_url(
            self.base_url,
            self.endpoint_path,
            allow_insecure_http=self.allow_insecure_http,
        )
        return effective_path


@dataclass(frozen=True, kw_only=True)
class OpenAiCompatResponse:
    """流式 OpenAI 兼容调用汇总响应。"""

    content: str
    usage: TokenUsage
    reasoning_content: str = ""
    finish_reason: str | None = None
    reasoning_effort_used: str | None = None
    downgraded: bool = False
    model: str | None = None

    @property
    def is_length_truncated(self) -> bool:
        """返回响应是否因达到最大输出长度（`finish_reason == 'length'`）而被截断。"""
        return self.finish_reason == "length"


class _StreamAttemptError(Exception):
    """包装单次流式超时异常，携带断流前已接收的局部 Token 用量。"""

    def __init__(self, original: httpx.TimeoutException, partial_usage: TokenUsage) -> None:
        super().__init__(str(original))
        self.original = original
        self.partial_usage = partial_usage


class TimeoutWithPartialUsage(httpx.TimeoutException):
    """流式超时异常子类（保留断流前累计的局部 Token 用量，供路由器降档累加记账）。"""

    def __init__(self, original: httpx.TimeoutException, partial_usage: TokenUsage) -> None:
        super().__init__(str(original))
        self.partial_usage = partial_usage


def _merge_partial_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=a.prompt_tokens + b.prompt_tokens,
        completion_tokens=a.completion_tokens + b.completion_tokens,
        total_tokens=(a.total_tokens or a.prompt_tokens + a.completion_tokens)
        + (b.total_tokens or b.prompt_tokens + b.completion_tokens),
        cached_tokens=a.cached_tokens + b.cached_tokens,
        reasoning_tokens=a.reasoning_tokens + b.reasoning_tokens,
    )


@runtime_checkable
class EvolveLlmClient(Protocol):
    """演进引擎通用异步 LLM 客户端协议（`OpenAiCompatEvolveClient` 与路由器适配器均满足）。"""

    async def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: Mapping[str, Any] | None = None,
        charge_id: str | None = None,
        cost_usd: float | None = None,
        budget_guard: EvolveBudgetGuard | None = None,
    ) -> OpenAiCompatResponse: ...


class AgentLlmRouterEvolveAdapter:
    """将 `tidaltolabs.agent_llm.LlmRouter` 鸭子适配为 `EvolveLlmClient`（不硬绑非 OpenAI 供应商）。"""

    def __init__(
        self,
        router: Any,
        *,
        slot: str = "chat.main",
        budget_guard: EvolveBudgetGuard | None = None,
    ) -> None:
        self._router = router
        self.slot = slot
        self._budget_guard = budget_guard

    async def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: Mapping[str, Any] | None = None,
        charge_id: str | None = None,
        cost_usd: float | None = None,
        budget_guard: EvolveBudgetGuard | None = None,
    ) -> OpenAiCompatResponse:
        """通过 `LlmRouter.chat(slot).complete(...)` 执行调用并转换为 `OpenAiCompatResponse`。"""
        eff_guard = budget_guard if budget_guard is not None else self._budget_guard
        if eff_guard is not None:
            eff_guard.assert_within_budget()

        extra_params = dict(extra_body) if extra_body is not None else {}
        response_format = extra_params.pop("response_format", None)
        options = ChatOptions(
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format if isinstance(response_format, dict) else None,
            extra_params=extra_params,
        )
        llm_messages = [coerce_llm_message(dict(m)) for m in messages]
        routed_client = self._router.chat(self.slot)
        resp = await routed_client.complete(llm_messages, options=options)
        usage = resp.usage if isinstance(resp.usage, TokenUsage) else TokenUsage()
        if eff_guard is not None:
            eff_guard.record(usage, cost_usd=cost_usd, calls=1, charge_id=charge_id)
        return OpenAiCompatResponse(
            content=str(resp.content or ""),
            usage=usage,
            reasoning_content=str(getattr(resp, "thinking", "") or ""),
            finish_reason=str(resp.finish_reason) if getattr(resp, "finish_reason", None) else None,
            reasoning_effort_used=reasoning_effort,
            downgraded=False,
            model=str(resp.model) if getattr(resp, "model", None) else None,
        )


class OpenAiCompatEvolveClient:
    """面向离线演进引擎的 OpenAI 兼容流式客户端。

    安全与可靠性保障：
    - 构造时强制执行 `validate_internal_base_url` 与 `validate_endpoint_path`；
    - 每次请求发送前执行 `assert_same_origin` 与可选 `budget_guard.assert_within_budget()`；
    - 强制 `stream=True` 与 `stream_options={"include_usage": True}` 解析 SSE 帧，
      严格限制累计响应字节 `<= max_response_bytes`；
    - 遇 HTTP `504` 或 `httpx.TimeoutException` 时沿 `downgrade_chain` 执行单次降档重试；
    - 响应完成后调用 `budget_guard.record(usage, charge_id=...)` 防止重复计费。
    """

    def __init__(
        self,
        config: OpenAiCompatConfig,
        *,
        budget_guard: EvolveBudgetGuard | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        origin_str, eff_path = normalize_openai_compat_url(
            config.base_url,
            config.endpoint_path,
            allow_insecure_http=config.allow_insecure_http,
        )
        self._base_origin = httpx.URL(origin_str)
        self._endpoint_path = eff_path
        self.config = config
        self._budget_guard = budget_guard
        self._external_client = client

    def __repr__(self) -> str:
        return (
            f"OpenAiCompatEvolveClient(base_url={self.config.base_url!r}, "
            f"model={self.config.model!r}, endpoint_path={self._endpoint_path!r}, "
            f"allow_insecure_http={self.config.allow_insecure_http!r})"
        )

    @staticmethod
    def _attempt_charge_id(charge_id: str | None, attempt_idx: int) -> str | None:
        """为失败重试尝试生成独立 attempt 级 `charge_id`，防漏计亦防重放双计。"""
        if charge_id is None:
            return None
        stripped = charge_id.strip()
        if not stripped:
            return None
        return f"{stripped}:attempt{attempt_idx}"

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _next_downgrade_effort(self, current_effort: str | None) -> str | None:
        if current_effort is None:
            return None
        chain = self.config.downgrade_chain
        try:
            idx = chain.index(current_effort)
        except ValueError:
            return None
        if idx + 1 >= len(chain):
            return None
        return chain[idx + 1]

    def _build_payload(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        effort: str | None,
        temperature: float | None,
        max_tokens: int | None,
        extra_body: Mapping[str, Any] | None,
        include_stream_options: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = dict(extra_body) if extra_body is not None else {}
        payload["model"] = self.config.model
        payload["messages"] = [dict(m) for m in messages]
        # 默认强制开启流式与 usage 回传，禁止 extra_body 覆盖关闭；HTTP 400 剥离重试时允许省略 stream_options
        payload["stream"] = True
        if include_stream_options:
            payload["stream_options"] = {"include_usage": True}
        else:
            payload.pop("stream_options", None)
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if effort is not None:
            payload["reasoning_effort"] = effort
        else:
            payload.pop("reasoning_effort", None)
        if self.config.service_tier is not None:
            payload["service_tier"] = self.config.service_tier.strip()
        return payload

    def _handle_sse_line(
        self,
        line: str,
        content_parts: list[str],
        state: dict[str, Any],
    ) -> bool:
        """处理单行 SSE 文本；遇 `[DONE]` 返回 True 表示结束。"""
        stripped = line.strip()
        if not stripped or stripped.startswith(":") or not stripped.startswith("data:"):
            return False
        data_text = stripped[5:].strip()
        if not data_text:
            return False
        if data_text == "[DONE]":
            return True
        try:
            chunk_obj = json.loads(data_text)
        except ValueError as exc:
            raise ValueError(f"OpenAI 兼容 SSE 帧 JSON 解析失败: {exc}") from exc
        if not isinstance(chunk_obj, Mapping):
            return False
        raw_model = chunk_obj.get("model")
        if isinstance(raw_model, str) and raw_model:
            state["model"] = raw_model
        choices = chunk_obj.get("choices")
        if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)) and choices:
            first = choices[0]
            if isinstance(first, Mapping):
                raw_finish = first.get("finish_reason")
                if isinstance(raw_finish, str) and raw_finish:
                    state["finish_reason"] = raw_finish
                delta = first.get("delta")
                if isinstance(delta, Mapping):
                    delta_content = _extract_delta_text(delta.get("content"))
                    if delta_content:
                        content_parts.append(delta_content)
                    delta_reasoning = _extract_delta_text(delta.get("reasoning_content"))
                    if delta_reasoning:
                        reasoning_parts: list[str] = state.setdefault("reasoning_parts", [])
                        reasoning_parts.append(delta_reasoning)
        raw_usage = chunk_obj.get("usage")
        if isinstance(raw_usage, Mapping):
            prev = state["usage"]
            if isinstance(prev, dict):
                for key, val in raw_usage.items():
                    if isinstance(val, Mapping) and isinstance(prev.get(key), dict):
                        merged_sub = dict(prev[key])
                        merged_sub.update(val)
                        prev[key] = merged_sub
                    else:
                        prev[key] = dict(val) if isinstance(val, Mapping) else val
            else:
                state["usage"] = {
                    key: (dict(val) if isinstance(val, Mapping) else val) for key, val in raw_usage.items()
                }
        return False

    async def _stream_once(
        self,
        client: httpx.AsyncClient,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[str, str, str | None, TokenUsage, str | None, int | None]:
        """发送单次流式请求（兼容非流式 JSON 容错）；遇 HTTP 504 返回 `status_code=504` 交由上层降档。"""
        # 显式使用归一化后的完整绝对 URL，避免外部注入带子路径 base_url 的 AsyncClient 重复拼接路径
        target_url = self._base_origin.copy_with(path=self._endpoint_path)
        req = client.build_request("POST", target_url, json=payload, headers=headers)
        assert_same_origin(self._base_origin, req.url)
        try:
            resp = await client.send(req, stream=True, follow_redirects=False)
        except httpx.TimeoutException as exc:
            raise _StreamAttemptError(exc, TokenUsage()) from exc
        try:
            assert_same_origin(self._base_origin, resp.url)
            if 300 <= resp.status_code < 400:
                location = resp.headers.get("location")
                if location:
                    assert_same_origin(self._base_origin, resp.url.join(location))
                raise httpx.HTTPStatusError(
                    f"OpenAI-compatible endpoint redirect rejected (HTTP {resp.status_code})",
                    request=httpx.Request(req.method, req.url),
                    response=httpx.Response(resp.status_code),
                )
            if resp.status_code == 504:
                return "", "", None, TokenUsage(), None, 504
            if resp.status_code >= 400:
                # 构造不含 Authorization 凭据头的错误对象
                raise httpx.HTTPStatusError(
                    f"OpenAI-compatible endpoint returned HTTP {resp.status_code}",
                    request=httpx.Request(req.method, req.url),
                    response=httpx.Response(resp.status_code),
                )

            content_type = resp.headers.get("content-type", "").lower()
            if "application/json" in content_type and "text/event-stream" not in content_type:
                chunks: list[bytes] = []
                total_bytes = 0
                try:
                    async for raw_chunk in resp.aiter_bytes():
                        total_bytes += len(raw_chunk)
                        if total_bytes > self.config.max_response_bytes:
                            raise ValueError(
                                f"OpenAI-compatible JSON response exceeds max_response_bytes "
                                f"({self.config.max_response_bytes})"
                            )
                        chunks.append(raw_chunk)
                except httpx.TimeoutException as exc:
                    raise _StreamAttemptError(exc, TokenUsage()) from exc
                body_obj = json.loads(b"".join(chunks).decode("utf-8", errors="replace"))
                if not isinstance(body_obj, Mapping):
                    raise ValueError("OpenAI-compatible non-stream JSON response must be an object")
                raw_model = body_obj.get("model")
                model_val = raw_model if isinstance(raw_model, str) and raw_model else None
                raw_usage = body_obj.get("usage")
                usage_val = _parse_token_usage(raw_usage if isinstance(raw_usage, Mapping) else None)
                json_content = ""
                json_reasoning = ""
                json_finish: str | None = None
                choices = body_obj.get("choices")
                if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)) and choices:
                    first = choices[0]
                    if isinstance(first, Mapping):
                        raw_finish = first.get("finish_reason")
                        if isinstance(raw_finish, str) and raw_finish:
                            json_finish = raw_finish
                        message = first.get("message")
                        if isinstance(message, Mapping):
                            json_content = _extract_delta_text(message.get("content"))
                            json_reasoning = _extract_delta_text(message.get("reasoning_content"))
                return json_content, json_reasoning, json_finish, usage_val, model_val, None

            content_parts: list[str] = []
            state: dict[str, Any] = {
                "model": None,
                "usage": None,
                "reasoning_parts": [],
                "finish_reason": None,
            }
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            buffer = ""
            total_bytes = 0
            done = False

            try:
                async for raw_chunk in resp.aiter_bytes():
                    total_bytes += len(raw_chunk)
                    if total_bytes > self.config.max_response_bytes:
                        raise ValueError(
                            f"OpenAI-compatible SSE response exceeds max_response_bytes "
                            f"({self.config.max_response_bytes})"
                        )
                    buffer += decoder.decode(raw_chunk, final=False)
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        if self._handle_sse_line(line, content_parts, state):
                            done = True
                            break
                    if done:
                        break

                if not done:
                    buffer += decoder.decode(b"", final=True)
                    if buffer.strip():
                        self._handle_sse_line(buffer, content_parts, state)
            except httpx.TimeoutException as exc:
                # 断流前尽力刷新缓冲区残帧，确保已到达的局部 usage 不被漏计
                try:
                    rem = buffer + decoder.decode(b"", final=True)
                    if rem.strip():
                        self._handle_sse_line(rem, content_parts, state)
                except Exception:
                    pass
                raise _StreamAttemptError(exc, _parse_token_usage(state["usage"])) from exc

            return (
                "".join(content_parts),
                "".join(state["reasoning_parts"]),
                state["finish_reason"],
                _parse_token_usage(state["usage"]),
                state["model"],
                None,
            )
        finally:
            await resp.aclose()

    async def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: Mapping[str, Any] | None = None,
        charge_id: str | None = None,
        cost_usd: float | None = None,
        budget_guard: EvolveBudgetGuard | None = None,
        include_stream_options: bool = True,
    ) -> OpenAiCompatResponse:
        """执行流式补全（含预算预检、单次 `504`/超时降档与 `charge_id` 幂等记账）。"""
        eff_guard = budget_guard if budget_guard is not None else self._budget_guard
        current_effort = reasoning_effort if reasoning_effort is not None else self.config.reasoning_effort
        downgraded = False
        headers = self._build_headers()

        async def _execute(client: httpx.AsyncClient) -> OpenAiCompatResponse:
            nonlocal current_effort, downgraded
            attempt_idx = 0
            pending_partial = TokenUsage()
            while True:
                if eff_guard is not None:
                    eff_guard.assert_within_budget()
                payload = self._build_payload(
                    messages,
                    effort=current_effort,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extra_body=extra_body,
                    include_stream_options=include_stream_options,
                )
                try:
                    (
                        content,
                        reasoning_content,
                        finish_reason,
                        usage,
                        model_name,
                        status_504,
                    ) = await self._stream_once(client, payload, headers)
                except _StreamAttemptError as attempt_err:
                    # 降档重试或最终抛错前先记入本轮已消耗的局部 usage 与 1 次调用；超预算立即熔断
                    if eff_guard is not None:
                        eff_guard.record(
                            attempt_err.partial_usage,
                            calls=1,
                            charge_id=self._attempt_charge_id(charge_id, attempt_idx),
                        )
                    else:
                        pending_partial = _merge_partial_usage(pending_partial, attempt_err.partial_usage)
                    next_effort = self._next_downgrade_effort(current_effort) if not downgraded else None
                    if next_effort is not None:
                        current_effort = next_effort
                        downgraded = True
                        attempt_idx += 1
                        continue
                    if eff_guard is None and (
                        pending_partial.prompt_tokens > 0
                        or pending_partial.completion_tokens > 0
                        or pending_partial.total_tokens > 0
                    ):
                        raise TimeoutWithPartialUsage(attempt_err.original, pending_partial) from None
                    raise attempt_err.original from None

                if status_504 == 504:
                    if eff_guard is not None:
                        eff_guard.record(
                            TokenUsage(),
                            calls=1,
                            charge_id=self._attempt_charge_id(charge_id, attempt_idx),
                        )
                    next_effort = self._next_downgrade_effort(current_effort) if not downgraded else None
                    if next_effort is not None:
                        current_effort = next_effort
                        downgraded = True
                        attempt_idx += 1
                        continue
                    raise httpx.HTTPStatusError(
                        "OpenAI-compatible endpoint returned HTTP 504",
                        request=httpx.Request("POST", self._base_origin.copy_with(path=self._endpoint_path)),
                        response=httpx.Response(504),
                    )

                if eff_guard is not None:
                    eff_guard.record(usage, cost_usd=cost_usd, calls=1, charge_id=charge_id)
                return OpenAiCompatResponse(
                    content=content,
                    usage=usage,
                    reasoning_content=reasoning_content,
                    finish_reason=finish_reason,
                    reasoning_effort_used=current_effort,
                    downgraded=downgraded,
                    model=model_name,
                )

        if self._external_client is not None:
            return await _execute(self._external_client)
        async with httpx.AsyncClient(
            base_url=str(self._base_origin),
            timeout=self.config.timeout_sec,
            follow_redirects=False,
        ) as client:
            return await _execute(client)


__all__ = [
    "AgentLlmRouterEvolveAdapter",
    "EvolveLlmClient",
    "OpenAiCompatConfig",
    "OpenAiCompatEvolveClient",
    "OpenAiCompatResponse",
    "normalize_openai_compat_url",
]
