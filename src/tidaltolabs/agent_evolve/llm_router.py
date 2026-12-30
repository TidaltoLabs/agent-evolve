"""多角色强弱模型路由、重试降档与线程安全计账器（严守 C98）。"""

from __future__ import annotations

import asyncio
import math
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import httpx
from tidaltolabs.agent_llm import EvolveBudgetGuard, TokenUsage

from tidaltolabs.agent_evolve.llm_helpers import (
    EvolveLlmClient,
    OpenAiCompatConfig,
    OpenAiCompatEvolveClient,
)

LlmRole = Literal["diagnoser", "proposer", "judge", "probe"]
SleepFn = Callable[[float], Awaitable[None]]


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        delay = float(header_value.strip())
    except ValueError:
        return None
    return delay if delay >= 0.0 else None


def _validate_optional_max_tokens(val: int | None, label: str) -> None:
    if val is None:
        return
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{label} 必须为 >= 1 的非布尔整数")


def _validate_optional_temperature(val: float | None, label: str) -> None:
    if val is None:
        return
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
        or not (0.0 <= float(val) <= 2.0)
    ):
        raise ValueError(f"{label} 必须为有限数值且位于 [0.0, 2.0]")


def _validate_optional_top_p(val: float | None, label: str) -> None:
    if val is None:
        return
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
        or not (0.0 < float(val) <= 1.0)
    ):
        raise ValueError(f"{label} 必须为有限数值且位于 (0.0, 1.0]")


@dataclass(frozen=True, kw_only=True)
class StrongLlmSlotConfig:
    """强模型槽位配置（支持 `diagnoser` / `proposer` / `judge` 独立覆写与美元单价估算）。"""

    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    endpoint_path: str = "/v1/chat/completions"
    allow_insecure_http: bool = False
    reasoning_effort: str | None = None
    service_tier: str | None = None
    downgrade_chain: tuple[str, ...] = ("xhigh", "high", "medium", "low")
    timeout_sec: float = 120.0
    max_response_bytes: int = 16_777_216
    prompt_usd_per_1m: float = 0.0
    completion_usd_per_1m: float = 0.0
    cached_usd_per_1m: float = 0.0
    max_retries: int = 3
    backoff_base_sec: float = 0.25
    backoff_max_sec: float = 8.0
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    diagnoser_max_tokens: int | None = None
    proposer_max_tokens: int | None = None
    judge_max_tokens: int | None = None
    diagnoser_override: StrongLlmSlotConfig | None = None
    proposer_override: StrongLlmSlotConfig | None = None
    judge_override: StrongLlmSlotConfig | None = None

    def __post_init__(self) -> None:
        for field_name, val in (
            ("prompt_usd_per_1m", self.prompt_usd_per_1m),
            ("completion_usd_per_1m", self.completion_usd_per_1m),
            ("cached_usd_per_1m", self.cached_usd_per_1m),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val < 0.0
            ):
                raise ValueError(f"StrongLlmSlotConfig.{field_name} 必须为有限且 >= 0 的数值")
        if (
            isinstance(self.timeout_sec, bool)
            or not isinstance(self.timeout_sec, (int, float))
            or not math.isfinite(self.timeout_sec)
            or self.timeout_sec <= 0.0
        ):
            raise ValueError("StrongLlmSlotConfig.timeout_sec 必须为有限且 > 0 的数值")
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int) or self.max_retries < 0:
            raise ValueError("StrongLlmSlotConfig.max_retries 必须为 >= 0 的整数")
        _validate_optional_max_tokens(self.max_tokens, "StrongLlmSlotConfig.max_tokens")
        _validate_optional_max_tokens(self.diagnoser_max_tokens, "StrongLlmSlotConfig.diagnoser_max_tokens")
        _validate_optional_max_tokens(self.proposer_max_tokens, "StrongLlmSlotConfig.proposer_max_tokens")
        _validate_optional_max_tokens(self.judge_max_tokens, "StrongLlmSlotConfig.judge_max_tokens")
        _validate_optional_temperature(self.temperature, "StrongLlmSlotConfig.temperature")
        _validate_optional_top_p(self.top_p, "StrongLlmSlotConfig.top_p")

    def for_role(self, role: LlmRole) -> StrongLlmSlotConfig:
        """解析指定强模型角色对应的最终槽位配置（含 3 级 `max_tokens`/`temperature`/`top_p` 继承）。"""
        role_max_map = {
            "diagnoser": self.diagnoser_max_tokens,
            "proposer": self.proposer_max_tokens,
            "judge": self.judge_max_tokens,
        }
        override_map = {
            "diagnoser": self.diagnoser_override,
            "proposer": self.proposer_override,
            "judge": self.judge_override,
        }
        role_max = role_max_map.get(role)
        override = override_map.get(role)
        if override is not None:
            eff_max_tokens = (
                override.max_tokens
                if override.max_tokens is not None
                else (role_max if role_max is not None else self.max_tokens)
            )
            eff_temperature = (
                override.temperature if override.temperature is not None else self.temperature
            )
            eff_top_p = override.top_p if override.top_p is not None else self.top_p
            return replace(
                override,
                max_tokens=eff_max_tokens,
                temperature=eff_temperature,
                top_p=eff_top_p,
            )
        if role_max is not None and role_max != self.max_tokens:
            return replace(self, max_tokens=role_max)
        return self

    def estimate_cost_usd(self, usage: TokenUsage) -> float:
        """根据配置单价估算本次调用美元费用（区分普通输入与缓存命中输入）。"""
        cached = min(max(0, usage.cached_tokens), max(0, usage.prompt_tokens))
        uncached_prompt = max(0, usage.prompt_tokens - cached)
        completion = max(0, usage.completion_tokens)
        cost = (
            (uncached_prompt / 1_000_000.0) * self.prompt_usd_per_1m
            + (cached / 1_000_000.0) * self.cached_usd_per_1m
            + (completion / 1_000_000.0) * self.completion_usd_per_1m
        )
        return round(cost, 8)

    def to_openai_compat_config(self) -> OpenAiCompatConfig:
        """转为底层 `OpenAiCompatConfig`（禁用底层自降档，统一由路由器调度）。"""
        return OpenAiCompatConfig(
            base_url=self.base_url,
            model=self.model,
            api_key=self.api_key,
            endpoint_path=self.endpoint_path,
            allow_insecure_http=self.allow_insecure_http,
            reasoning_effort=self.reasoning_effort,
            service_tier=self.service_tier,
            downgrade_chain=(),
            timeout_sec=self.timeout_sec,
            max_response_bytes=self.max_response_bytes,
        )


@dataclass(frozen=True, kw_only=True)
class ProbeLlmSlotConfig:
    """弱/本地 Probe 模型槽位配置（费用恒固定为 `0.0`）。"""

    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    endpoint_path: str = "/v1/chat/completions"
    allow_insecure_http: bool = False
    timeout_sec: float = 120.0
    max_response_bytes: int = 16_777_216
    max_retries: int = 2
    backoff_base_sec: float = 0.25
    backoff_max_sec: float = 8.0
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None

    def __post_init__(self) -> None:
        _validate_optional_max_tokens(self.max_tokens, "ProbeLlmSlotConfig.max_tokens")
        _validate_optional_temperature(self.temperature, "ProbeLlmSlotConfig.temperature")
        _validate_optional_top_p(self.top_p, "ProbeLlmSlotConfig.top_p")

    def to_openai_compat_config(self) -> OpenAiCompatConfig:
        """转为底层 `OpenAiCompatConfig`。"""
        return OpenAiCompatConfig(
            base_url=self.base_url,
            model=self.model,
            api_key=self.api_key,
            endpoint_path=self.endpoint_path,
            allow_insecure_http=self.allow_insecure_http,
            downgrade_chain=(),
            timeout_sec=self.timeout_sec,
            max_response_bytes=self.max_response_bytes,
        )


@dataclass(frozen=True, kw_only=True)
class EvolveLlmResult:
    """经 `EvolveLlmRouter` 调度后的统一调用结果（含剥离留痕与费用明细）。"""

    role: LlmRole
    content: str
    usage: TokenUsage
    cost_usd: float
    reasoning_content: str = ""
    finish_reason: str | None = None
    model: str | None = None
    reasoning_effort_used: str | None = None
    downgraded: bool = False
    stripped_params: tuple[str, ...] = ()
    attempts: int = 1
    charge_id: str | None = None

    @property
    def is_length_truncated(self) -> bool:
        """返回响应是否因达到输出上限（`finish_reason == 'length'`）而被截断。"""
        return self.finish_reason == "length"


class EvolveLlmRouter:
    """演进多角色 LLM 路由器。

    可靠性与计账保证：
    - 遇 HTTP `400` 仅单次剥离 `response_format` 与/或 `stream_options`，留痕 `stripped_params`；
    - 遇 HTTP `429` / `5xx`（不含 `504`）/ 瞬态网络异常按指数退避重试并尊重 `Retry-After`；
    - 遇 HTTP `504` 或超时沿 `downgrade_chain` 执行单次降档重试；
    - 每次尝试使用独立 attempt 级 `charge_id` 防漏计与双计，全部计账经 `threading.Lock` 原子更新；
    - `probe` 角色费用恒为 `0.0`。
    """

    def __init__(
        self,
        *,
        strong_config: StrongLlmSlotConfig | None = None,
        probe_config: ProbeLlmSlotConfig | None = None,
        budget_guard: EvolveBudgetGuard | None = None,
        clients: Mapping[str, EvolveLlmClient] | None = None,
        http_client: httpx.AsyncClient | None = None,
        sleep_fn: SleepFn = asyncio.sleep,
    ) -> None:
        self.strong_config = strong_config
        self.probe_config = probe_config
        self.budget_guard = budget_guard
        self._injected_clients: dict[str, EvolveLlmClient] = dict(clients or {})
        self._http_client = http_client
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()
        self._usage_by_role: dict[str, dict[str, int]] = {}
        self._cost_by_role: dict[str, float] = {}
        self._calls_by_role: dict[str, int] = {}
        self._seen_charge_ids: set[str] = set()

    def _resolve_client(
        self,
        role: LlmRole,
    ) -> tuple[EvolveLlmClient, StrongLlmSlotConfig | ProbeLlmSlotConfig | None]:
        strong_role_cfg = self.strong_config.for_role(role) if self.strong_config is not None else None
        if role in self._injected_clients:
            cfg: StrongLlmSlotConfig | ProbeLlmSlotConfig | None = (
                self.probe_config if role == "probe" else strong_role_cfg
            )
            return self._injected_clients[role], cfg
        group = "probe" if role == "probe" else "strong"
        if group in self._injected_clients:
            cfg = self.probe_config if role == "probe" else strong_role_cfg
            return self._injected_clients[group], cfg
        if role == "probe":
            if self.probe_config is None:
                raise ValueError("未配置 probe_config 且未注入 probe 客户端")
            probe_client = OpenAiCompatEvolveClient(
                self.probe_config.to_openai_compat_config(),
                client=self._http_client,
            )
            return probe_client, self.probe_config
        if self.strong_config is None:
            raise ValueError(f"未配置 strong_config 且未注入 {role!r} 客户端")
        eff_cfg = self.strong_config.for_role(role)
        return OpenAiCompatEvolveClient(eff_cfg.to_openai_compat_config(), client=self._http_client), eff_cfg

    @staticmethod
    def _next_effort(chain: Sequence[str], current: str | None) -> str | None:
        if current is None or not chain:
            return None
        try:
            idx = list(chain).index(current)
        except ValueError:
            return None
        if idx + 1 >= len(chain):
            return None
        return chain[idx + 1]

    @staticmethod
    def _attempt_charge_id(base_charge_id: str | None, attempt_idx: int) -> str | None:
        if base_charge_id is None:
            return None
        cleaned = base_charge_id.strip()
        if not cleaned:
            return None
        return f"{cleaned}:attempt{attempt_idx}"

    def _record_accounting(
        self,
        *,
        role: LlmRole,
        usage: TokenUsage,
        cost_usd: float,
        charge_id: str | None,
    ) -> None:
        with self._lock:
            if charge_id is not None:
                if charge_id in self._seen_charge_ids:
                    return
                self._seen_charge_ids.add(charge_id)
            bucket = self._usage_by_role.setdefault(
                role,
                {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "cached_tokens": 0,
                    "reasoning_tokens": 0,
                },
            )
            total = usage.total_tokens or (usage.prompt_tokens + usage.completion_tokens)
            bucket["prompt_tokens"] += int(usage.prompt_tokens)
            bucket["completion_tokens"] += int(usage.completion_tokens)
            bucket["total_tokens"] += int(total)
            bucket["cached_tokens"] += int(usage.cached_tokens)
            bucket["reasoning_tokens"] += int(usage.reasoning_tokens)
            self._cost_by_role[role] = round(self._cost_by_role.get(role, 0.0) + float(cost_usd), 8)
            self._calls_by_role[role] = self._calls_by_role.get(role, 0) + 1
        if self.budget_guard is not None:
            self.budget_guard.record(usage, cost_usd=cost_usd, calls=1, charge_id=charge_id)

    @staticmethod
    def _compute_cost(
        role: LlmRole,
        cfg: StrongLlmSlotConfig | ProbeLlmSlotConfig | None,
        usage: TokenUsage,
    ) -> float:
        if role == "probe":
            return 0.0
        if isinstance(cfg, StrongLlmSlotConfig):
            return cfg.estimate_cost_usd(usage)
        return 0.0

    @staticmethod
    def _client_supports_omit_stream_options(client: EvolveLlmClient) -> bool:
        import inspect

        try:
            sig = inspect.signature(client.complete)
        except (TypeError, ValueError):
            return False
        for name, param in sig.parameters.items():
            if param.kind is inspect.Parameter.VAR_KEYWORD or name == "include_stream_options":
                return True
        return False

    async def complete(
        self,
        role: LlmRole,
        messages: Sequence[Mapping[str, Any]],
        *,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
        charge_id: str | None = None,
    ) -> EvolveLlmResult:
        """按角色路由执行调用（含 400 参数剥离、429/5xx 退避、504 单次降档与原子计账）。"""
        _validate_optional_max_tokens(max_tokens, "EvolveLlmRouter.complete.max_tokens")
        _validate_optional_temperature(temperature, "EvolveLlmRouter.complete.temperature")
        _validate_optional_top_p(top_p, "EvolveLlmRouter.complete.top_p")
        client, cfg = self._resolve_client(role)
        max_retries = cfg.max_retries if cfg is not None else 2
        backoff_base = cfg.backoff_base_sec if cfg is not None else 0.25
        backoff_max = cfg.backoff_max_sec if cfg is not None else 8.0
        chain: tuple[str, ...] = cfg.downgrade_chain if isinstance(cfg, StrongLlmSlotConfig) else ()
        current_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else (cfg.reasoning_effort if isinstance(cfg, StrongLlmSlotConfig) else None)
        )
        eff_max_tokens = max_tokens if max_tokens is not None else (cfg.max_tokens if cfg is not None else None)
        eff_temperature = temperature if temperature is not None else (cfg.temperature if cfg is not None else None)
        eff_top_p = top_p if top_p is not None else (cfg.top_p if cfg is not None else None)
        cur_extra = dict(extra_body) if extra_body is not None else {}
        if "top_p" in cur_extra:
            if cur_extra["top_p"] is None:
                cur_extra.pop("top_p", None)
            else:
                _validate_optional_top_p(cur_extra["top_p"], "EvolveLlmRouter.complete.extra_body['top_p']")
        if eff_top_p is not None and "top_p" not in cur_extra:
            cur_extra["top_p"] = eff_top_p
        include_stream_options = True
        supports_omit_stream_options = self._client_supports_omit_stream_options(client)
        stripped_params: list[str] = []
        stripped_once = False
        downgraded = False
        transient_retries = 0
        attempt_idx = 0

        while True:
            if self.budget_guard is not None:
                self.budget_guard.assert_within_budget()
            attempt_cid = self._attempt_charge_id(charge_id, attempt_idx)
            kwargs: dict[str, Any] = {
                "reasoning_effort": current_effort,
                "temperature": eff_temperature,
                "max_tokens": eff_max_tokens,
                "extra_body": cur_extra or None,
                "charge_id": attempt_cid,
                "budget_guard": None,
            }
            if supports_omit_stream_options:
                kwargs["include_stream_options"] = include_stream_options

            try:
                resp = await client.complete(messages, **kwargs)
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code if exc.response is not None else 0
                if status == 400 and not stripped_once:
                    removed: list[str] = []
                    if "response_format" in cur_extra:
                        cur_extra.pop("response_format", None)
                        removed.append("response_format")
                    if include_stream_options and supports_omit_stream_options:
                        include_stream_options = False
                        removed.append("stream_options")
                    if removed:
                        stripped_once = True
                        stripped_params.extend(removed)
                        self._record_accounting(role=role, usage=TokenUsage(), cost_usd=0.0, charge_id=attempt_cid)
                        attempt_idx += 1
                        continue
                if status == 504:
                    self._record_accounting(role=role, usage=TokenUsage(), cost_usd=0.0, charge_id=attempt_cid)
                    next_eff = self._next_effort(chain, current_effort) if not downgraded else None
                    if next_eff is not None:
                        current_effort = next_eff
                        downgraded = True
                        attempt_idx += 1
                        continue
                    raise
                if (status == 429 or 500 <= status < 600) and transient_retries < max_retries:
                    self._record_accounting(role=role, usage=TokenUsage(), cost_usd=0.0, charge_id=attempt_cid)
                    retry_after = (
                        _parse_retry_after(exc.response.headers.get("Retry-After"))
                        if exc.response is not None
                        else None
                    )
                    delay = min(
                        retry_after if retry_after is not None else backoff_base * (2**transient_retries),
                        backoff_max,
                    )
                    transient_retries += 1
                    attempt_idx += 1
                    await self._sleep_fn(delay)
                    continue
                self._record_accounting(role=role, usage=TokenUsage(), cost_usd=0.0, charge_id=attempt_cid)
                raise
            except httpx.TimeoutException as exc:
                raw_partial = getattr(exc, "partial_usage", None)
                partial_usage = raw_partial if isinstance(raw_partial, TokenUsage) else TokenUsage()
                partial_cost = self._compute_cost(role, cfg, partial_usage)
                self._record_accounting(
                    role=role,
                    usage=partial_usage,
                    cost_usd=partial_cost,
                    charge_id=attempt_cid,
                )
                next_eff = self._next_effort(chain, current_effort) if not downgraded else None
                if next_eff is not None:
                    current_effort = next_eff
                    downgraded = True
                    attempt_idx += 1
                    continue
                raise
            except httpx.TransportError:
                self._record_accounting(role=role, usage=TokenUsage(), cost_usd=0.0, charge_id=attempt_cid)
                if transient_retries < max_retries:
                    delay = min(backoff_base * (2**transient_retries), backoff_max)
                    transient_retries += 1
                    attempt_idx += 1
                    await self._sleep_fn(delay)
                    continue
                raise

            cost_usd = self._compute_cost(role, cfg, resp.usage)
            self._record_accounting(role=role, usage=resp.usage, cost_usd=cost_usd, charge_id=attempt_cid)
            eff_downgraded = downgraded or bool(resp.downgraded)
            return EvolveLlmResult(
                role=role,
                content=resp.content,
                usage=resp.usage,
                cost_usd=cost_usd,
                reasoning_content=resp.reasoning_content,
                finish_reason=resp.finish_reason,
                model=resp.model,
                reasoning_effort_used=resp.reasoning_effort_used or current_effort,
                downgraded=eff_downgraded,
                stripped_params=tuple(stripped_params),
                attempts=attempt_idx + 1,
                charge_id=attempt_cid,
            )

    def total_usage_summary(self) -> dict[str, Any]:
        """线程安全返回全角色汇总 Token 细项、美元成本与调用次数。"""
        with self._lock:
            totals = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
            }
            by_role: dict[str, dict[str, Any]] = {}
            total_cost = 0.0
            total_calls = 0
            all_roles = sorted(set(self._usage_by_role) | set(self._calls_by_role))
            for role in all_roles:
                u = dict(
                    self._usage_by_role.get(
                        role,
                        {
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                            "cached_tokens": 0,
                            "reasoning_tokens": 0,
                        },
                    )
                )
                c = self._cost_by_role.get(role, 0.0)
                calls = self._calls_by_role.get(role, 0)
                by_role[role] = {**u, "cost_usd": c, "calls": calls}
                for key in totals:
                    totals[key] += u[key]
                total_cost += c
                total_calls += calls
            return {
                **totals,
                "cost_usd": round(total_cost, 8),
                "calls": total_calls,
                "by_role": by_role,
            }


__all__ = [
    "EvolveLlmResult",
    "EvolveLlmRouter",
    "LlmRole",
    "ProbeLlmSlotConfig",
    "StrongLlmSlotConfig",
]
