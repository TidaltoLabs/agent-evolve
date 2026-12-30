"""演进目标协议（EvolveTarget）、脱敏 TraceCase 与影子写隔离 Probe 契约。"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from tidaltolabs.agent_core import (
    AgentContext,
    ModeSpec,
    ShadowWriteInterceptor,
    SurfaceSpec,
    ToolCallRequest,
    ToolRegistry,
    ToolResult,
    ToolRiskLevel,
    ToolSpec,
)
from tidaltolabs.agent_core.checkpoint import (
    HarnessBundle,
    ShadowCallRecord,
    ToolRecordReplayInterceptor,
)
from tidaltolabs.agent_core.hooks.contracts import ToolProceed, ToolShortCircuitErr, ToolShortCircuitOk
from tidaltolabs.agent_eval import EvalSetSummary
from tidaltolabs.agent_llm import TokenUsage

# 严格对齐 agent-runtime 安全标识符规范（禁控制字符、路径分隔符、冒号、'..'、末尾 '.' 与 '.lock'）
_SAFE_TENANT_SCOPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_tenant_scope(tenant_scope: str) -> str:
    """校验租户域标识 `tenant_scope`（默认 `global`），严防路径穿越与注入。"""
    if not isinstance(tenant_scope, str):
        raise ValueError("tenant_scope 必须为字符串")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in tenant_scope):
        raise ValueError(f"tenant_scope 包含控制字符: {tenant_scope!r}")
    if not tenant_scope or tenant_scope != tenant_scope.strip():
        raise ValueError(f"tenant_scope 不能为空且不得包含首尾空白: {tenant_scope!r}")
    if ".." in tenant_scope or "/" in tenant_scope or "\\" in tenant_scope or ":" in tenant_scope:
        raise ValueError(f"tenant_scope 包含非法路径或盘符字符: {tenant_scope!r}")
    if tenant_scope.endswith(".") or tenant_scope.lower().endswith(".lock"):
        raise ValueError(f"tenant_scope 不能以 '.' 或 '.lock' 结尾: {tenant_scope!r}")
    if not _SAFE_TENANT_SCOPE_RE.fullmatch(tenant_scope):
        raise ValueError(f"tenant_scope 格式非法: {tenant_scope!r}")
    return tenant_scope


@dataclass(frozen=True, kw_only=True)
class ToolContractSummary:
    """暴露给离线演进引擎的工具契约只读摘要（不含可执行 handler 引用）。"""

    name: str
    risk_level: ToolRiskLevel
    description: str = ""
    pack: str = "core"
    domain: str = ""
    is_meta: bool = False
    parameters_schema: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_tool_spec(cls, spec: ToolSpec) -> ToolContractSummary:
        """从 `agent_core.ToolSpec` 提取纯声明式摘要。"""
        return cls(
            name=spec.name,
            risk_level=spec.risk_level,
            description=spec.description,
            pack=spec.pack,
            domain=spec.domain,
            is_meta=spec.is_meta,
            parameters_schema=dict(spec.parameters_schema),
        )

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的工具契约字典。"""
        return {
            "name": self.name,
            "risk_level": self.risk_level.value,
            "description": self.description,
            "pack": self.pack,
            "domain": self.domain,
            "is_meta": self.is_meta,
            "parameters_schema": dict(self.parameters_schema),
        }


@dataclass(frozen=True, kw_only=True)
class TraceCase:
    """经入站清洗与脱敏后的单条线上对话演进样本。"""

    case_id: str
    runtime_key: str
    tenant_scope: str = "global"
    domain: str = "general"
    user_message: str = ""
    trajectory: tuple[Mapping[str, Any], ...] = ()
    error_tags: tuple[str, ...] = ()
    tool_error_count: int = 0
    step_count: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.case_id.strip():
            raise ValueError("case_id 不能为空")
        if not self.runtime_key.strip():
            raise ValueError("runtime_key 不能为空")
        validate_tenant_scope(self.tenant_scope)
        if self.tool_error_count < 0:
            raise ValueError("tool_error_count 不能为负数")
        if self.step_count < 0:
            raise ValueError("step_count 不能为负数")

    def to_dict(self) -> dict[str, Any]:
        """导出为 JSON 友好字典结构。"""
        return {
            "case_id": self.case_id,
            "runtime_key": self.runtime_key,
            "tenant_scope": self.tenant_scope,
            "domain": self.domain,
            "user_message": self.user_message,
            "trajectory": [dict(item) for item in self.trajectory],
            "error_tags": list(self.error_tags),
            "tool_error_count": self.tool_error_count,
            "step_count": self.step_count,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        default_runtime_key: str = "",
        default_tenant_scope: str = "global",
    ) -> TraceCase:
        """从 REST 返回字典构造脱敏 `TraceCase`。"""
        case_id = str(data.get("case_id") or data.get("caseId") or "").strip()
        runtime_key = str(data.get("runtime_key") or data.get("runtimeKey") or default_runtime_key).strip()
        tenant_scope = str(data.get("tenant_scope") or data.get("tenantScope") or default_tenant_scope).strip()
        domain = str(data.get("domain") or "general").strip() or "general"
        user_message = str(data.get("user_message") or data.get("userMessage") or "")
        raw_traj = data.get("trajectory") or ()
        traj = tuple(dict(item) for item in raw_traj if isinstance(item, Mapping))
        raw_tags = data.get("error_tags") or data.get("errorTags") or ()
        tags = tuple(str(t) for t in raw_tags if str(t).strip())
        raw_err_count = data.get("tool_error_count", data.get("toolErrorCount", 0))
        raw_step_count = data.get("step_count", data.get("stepCount", len(traj)))
        raw_meta = data.get("metadata") or {}
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        return cls(
            case_id=case_id,
            runtime_key=runtime_key,
            tenant_scope=tenant_scope,
            domain=domain,
            user_message=user_message,
            trajectory=traj,
            error_tags=tags,
            tool_error_count=int(raw_err_count or 0),
            step_count=int(raw_step_count or 0),
            metadata=meta,
        )


_MAX_REPLAY_STATS_DEPTH = 16


def _freeze_replay_stats_value(value: Any, *, depth: int = 0, seen: set[int] | None = None) -> Any:
    """递归冻结 `ProbeResult.replay_stats` 中的映射与序列，防止外部原地变异。"""
    if isinstance(value, (Mapping, list, tuple)):
        if depth >= _MAX_REPLAY_STATS_DEPTH:
            raise ValueError(f"ProbeResult.replay_stats 嵌套深度超过上限 {_MAX_REPLAY_STATS_DEPTH}")
        active = seen if seen is not None else set()
        obj_id = id(value)
        if obj_id in active:
            raise ValueError("ProbeResult.replay_stats 包含循环引用")
        active.add(obj_id)
        try:
            if isinstance(value, Mapping):
                return MappingProxyType(
                    {k: _freeze_replay_stats_value(v, depth=depth + 1, seen=active) for k, v in value.items()}
                )
            return tuple(_freeze_replay_stats_value(item, depth=depth + 1, seen=active) for item in value)
        finally:
            active.discard(obj_id)
    return value


@dataclass(frozen=True, kw_only=True)
class ProbeResult:
    """本地 Probe 影子试跑结果（记录用量、影子拦截记录与观测摘要）。"""

    proposal_id: str
    passed_cases: int
    total_cases: int
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    shadow_records: tuple[ShadowCallRecord, ...] = ()
    tool_error_count: int = 0
    avg_steps: float | None = None
    notes: str = ""
    unsafe_reason: str | None = None
    replay_stats: Mapping[str, Any] | None = None
    usage_already_recorded: bool = False
    recorded_budget_guard_id: int | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.replay_stats is not None:
            if not isinstance(self.replay_stats, Mapping):
                raise TypeError(
                    f"ProbeResult.replay_stats 必须为 Mapping 或 None，实际为 {type(self.replay_stats).__name__}"
                )
            # 递归冻结回放统计映射与嵌套容器，防止外部原地篡改
            object.__setattr__(self, "replay_stats", _freeze_replay_stats_value(self.replay_stats))

    @property
    def pass_rate(self) -> float:
        """返回 Probe 通过率（0.0 - 1.0）。"""
        if self.total_cases <= 0:
            return 0.0
        return self.passed_cases / self.total_cases


@dataclass(frozen=True, kw_only=True)
class ThreeSetEvaluation:
    """单次候选或基线在三集（diag / regression / holdout）上的评估结果汇总。"""

    diag: EvalSetSummary
    regression: EvalSetSummary
    holdout: EvalSetSummary
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    tool_error_rate: float | None = None
    avg_steps: float | None = None
    usage_already_recorded: bool = False
    recorded_budget_guard_id: int | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """导出为 JSON 友好字典结构（透传 `failure_breakdown` 与 `sample_notes`）。"""
        return {
            "diag": self.diag.to_dict(),
            "regression": self.regression.to_dict(),
            "holdout": self.holdout.to_dict(),
            "tool_error_rate": self.tool_error_rate,
            "avg_steps": self.avg_steps,
            "tokens_used": self.usage.total_tokens or (self.usage.prompt_tokens + self.usage.completion_tokens),
            "cost_usd": self.cost_usd,
        }


def compute_dataset_sha256(cases: Sequence[TraceCase]) -> str:
    """计算脱敏 TraceCase 集合的确定性 SHA-256 摘要。"""
    payload = [case.to_dict() for case in sorted(cases, key=lambda c: c.case_id)]
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


async def run_shadow_probe_tool_call(
    interceptor: ShadowWriteInterceptor,
    registry: ToolRegistry,
    call: ToolCallRequest,
    mode: ModeSpec,
    ctx: AgentContext,
    *,
    replay_interceptor: ToolRecordReplayInterceptor | None = None,
) -> ToolResult:
    """在强制挂载 `ShadowWriteInterceptor`（及可选 `ToolRecordReplayInterceptor`）前提下执行 Probe 工具调用。

    严守 C90（Fail-Closed）与拦截顺序（`order=0` 影子写拦截 → `order=1` 录播回放拦截）：
    - 非 `ToolRiskLevel.READ`、命中 `deny_tools`/`deny_predicate` 或未知工具一律由影子拦截器短路拦截；
    - 通过影子拦截后，若挂载 `replay_interceptor` 则优先查录播夹具；
      命中或 `fail_closed`/`shadow_stub` 未命中直接短路返回；
    - 仅当最终放行且工具严格为 `ToolRiskLevel.READ` 时才调用真实 `spec.handler`。
    """
    spec: ToolSpec | None = None
    for candidate in registry.list_all_specs():
        if candidate.name == call.name:
            spec = candidate
            break

    verdict = await interceptor.before_tool(call, spec, mode, ctx)
    if isinstance(verdict, ToolShortCircuitOk):
        return ToolResult(
            ok=True,
            text=verdict.observation,
            summary=dict(verdict.summary),
            scope_key=call.scope_key,
        )
    if not isinstance(verdict, ToolProceed):
        return ToolResult(
            ok=False,
            error_code="SHADOW_BLOCKED",
            error_message=f"Tool {call.name!r} blocked by ShadowWriteInterceptor fail-closed policy.",
            scope_key=call.scope_key,
        )

    if replay_interceptor is not None:
        replay_verdict = await replay_interceptor.before_tool(call, spec, mode, ctx)
        if isinstance(replay_verdict, ToolShortCircuitOk):
            return ToolResult(
                ok=True,
                text=replay_verdict.observation,
                summary=dict(replay_verdict.summary),
                scope_key=call.scope_key,
            )
        if isinstance(replay_verdict, ToolShortCircuitErr):
            return ToolResult(
                ok=False,
                error_code=replay_verdict.error_code,
                error_message=replay_verdict.hint,
                scope_key=call.scope_key,
            )

    if spec is not None and spec.risk_level is ToolRiskLevel.READ:
        return await spec.handler(dict(call.arguments), ctx)
    return ToolResult(
        ok=False,
        error_code="SHADOW_BLOCKED",
        error_message=f"Tool {call.name!r} blocked by ShadowWriteInterceptor fail-closed policy.",
        scope_key=call.scope_key,
    )


@runtime_checkable
class EvolveTarget(Protocol):
    """离线 Harness² 演进目标宿主抽象协议。"""

    @property
    def runtime_key(self) -> str: ...

    @property
    def app_version(self) -> str: ...

    @property
    def app_base_commit(self) -> str: ...

    @property
    def surface_spec(self) -> SurfaceSpec: ...

    @property
    def tool_registry(self) -> ToolRegistry: ...

    @property
    def base_bundle(self) -> HarnessBundle: ...

    @property
    def mode_spec(self) -> ModeSpec | None: ...

    def list_tool_contracts(self) -> tuple[ToolContractSummary, ...]: ...

    def export_surface_files(self, bundle: HarnessBundle) -> Mapping[str, str]: ...

    async def run_probe(
        self,
        bundle: HarnessBundle,
        cases: Sequence[TraceCase],
        *,
        proposal_id: str,
        shadow_interceptor: ShadowWriteInterceptor,
    ) -> ProbeResult: ...

    async def evaluate_three_sets(
        self,
        bundle: HarnessBundle,
        *,
        diag_cases: Sequence[TraceCase],
    ) -> ThreeSetEvaluation: ...


__all__ = [
    "EvolveTarget",
    "ProbeResult",
    "ThreeSetEvaluation",
    "ToolContractSummary",
    "TraceCase",
    "compute_dataset_sha256",
    "run_shadow_probe_tool_call",
    "validate_tenant_scope",
]
