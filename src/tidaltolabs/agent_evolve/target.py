"""演进目标协议（EvolveTarget）、脱敏 TraceCase 与影子写隔离 Probe 契约。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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
from tidaltolabs.agent_core.checkpoint import HarnessBundle, ShadowCallRecord
from tidaltolabs.agent_core.hooks.contracts import ToolProceed, ToolShortCircuitOk
from tidaltolabs.agent_eval import EvalSetSummary
from tidaltolabs.agent_llm import TokenUsage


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
        if self.tool_error_count < 0:
            raise ValueError("tool_error_count 不能为负数")
        if self.step_count < 0:
            raise ValueError("step_count 不能为负数")

    def to_dict(self) -> dict[str, Any]:
        """导出为 JSON 友好字典结构。"""
        return {
            "case_id": self.case_id,
            "runtime_key": self.runtime_key,
            "domain": self.domain,
            "user_message": self.user_message,
            "trajectory": [dict(item) for item in self.trajectory],
            "error_tags": list(self.error_tags),
            "tool_error_count": self.tool_error_count,
            "step_count": self.step_count,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, default_runtime_key: str = "") -> TraceCase:
        """从 REST 返回字典构造脱敏 `TraceCase`。"""
        case_id = str(data.get("case_id") or data.get("caseId") or "").strip()
        runtime_key = str(data.get("runtime_key") or data.get("runtimeKey") or default_runtime_key).strip()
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
            domain=domain,
            user_message=user_message,
            trajectory=traj,
            error_tags=tags,
            tool_error_count=int(raw_err_count or 0),
            step_count=int(raw_step_count or 0),
            metadata=meta,
        )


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
    avg_steps: float = 0.0
    notes: str = ""
    unsafe_reason: str | None = None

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
    tool_error_rate: float = 0.0
    avg_steps: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """导出为 JSON 友好字典结构。"""
        return {
            "diag": {
                "name": self.diag.name,
                "pass_rate": self.diag.pass_rate,
                "sample_size": self.diag.sample_size,
                "passed_count": self.diag.passed_count,
            },
            "regression": {
                "name": self.regression.name,
                "pass_rate": self.regression.pass_rate,
                "sample_size": self.regression.sample_size,
                "passed_count": self.regression.passed_count,
            },
            "holdout": {
                "name": self.holdout.name,
                "pass_rate": self.holdout.pass_rate,
                "sample_size": self.holdout.sample_size,
                "passed_count": self.holdout.passed_count,
            },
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
) -> ToolResult:
    """在强制挂载 `ShadowWriteInterceptor` 的前提下执行单次 Probe 工具调用。

    严守 C90（Fail-Closed）：
    - 仅当工具已注册且 `type(spec.risk_level) is ToolRiskLevel and spec.risk_level is ToolRiskLevel.READ`
      时才调用真实 `spec.handler`；
    - 其余任何写工具、审批工具、禁用工具或未知工具一律由拦截器短路返回确定性模拟响应。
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
    if isinstance(verdict, ToolProceed) and spec is not None and spec.risk_level is ToolRiskLevel.READ:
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
]
