"""离线录播回放 Probe 执行器与只读阻断桩演进目标基类（严守 C96 / C97）。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from tidaltolabs.agent_core import (
    AgentContext,
    ModeSpec,
    ShadowWriteInterceptor,
    SurfaceSpec,
    ToolCallRequest,
    ToolRegistry,
    ToolResult,
)
from tidaltolabs.agent_core.checkpoint import (
    HarnessBundle,
    ShadowCallRecord,
    ToolRecordReplayInterceptor,
    ToolReplayFixture,
    build_readonly_stub_registry,
)
from tidaltolabs.agent_core.checkpoint.replay import ReplayMissPolicy
from tidaltolabs.agent_core.checkpoint.shadow import DenyPredicate
from tidaltolabs.agent_eval import DEFAULT_VERDICT_MARKERS, sanitize_verdict_markers
from tidaltolabs.agent_llm import TokenUsage

from tidaltolabs.agent_evolve._async_utils import maybe_await
from tidaltolabs.agent_evolve._summary_helpers import sanitize_replay_stats
from tidaltolabs.agent_evolve.target import (
    ProbeResult,
    ThreeSetEvaluation,
    ToolContractSummary,
    TraceCase,
    run_shadow_probe_tool_call,
)


def extract_sanitized_observation_summary(
    result: ToolResult,
    *,
    max_chars: int = 240,
    verdict_markers: Sequence[str] = DEFAULT_VERDICT_MARKERS,
) -> dict[str, Any]:
    """从单次工具回放结果中提取脱敏观测摘要（零原文泄密、自动清洗裁决标记词）。"""
    raw_text = result.text if result.ok else (result.error_message or result.error_code or "")
    cleaned_text = sanitize_verdict_markers(str(raw_text), markers=verdict_markers)
    cleaned_text = cleaned_text.replace("\r", " ").replace("\n", " ").strip()
    if max_chars > 0 and len(cleaned_text) > max_chars:
        cleaned_text = cleaned_text[: max(0, max_chars - 3)] + "..."
    clean_error_code = (
        sanitize_verdict_markers(str(result.error_code), markers=verdict_markers)
        if result.error_code is not None
        else None
    )
    summary: dict[str, Any] = {
        "ok": bool(result.ok),
        "error_code": clean_error_code,
        "text_preview": cleaned_text,
        "text_len": len(str(raw_text)),
    }
    if result.summary:
        summary["summary_keys"] = sorted(
            sanitize_verdict_markers(str(k), markers=verdict_markers) for k in result.summary
        )
    return summary


def _extract_planned_calls(case: TraceCase) -> list[ToolCallRequest]:
    """从 `TraceCase.trajectory` 提取可供离线回放的工具调用序列。"""
    calls: list[ToolCallRequest] = []
    for idx, step in enumerate(case.trajectory):
        raw_name = step.get("tool_name") or step.get("name") or step.get("tool")
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        raw_args = step.get("arguments") or step.get("args") or {}
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                args_dict = dict(parsed) if isinstance(parsed, Mapping) else {}
            except ValueError:
                args_dict = {}
        elif isinstance(raw_args, Mapping):
            args_dict = dict(raw_args)
        else:
            args_dict = {}
        call_id = str(step.get("call_id") or f"{case.case_id}-call-{idx}")
        calls.append(ToolCallRequest(call_id=call_id, name=raw_name.strip(), arguments=args_dict))
    return calls


ProbeCallPlanner = Callable[
    [HarnessBundle, TraceCase],
    Sequence[ToolCallRequest] | Awaitable[Sequence[ToolCallRequest]],
]


class OfflineReplayProbeRunner:
    """强制双拦截 + 只读阻断桩 + 每轮 `fixture.clone()` 的离线 Probe 执行器。

    安全不变量：
    - 构造时通过 `build_readonly_stub_registry` 自动构建零 I/O 阻断桩注册表；
    - 每次 `run_probe(...)` 均克隆独立 `ToolReplayFixture`（隔离 `_consumed` 游标）；
    - 强制执行 `order=0 ShadowWriteInterceptor(fail_closed)` 与
      `order=1 ToolRecordReplayInterceptor(on_miss="fail_closed")`；
    - 输出经 `sanitize_replay_stats` 清洗的 `replay_stats`，显式记录 `real_handler_calls=0`、
      `fixture_sha256` 与 `hit_rate`。
    """

    def __init__(
        self,
        *,
        tool_names: Sequence[str],
        fixture: ToolReplayFixture,
        mode_spec: ModeSpec | None = None,
        tool_descriptions: Mapping[str, str] | None = None,
        on_miss: ReplayMissPolicy = "fail_closed",
        ignore_keys: tuple[str, ...] = (),
        deny_tools: tuple[str, ...] = (),
        deny_predicate: DenyPredicate | None = None,
        verdict_markers: Sequence[str] = DEFAULT_VERDICT_MARKERS,
        call_planner: ProbeCallPlanner | None = None,
    ) -> None:
        self.tool_names = tuple(tool_names)
        self.fixture = fixture
        self.mode_spec = mode_spec or ModeSpec(name="offline_probe", system_prompt="")
        self.stub_registry: ToolRegistry = build_readonly_stub_registry(
            self.tool_names,
            descriptions=tool_descriptions,
        )
        self.on_miss: ReplayMissPolicy = on_miss
        self.ignore_keys = tuple(ignore_keys)
        self.deny_tools = tuple(deny_tools)
        self.deny_predicate = deny_predicate
        self.verdict_markers = tuple(verdict_markers)
        self._call_planner = call_planner

    def _default_context(self, proposal_id: str, case_id: str) -> AgentContext:
        return AgentContext(
            user_id="offline-evolve",
            username="offline-evolve",
            mode=self.mode_spec.name,
            principal=None,
            conversation_uid=f"probe-{proposal_id}",
            run_id=f"{proposal_id}-{case_id}",
            llm=None,
        )

    def _build_replay_stats(
        self,
        replay_interceptor: ToolRecordReplayInterceptor,
        cloned_fixture: ToolReplayFixture,
    ) -> dict[str, Any]:
        raw_stats = dict(replay_interceptor.stats_dict())
        actual_fixture = getattr(replay_interceptor, "_fixture", None)
        eff_fixture = actual_fixture if isinstance(actual_fixture, ToolReplayFixture) else cloned_fixture
        actual_on_miss = raw_stats.get("on_miss") or getattr(replay_interceptor, "_on_miss", self.on_miss)
        # 强制离线回放统计含真实 handler 调用为 0、实际拦截器夹具条数/策略与命中率
        hits = int(raw_stats.get("hits", 0))
        misses = int(raw_stats.get("misses", 0))
        total = hits + misses
        raw_stats["real_handler_calls"] = 0
        raw_stats["fixture_entries"] = len(eff_fixture.entries)
        raw_stats["offline_only"] = True
        raw_stats["on_miss"] = actual_on_miss
        if "hit_rate" not in raw_stats:
            raw_stats["hit_rate"] = (hits / total) if total > 0 else 0.0
        if "fixture_sha256" not in raw_stats:
            fixture_json = json.dumps(
                eff_fixture.to_dict(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            raw_stats["fixture_sha256"] = hashlib.sha256(fixture_json.encode("utf-8")).hexdigest()
        return sanitize_replay_stats(raw_stats, markers=self.verdict_markers)

    async def run_probe(
        self,
        bundle: HarnessBundle,
        cases: Sequence[TraceCase],
        *,
        proposal_id: str,
        shadow_interceptor: ShadowWriteInterceptor | None = None,
        replay_interceptor: ToolRecordReplayInterceptor | None = None,
        usage: TokenUsage | None = None,
        cost_usd: float = 0.0,
    ) -> ProbeResult:
        """在隔离克隆夹具上执行全量样本离线回放 Probe，返回带白名单 `replay_stats` 的结果。"""
        eff_shadow = shadow_interceptor or ShadowWriteInterceptor(
            order=0,
            failure_policy="fail_closed",
            deny_tools=self.deny_tools,
            deny_predicate=self.deny_predicate,
        )
        # 每轮强制克隆夹具，确保 INV/DOM 等多维候选各自独立命中
        cloned_fixture = self.fixture.clone()
        eff_replay = (
            replay_interceptor
            if replay_interceptor is not None
            else ToolRecordReplayInterceptor(
                cloned_fixture,
                on_miss=self.on_miss,
                ignore_keys=self.ignore_keys,
                order=1,
                failure_policy="fail_closed",
            )
        )

        passed_cases = 0
        tool_error_count = 0
        total_steps = 0
        obs_previews: list[str] = []

        for case in cases:
            if self._call_planner is not None:
                planned = list(await maybe_await(self._call_planner(bundle, case)))
            else:
                planned = _extract_planned_calls(case)
            ctx = self._default_context(proposal_id, case.case_id)
            case_ok = True
            for call in planned:
                total_steps += 1
                res = await run_shadow_probe_tool_call(
                    eff_shadow,
                    self.stub_registry,
                    call,
                    self.mode_spec,
                    ctx,
                    replay_interceptor=eff_replay,
                )
                obs_summary = extract_sanitized_observation_summary(
                    res,
                    verdict_markers=self.verdict_markers,
                )
                if not res.ok:
                    tool_error_count += 1
                    case_ok = False
                obs_previews.append(
                    f"{case.case_id}:{call.name}:{'ok' if obs_summary['ok'] else obs_summary['error_code']}"
                )
            if case_ok:
                passed_cases += 1

        shadow_records: tuple[ShadowCallRecord, ...] = eff_shadow.records
        replay_stats = self._build_replay_stats(eff_replay, cloned_fixture)
        avg_steps: float | None = (total_steps / len(cases)) if (cases and total_steps > 0) else None
        notes = "; ".join(obs_previews[:10])
        return ProbeResult(
            proposal_id=proposal_id,
            passed_cases=passed_cases,
            total_cases=len(cases),
            usage=usage or TokenUsage(),
            cost_usd=cost_usd,
            shadow_records=shadow_records,
            tool_error_count=tool_error_count,
            avg_steps=avg_steps,
            notes=notes,
            replay_stats=replay_stats,
            # 纯离线确定性回放零 LLM 调用，未显式传入 usage/cost 时不虚增预算 calls 计数
            usage_already_recorded=(usage is None and cost_usd == 0.0),
        )


ThreeSetEvalFn = Callable[
    [HarnessBundle, Sequence[TraceCase]],
    ThreeSetEvaluation | Awaitable[ThreeSetEvaluation],
]
ExportSurfaceFn = Callable[[HarnessBundle], Mapping[str, str]]


class BaseOfflineEvolveTarget:
    """基于 `OfflineReplayProbeRunner` 与只读阻断桩的离线演进目标基类（严守 C96/C97）。"""

    def __init__(
        self,
        *,
        runtime_key: str,
        app_version: str,
        app_base_commit: str,
        surface_spec: SurfaceSpec,
        base_bundle: HarnessBundle,
        tool_names: Sequence[str],
        fixture: ToolReplayFixture,
        mode_spec: ModeSpec | None = None,
        tool_descriptions: Mapping[str, str] | None = None,
        on_miss: ReplayMissPolicy = "fail_closed",
        ignore_keys: tuple[str, ...] = (),
        deny_tools: tuple[str, ...] = (),
        deny_predicate: DenyPredicate | None = None,
        verdict_markers: Sequence[str] = DEFAULT_VERDICT_MARKERS,
        call_planner: ProbeCallPlanner | None = None,
        export_surface_fn: ExportSurfaceFn | None = None,
        evaluate_fn: ThreeSetEvalFn | None = None,
    ) -> None:
        self.runtime_key = runtime_key
        self.app_version = app_version
        self.app_base_commit = app_base_commit
        self.surface_spec = surface_spec
        self.base_bundle = base_bundle
        self.mode_spec = mode_spec or ModeSpec(name="offline_probe", system_prompt="")
        self.probe_runner = OfflineReplayProbeRunner(
            tool_names=tool_names,
            fixture=fixture,
            mode_spec=self.mode_spec,
            tool_descriptions=tool_descriptions,
            on_miss=on_miss,
            ignore_keys=ignore_keys,
            deny_tools=deny_tools,
            deny_predicate=deny_predicate,
            verdict_markers=verdict_markers,
            call_planner=call_planner,
        )
        self.tool_registry: ToolRegistry = self.probe_runner.stub_registry
        self._fixture = fixture
        self._export_surface_fn = export_surface_fn
        self._evaluate_fn = evaluate_fn

    def list_tool_contracts(self) -> tuple[ToolContractSummary, ...]:
        """返回纯声明式工具契约摘要列表（零可执行业务 handler）。"""
        return tuple(ToolContractSummary.from_tool_spec(s) for s in self.tool_registry.list_all_specs())

    def export_surface_files(self, bundle: HarnessBundle) -> Mapping[str, str]:
        """导出候选 Bundle 对应的声明式表面文件集合。"""
        if self._export_surface_fn is not None:
            return self._export_surface_fn(bundle)
        files: dict[str, str] = {}
        for key, text in sorted(bundle.system_prompts.items()):
            safe_key = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in key)
            files[f"surface/prompts/{safe_key}.md"] = text
        return files

    async def run_probe(
        self,
        bundle: HarnessBundle,
        cases: Sequence[TraceCase],
        *,
        proposal_id: str,
        shadow_interceptor: ShadowWriteInterceptor,
        replay_interceptor: ToolRecordReplayInterceptor | None = None,
    ) -> ProbeResult:
        """优先尊重外部传入的 `replay_interceptor` 覆盖；缺失时使用全新 `fixture.clone()`。"""
        if replay_interceptor is not None:
            eff_replay = replay_interceptor
        else:
            fresh_fixture = self._fixture.clone()
            eff_replay = ToolRecordReplayInterceptor(
                fresh_fixture,
                on_miss=self.probe_runner.on_miss,
                ignore_keys=self.probe_runner.ignore_keys,
                order=1,
                failure_policy="fail_closed",
            )
        return await self.probe_runner.run_probe(
            bundle,
            cases,
            proposal_id=proposal_id,
            shadow_interceptor=shadow_interceptor,
            replay_interceptor=eff_replay,
        )

    async def evaluate_three_sets(
        self,
        bundle: HarnessBundle,
        *,
        diag_cases: Sequence[TraceCase],
    ) -> ThreeSetEvaluation:
        """执行三集评估（由子类重写或通过 `evaluate_fn` 注入）。"""
        if self._evaluate_fn is None:
            raise NotImplementedError("BaseOfflineEvolveTarget 需要子类重写 evaluate_three_sets 或传入 evaluate_fn")
        return await maybe_await(self._evaluate_fn(bundle, diag_cases))


__all__ = [
    "BaseOfflineEvolveTarget",
    "ExportSurfaceFn",
    "OfflineReplayProbeRunner",
    "ProbeCallPlanner",
    "ThreeSetEvalFn",
    "extract_sanitized_observation_summary",
]
