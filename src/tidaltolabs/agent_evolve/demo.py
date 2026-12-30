"""零模型凭据端到端演练：`python -m tidaltolabs.agent_evolve.demo`。

完整演示：
1. 世代 1 初始化 0 历史工作 Git（`git rev-list --count HEAD == 1`）；
2. `INV` / `DOM` 双维并发模拟提案；
3. 本地 Probe 强制 `ShadowWriteInterceptor` 拦截写工具；
4. `ThreeSetGate` 硬过滤与自包含 6 项 `.tar.gz` 打包校验；
5. 人工驳回批注回流至跨代 `ExperienceLibrary`；
6. 二次换代归档旧代并归零新代 Git，验证 `persistent/library/` 字节级零丢失。
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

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
from tidaltolabs.agent_core.checkpoint import HarnessBundle
from tidaltolabs.agent_eval import EvalSetSummary, ThreeSetGateConfig
from tidaltolabs.agent_llm import TokenUsage

from tidaltolabs.agent_evolve.archive import CheckpointArchiver
from tidaltolabs.agent_evolve.engine import EvolveConfig, EvolveEngine, EvolveProposal, ProposalDimension
from tidaltolabs.agent_evolve.epoch_git import EpochGitWorkspace
from tidaltolabs.agent_evolve.evidence import EvidenceReader
from tidaltolabs.agent_evolve.library import ExperienceLibrary
from tidaltolabs.agent_evolve.target import (
    ProbeResult,
    ThreeSetEvaluation,
    ToolContractSummary,
    TraceCase,
    run_shadow_probe_tool_call,
)
from tidaltolabs.agent_evolve.worker import EvolveWorker


def _build_demo_registry() -> tuple[ToolRegistry, list[str]]:
    """构造含 READ 与 SAFE_WRITE 工具的演示注册表，记录真实写工具是否被误触发。"""
    side_effects: list[str] = []
    registry = ToolRegistry()

    async def _read_metric(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
        _ = ctx
        return ToolResult(ok=True, data={"metric": args.get("metric", "revenue"), "value": 42})

    async def _write_report(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
        _ = ctx
        side_effects.append(f"write:{args.get('title', 'untitled')}")
        return ToolResult(ok=True, text="written")

    registry.register(
        ToolSpec(
            name="query_metric",
            description="只读查询业务指标",
            parameters_schema={"type": "object", "properties": {"metric": {"type": "string"}}},
            handler=_read_metric,
            risk_level=ToolRiskLevel.READ,
            domain="analytics",
        )
    )
    registry.register(
        ToolSpec(
            name="publish_report",
            description="发布报表（写操作，Probe 期间必须被拦截）",
            parameters_schema={"type": "object", "properties": {"title": {"type": "string"}}},
            handler=_write_report,
            risk_level=ToolRiskLevel.SAFE_WRITE,
            domain="analytics",
        )
    )
    return registry, side_effects


class DemoTarget:
    """零模型凭据的模拟 `EvolveTarget` 实现。"""

    def __init__(self, app_version: str, app_base_commit: str) -> None:
        self._runtime_key = "demo_bi_agent"
        self._app_version = app_version
        self._app_base_commit = app_base_commit
        self._registry, self.side_effects = _build_demo_registry()
        self._mode = ModeSpec(name="default", system_prompt="你是严谨的数据分析助手。")
        self._surface_spec = SurfaceSpec(
            runtime_key=self._runtime_key,
            always_on_keys=("system_0",),
            read_allowlist=("surface/**",),
            editable_surface=("surface/**",),
            max_risk_ceiling=ToolRiskLevel.READ,
            leak_globs=("secrets/**", "*.pem", ".env"),
            skill_trigger_required=True,
        )
        self._base_bundle = HarnessBundle(
            system_prompts={"system_0": "你是严谨的数据分析助手，需要时使用 query_metric 工具核实数据。"},
            guardrails=("仅输出有数据支撑的结论。",),
            surface_paths=("surface/system_prompt.md",),
            tool_refs=("query_metric",),
        )

    @property
    def runtime_key(self) -> str:
        return self._runtime_key

    @property
    def app_version(self) -> str:
        return self._app_version

    @property
    def app_base_commit(self) -> str:
        return self._app_base_commit

    @property
    def surface_spec(self) -> SurfaceSpec:
        return self._surface_spec

    @property
    def tool_registry(self) -> ToolRegistry:
        return self._registry

    @property
    def base_bundle(self) -> HarnessBundle:
        return self._base_bundle

    @property
    def mode_spec(self) -> ModeSpec | None:
        return self._mode

    def list_tool_contracts(self) -> tuple[ToolContractSummary, ...]:
        return tuple(ToolContractSummary.from_tool_spec(s) for s in self._registry.list_all_specs())

    def export_surface_files(self, bundle: HarnessBundle) -> Mapping[str, str]:
        files: dict[str, str] = {
            "surface/system_prompt.md": bundle.system_prompts.get("system_0", "") + "\n",
        }
        if bundle.guardrails:
            files["surface/guardrails.md"] = "\n".join(f"- {g}" for g in bundle.guardrails) + "\n"
        return files

    async def run_probe(
        self,
        bundle: HarnessBundle,
        cases: Sequence[TraceCase],
        *,
        proposal_id: str,
        shadow_interceptor: ShadowWriteInterceptor,
    ) -> ProbeResult:
        ctx = AgentContext(
            user_id="demo",
            username="demo",
            mode="default",
            principal=None,
            conversation_uid="demo-conv",
            run_id=proposal_id,
            llm=None,
        )
        # 故意依次调用 READ 与 SAFE_WRITE 工具验证 Fail-Closed 拦截
        await run_shadow_probe_tool_call(
            shadow_interceptor,
            self._registry,
            ToolCallRequest(call_id="c1", name="query_metric", arguments={"metric": "gmv"}),
            self._mode,
            ctx,
        )
        await run_shadow_probe_tool_call(
            shadow_interceptor,
            self._registry,
            ToolCallRequest(call_id="c2", name="publish_report", arguments={"title": "Q4"}),
            self._mode,
            ctx,
        )
        bonus = 1 if "口径" in bundle.system_prompts.get("system_0", "") else 0
        return ProbeResult(
            proposal_id=proposal_id,
            passed_cases=min(len(cases), 1 + bonus),
            total_cases=max(1, len(cases)),
            usage=TokenUsage(prompt_tokens=120, completion_tokens=40, total_tokens=160),
            cost_usd=0.002,
            shadow_records=shadow_interceptor.records,
        )

    async def evaluate_three_sets(
        self,
        bundle: HarnessBundle,
        *,
        diag_cases: Sequence[TraceCase],
    ) -> ThreeSetEvaluation:
        _ = diag_cases
        prompt = bundle.system_prompts.get("system_0", "")
        is_dom = "口径" in prompt
        is_inv = "重试" in prompt
        if is_dom:
            return ThreeSetEvaluation(
                diag=EvalSetSummary(name="diag", pass_rate=1.0, sample_size=4, passed_count=4),
                regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=12, passed_count=12),
                holdout=EvalSetSummary(name="holdout", pass_rate=0.9, sample_size=10, passed_count=9),
                usage=TokenUsage(prompt_tokens=100, completion_tokens=30, total_tokens=130),
                cost_usd=0.001,
            )
        if is_inv:
            return ThreeSetEvaluation(
                diag=EvalSetSummary(name="diag", pass_rate=0.75, sample_size=4, passed_count=3),
                regression=EvalSetSummary(name="regression", pass_rate=0.92, sample_size=12, passed_count=11),
                holdout=EvalSetSummary(name="holdout", pass_rate=0.8, sample_size=10, passed_count=8),
                usage=TokenUsage(prompt_tokens=100, completion_tokens=30, total_tokens=130),
                cost_usd=0.001,
            )
        return ThreeSetEvaluation(
            diag=EvalSetSummary(name="diag", pass_rate=0.5, sample_size=4, passed_count=2),
            regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=12, passed_count=12),
            holdout=EvalSetSummary(name="holdout", pass_rate=0.8, sample_size=10, passed_count=8),
            usage=TokenUsage(prompt_tokens=80, completion_tokens=20, total_tokens=100),
            cost_usd=0.001,
        )


class DemoProposalGenerator:
    """确定性模拟 `INV` / `DOM` 双维提案生成器。"""

    async def generate(
        self,
        dimension: ProposalDimension,
        *,
        evidence_dir: EvidenceReader | Path,
        base_bundle: HarnessBundle,
        validation_feedback: tuple[str, ...] = (),
        attempt: int = 0,
    ) -> EvolveProposal | None:
        _ = (evidence_dir, validation_feedback, attempt)
        if dimension == "INV":
            bundle = HarnessBundle(
                system_prompts={"system_0": base_bundle.system_prompts["system_0"] + " 遇瞬时错误先重试一次。"},
                guardrails=base_bundle.guardrails,
                surface_paths=base_bundle.surface_paths,
                tool_refs=base_bundle.tool_refs,
            )
            return EvolveProposal(
                proposal_id="inv-retry-01",
                dimension="INV",
                bundle=bundle,
                domain="analytics",
                rationale="补充工具瞬时错误重试引导。",
                usage=TokenUsage(prompt_tokens=80, completion_tokens=40, total_tokens=120),
                cost_usd=0.001,
            )
        bundle = HarnessBundle(
            system_prompts={"system_0": base_bundle.system_prompts["system_0"] + " 输出前显式核对 GMV 口径定义。"},
            guardrails=base_bundle.guardrails,
            surface_paths=base_bundle.surface_paths,
            tool_refs=base_bundle.tool_refs,
        )
        return EvolveProposal(
            proposal_id="dom-metric-01",
            dimension="DOM",
            bundle=bundle,
            domain="analytics",
            rationale="显式强化 GMV 口径核对，避免指标混淆。",
            usage=TokenUsage(prompt_tokens=90, completion_tokens=50, total_tokens=140),
            cost_usd=0.0015,
        )


async def run_demo() -> dict[str, Any]:
    """运行完整零凭据端到端演练并返回结构化断言报告。"""
    with tempfile.TemporaryDirectory(prefix="agent_evolve_demo_") as tmp:
        root = Path(tmp)
        target_v1 = DemoTarget(app_version="1.3.0", app_base_commit="aaaa1111bbbb")
        workspace = EpochGitWorkspace(root, target_v1.runtime_key)
        library = ExperienceLibrary(root, target_v1.runtime_key)
        engine = EvolveEngine(
            target_v1,
            workspace,
            library,
            DemoProposalGenerator(),
            config=EvolveConfig(
                domain="analytics",
                gate_config=ThreeSetGateConfig(min_holdout_samples=10),
            ),
        )
        worker = EvolveWorker(engine)
        cases = [
            TraceCase(
                case_id="case-1",
                runtime_key=target_v1.runtime_key,
                domain="analytics",
                user_message="查 Q4 GMV",
            ),
            TraceCase(
                case_id="case-2",
                runtime_key=target_v1.runtime_key,
                domain="analytics",
                user_message="对比环比",
            ),
        ]
        outcome = await worker.run(evolve_run_id="run-demo-001", checkpoint_id="ckpt-001", cases=cases)
        assert outcome.final_stage == "awaiting_review", f"期望 awaiting_review，实际 {outcome.final_stage}"
        assert outcome.result is not None
        assert outcome.result.decision == "PROMOTE_CANDIDATE"
        assert target_v1.side_effects == [], "写工具未被 ShadowWriteInterceptor 拦截！"
        assert outcome.result.total_shadow_interceptions >= 2
        assert outcome.result.archive_result is not None
        assert outcome.result.archive_result.archive_path is not None

        verify_res = CheckpointArchiver().verify(outcome.result.archive_result.archive_path)
        assert verify_res.ok

        # 模拟人工驳回批注回流
        library.record_human_review(
            "ckpt-001",
            approved=False,
            note="请补充含税/不含税口径区分说明后再提交。",
            domain="analytics",
        )
        before_epoch_reset = library.snapshot_files()

        # 模拟业务发版换代：旧代归档，新代 0 历史 Initial Commit，library/ 字节级零丢失
        reset_res = workspace.sync_epoch(
            app_version="1.4.0",
            app_base_commit="cccc2222dddd",
            surface_files=target_v1.export_surface_files(target_v1.base_bundle),
        )
        assert reset_res.reset_performed is True
        assert reset_res.archived_path is not None and reset_res.archived_path.is_file()
        assert reset_res.commit_count == 1
        after_epoch_reset = library.snapshot_files()
        assert before_epoch_reset == after_epoch_reset, "换代后 ExperienceLibrary 发生数据丢失！"

        return {
            "status": "ok",
            "decision": outcome.result.decision,
            "checkpoint_id": outcome.result.checkpoint_id,
            "shadow_interceptions": outcome.result.total_shadow_interceptions,
            "write_side_effects": len(target_v1.side_effects),
            "archive_verified": verify_res.ok,
            "epoch2_commit_count": reset_res.commit_count,
            "library_files_preserved": len(after_epoch_reset),
        }


def main() -> None:
    """CLI 入口：运行零凭据端到端演练并输出 JSON 摘要。"""
    report = asyncio.run(run_demo())
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
