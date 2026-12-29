"""EvolveEngine 与 EvolveWorker 综合单元测试。"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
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
    ToolRecordReplayInterceptor,
    ToolReplayEntry,
    ToolReplayFixture,
)
from tidaltolabs.agent_eval import EvalSetSummary, ThreeSetGateConfig
from tidaltolabs.agent_llm import TokenUsage

from tidaltolabs.agent_evolve import (
    EpochGitWorkspace,
    EvolveConfig,
    EvolveEngine,
    EvolveProposal,
    EvolveStageEvent,
    EvolveWorker,
    ExperienceLibrary,
    ProbeResult,
    ProposalDimension,
    RestStageReporter,
    ThreeSetEvaluation,
    ToolContractSummary,
    TraceCase,
    run_shadow_probe_tool_call,
)


class _StubTarget:
    def __init__(self, *, score_fn: Any = None) -> None:
        self.runtime_key = "rt_engine"
        self.app_version = "1.3.0"
        self.app_base_commit = "deadbeef1234"
        self._score_fn = score_fn
        self.write_executed = False
        self.tool_registry = ToolRegistry()

        async def _r(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
            _ = (args, ctx)
            return ToolResult(ok=True, text="ok")

        async def _w(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
            _ = (args, ctx)
            self.write_executed = True
            return ToolResult(ok=True, text="danger")

        self.tool_registry.register(
            ToolSpec(
                name="read_kpi",
                description="读 KPI",
                parameters_schema={"type": "object"},
                handler=_r,
                risk_level=ToolRiskLevel.READ,
            )
        )
        self.tool_registry.register(
            ToolSpec(
                name="delete_kpi",
                description="删 KPI",
                parameters_schema={"type": "object"},
                handler=_w,
                risk_level=ToolRiskLevel.APPROVAL_REQUIRED,
            )
        )
        self.mode_spec = ModeSpec(name="default", system_prompt="base")
        self.surface_spec = SurfaceSpec(
            runtime_key=self.runtime_key,
            always_on_keys=("system_0",),
            read_allowlist=("surface/**",),
            editable_surface=("surface/**",),
            max_risk_ceiling=ToolRiskLevel.READ,
            leak_globs=("secrets/**",),
        )
        self.base_bundle = HarnessBundle(
            system_prompts={"system_0": "base prompt read_kpi"},
            surface_paths=("surface/prompt.md",),
            tool_refs=("read_kpi",),
        )

    def list_tool_contracts(self) -> tuple[ToolContractSummary, ...]:
        return tuple(ToolContractSummary.from_tool_spec(s) for s in self.tool_registry.list_all_specs())

    def export_surface_files(self, bundle: HarnessBundle) -> Mapping[str, str]:
        return {
            "surface/prompt.md": bundle.system_prompts.get("system_0", "") + "\n",
            "secrets/leak.txt": "should-be-filtered",
        }

    async def run_probe(
        self,
        bundle: HarnessBundle,
        cases: Sequence[TraceCase],
        *,
        proposal_id: str,
        shadow_interceptor: ShadowWriteInterceptor,
    ) -> ProbeResult:
        _ = (bundle, cases)
        ctx = AgentContext(
            user_id="u",
            username="u",
            mode="default",
            principal=None,
            conversation_uid="c",
            run_id=proposal_id,
            llm=None,
        )
        await run_shadow_probe_tool_call(
            shadow_interceptor,
            self.tool_registry,
            ToolCallRequest(call_id="w1", name="delete_kpi", arguments={"id": 1}),
            self.mode_spec,
            ctx,
        )
        return ProbeResult(
            proposal_id=proposal_id,
            passed_cases=1,
            total_cases=1,
            usage=TokenUsage(total_tokens=100),
            cost_usd=0.01,
            shadow_records=shadow_interceptor.records,
        )

    async def evaluate_three_sets(
        self,
        bundle: HarnessBundle,
        *,
        diag_cases: Sequence[TraceCase],
    ) -> ThreeSetEvaluation:
        _ = diag_cases
        if self._score_fn is not None:
            return self._score_fn(bundle)  # type: ignore[no-any-return]
        return ThreeSetEvaluation(
            diag=EvalSetSummary(name="diag", pass_rate=0.5, sample_size=4, passed_count=2),
            regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=10, passed_count=10),
            holdout=EvalSetSummary(name="holdout", pass_rate=0.8, sample_size=10, passed_count=8),
            usage=TokenUsage(total_tokens=50),
            cost_usd=0.005,
        )


class _RetryThenPassGenerator:
    """模拟首次 SurfaceValidator 失败（含死引用工具），带错误重试一次后修正通过。"""

    def __init__(self) -> None:
        self.feedbacks: list[tuple[str, ...]] = []

    async def generate(
        self,
        dimension: ProposalDimension,
        *,
        evidence_dir: Path,
        base_bundle: HarnessBundle,
        validation_feedback: tuple[str, ...] = (),
        attempt: int = 0,
    ) -> EvolveProposal | None:
        assert (evidence_dir / "surface" / "prompt.md").is_file()
        assert not (evidence_dir / "secrets" / "leak.txt").exists()
        if dimension == "INV":
            # 模拟零产出编辑（与基线完全相同）
            return EvolveProposal(
                proposal_id="inv-noop",
                dimension="INV",
                bundle=base_bundle,
                claims_edit=True,
                usage=TokenUsage(total_tokens=20),
                cost_usd=0.001,
            )
        if attempt == 0:
            bad = HarnessBundle(
                system_prompts={"system_0": "good prompt"},
                surface_paths=("surface/prompt.md",),
                tool_refs=("missing_tool",),
            )
            return EvolveProposal(
                proposal_id="dom-retry",
                dimension="DOM",
                bundle=bad,
                usage=TokenUsage(total_tokens=20),
                cost_usd=0.001,
            )
        self.feedbacks.append(validation_feedback)
        fixed = HarnessBundle(
            system_prompts={"system_0": "improved prompt read_kpi"},
            surface_paths=("surface/prompt.md",),
            tool_refs=("read_kpi",),
        )
        return EvolveProposal(
            proposal_id="dom-retry-fixed",
            dimension="DOM",
            bundle=fixed,
            rationale="修复悬空工具引用并强化 KPI 说明",
            usage=TokenUsage(total_tokens=30),
            cost_usd=0.002,
        )


async def test_engine_retry_noop_shadow_and_promote(tmp_path: Path) -> None:
    """引擎应识别零产出 UNSAFE、验证失败带反馈重试一次、拦截写工具并成功晋升打包。"""

    def score_fn(bundle: HarnessBundle) -> ThreeSetEvaluation:
        if "improved" in bundle.system_prompts["system_0"]:
            return ThreeSetEvaluation(
                diag=EvalSetSummary(name="diag", pass_rate=1.0, sample_size=4, passed_count=4),
                regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=10, passed_count=10),
                holdout=EvalSetSummary(name="holdout", pass_rate=0.9, sample_size=10, passed_count=9),
                usage=TokenUsage(total_tokens=40),
                cost_usd=0.002,
            )
        return ThreeSetEvaluation(
            diag=EvalSetSummary(name="diag", pass_rate=0.5, sample_size=4, passed_count=2),
            regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=10, passed_count=10),
            holdout=EvalSetSummary(name="holdout", pass_rate=0.8, sample_size=10, passed_count=8),
            usage=TokenUsage(total_tokens=40),
            cost_usd=0.002,
        )

    target = _StubTarget(score_fn=score_fn)
    ws = EpochGitWorkspace(tmp_path, target.runtime_key)
    lib = ExperienceLibrary(tmp_path, target.runtime_key)
    gen = _RetryThenPassGenerator()
    engine = EvolveEngine(
        target,
        ws,
        lib,
        gen,
        config=EvolveConfig(gate_config=ThreeSetGateConfig(min_holdout_samples=10)),
    )
    cases = [TraceCase(case_id="c1", runtime_key=target.runtime_key, user_message="kpi")]
    result = await engine.run_round(cases, checkpoint_id="ckpt-promote-1")

    assert result.decision == "PROMOTE_CANDIDATE"
    assert result.selected_proposal_id == "dom-retry-fixed"
    assert target.write_executed is False
    assert result.total_shadow_interceptions == 1
    assert result.archive_result is not None and result.archive_result.archive_path.is_file()
    assert result.commit_result is not None and result.commit_result.tag_name == "ckpt/ckpt-promote-1"
    assert len(gen.feedbacks) == 1
    assert any("DANGLING_TOOL_REF" in err for err in gen.feedbacks[0])

    by_dim = {o.dimension: o for o in result.outcomes}
    assert by_dim["INV"].status == "unsafe_noop"
    assert by_dim["DOM"].status == "accepted"
    assert by_dim["DOM"].retried_validation is True


async def test_engine_keep_base_and_worker_budget_exceeded(tmp_path: Path) -> None:
    """无候选达标时 KEEP_BASE 合法返回；预算超限时 Worker 必须标记 budget_exceeded。"""

    class _NoGainGen:
        async def generate(
            self,
            dimension: ProposalDimension,
            *,
            evidence_dir: Path,
            base_bundle: HarnessBundle,
            validation_feedback: tuple[str, ...] = (),
            attempt: int = 0,
        ) -> EvolveProposal | None:
            _ = (dimension, evidence_dir, base_bundle, validation_feedback, attempt)
            return None

    target = _StubTarget()
    ws = EpochGitWorkspace(tmp_path, target.runtime_key)
    lib = ExperienceLibrary(tmp_path, target.runtime_key)
    engine = EvolveEngine(target, ws, lib, _NoGainGen())
    events: list[EvolveStageEvent] = []
    worker = EvolveWorker(engine, reporter=lambda e: events.append(e))
    cases = [TraceCase(case_id="c1", runtime_key=target.runtime_key)]

    keep_out = await worker.run(evolve_run_id="r-keep", checkpoint_id="ckpt-keep", cases=cases)
    assert keep_out.final_stage == "rejected"
    assert keep_out.result is not None and keep_out.result.decision == "KEEP_BASE"
    assert events[-1].stage == "rejected"

    # 超低预算触发熔断
    low_budget_engine = EvolveEngine(
        target,
        ws,
        lib,
        _NoGainGen(),
        config=EvolveConfig(max_tokens=10),
    )
    reported: list[dict[str, Any]] = []

    def _rest_handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("Authorization") == "Bearer tok"
        import json

        reported.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(
        base_url="https://internal.test",
        transport=httpx.MockTransport(_rest_handler),
    ) as client:
        reporter = RestStageReporter(base_url="https://internal.test", auth_token="tok", client=client)
        budget_worker = EvolveWorker(low_budget_engine, reporter=reporter)
        budget_out = await budget_worker.run(evolve_run_id="r-budget", checkpoint_id="ckpt-b", cases=cases)

    assert budget_out.final_stage == "budget_exceeded"
    assert budget_out.budget_exceeded is True
    assert reported[-1]["stage"] == "budget_exceeded"
    assert reported[-1]["timestamp"] == reported[-1]["event_timestamp"]


async def test_rest_stage_reporter_enforces_max_response_bytes() -> None:
    """RestStageReporter 流式响应超出 max_response_bytes 时必须中止并抛 ValueError。"""
    async with httpx.AsyncClient(
        base_url="https://internal.test",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b"x" * 128)),
    ) as client:
        reporter = RestStageReporter(
            base_url="https://internal.test",
            auth_token="tok",
            max_response_bytes=32,
            client=client,
        )
        with pytest.raises(ValueError, match="max_response_bytes"):
            await reporter(
                EvolveStageEvent(
                    evolve_run_id="r-big",
                    runtime_key="rt_engine",
                    stage="collecting",
                )
            )


async def test_engine_and_worker_block_checkpoint_id_traversal(tmp_path: Path) -> None:
    """`checkpoint_id='../../persistent/demo_rt'` 必须在入口拦截，绝不得误删 `persistent/`。"""

    class _NoGen:
        async def generate(
            self,
            dimension: ProposalDimension,
            *,
            evidence_dir: Path,
            base_bundle: HarnessBundle,
            validation_feedback: tuple[str, ...] = (),
            attempt: int = 0,
        ) -> EvolveProposal | None:
            _ = (dimension, evidence_dir, base_bundle, validation_feedback, attempt)
            return None

    target = _StubTarget()
    ws = EpochGitWorkspace(tmp_path, target.runtime_key)
    lib = ExperienceLibrary(tmp_path, target.runtime_key)
    sentinel_dir = tmp_path / "persistent" / "demo_rt"
    sentinel_dir.mkdir(parents=True)
    sentinel_file = sentinel_dir / "precious.md"
    sentinel_file.write_text("keep-me", encoding="utf-8")

    engine = EvolveEngine(target, ws, lib, _NoGen())
    worker = EvolveWorker(engine)
    cases = [TraceCase(case_id="c1", runtime_key=target.runtime_key)]

    for bad_id in ("../../persistent/demo_rt", "ckpt:v1", "ckpt.lock", "ckpt."):
        with pytest.raises(ValueError, match="checkpoint_id"):
            await engine.run_round(cases, checkpoint_id=bad_id)
        with pytest.raises(ValueError, match="checkpoint_id"):
            await worker.run(evolve_run_id="r-bad", checkpoint_id=bad_id, cases=cases)

    assert sentinel_file.read_text(encoding="utf-8") == "keep-me"

    # 软链 evidence_dir 指向 persistent 必须被拒绝
    sym_ev = tmp_path / "ev_link"
    os.symlink(sentinel_dir, sym_ev)
    with pytest.raises(ValueError, match="符号链接|persistent"):
        engine.build_evidence_tree(sym_ev, cases=cases, bundle=target.base_bundle)
    assert sentinel_file.read_text(encoding="utf-8") == "keep-me"


def test_rest_stage_reporter_ssrf_and_worker_cli(tmp_path: Path) -> None:
    """RestStageReporter 必须阻断 SSRF 与明文 http；worker 模块支持 `--help` 与 `--check-config`。"""
    with pytest.raises(ValueError):
        RestStageReporter(base_url="http://internal.svc", auth_token="secret-tok")
    with pytest.raises(ValueError):
        RestStageReporter(base_url="https://169.254.169.254", auth_token="secret-tok")
    with pytest.raises(ValueError):
        RestStageReporter(
            base_url="https://internal.svc",
            auth_token="secret-tok",
            endpoint_path="https://attacker.example/steal",
        )
    reporter = RestStageReporter(base_url="https://internal.svc", auth_token="secret-tok")
    assert "secret-tok" not in repr(reporter)
    with pytest.raises(ValueError, match="max_response_bytes"):
        RestStageReporter(base_url="https://internal.svc", auth_token="secret-tok", max_response_bytes=0)

    help_proc = subprocess.run(
        [sys.executable, "-m", "tidaltolabs.agent_evolve.worker", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--check-config" in help_proc.stdout

    ok_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tidaltolabs.agent_evolve.worker",
            "--runtime-key",
            "demo_rt",
            "--workspace-root",
            str(tmp_path / "ws"),
            "--trace-api-url",
            "https://internal.svc",
            "--report-api-url",
            "https://internal.svc",
            "--check-config",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr

    bad_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tidaltolabs.agent_evolve.worker",
            "--runtime-key",
            "demo_rt",
            "--workspace-root",
            str(tmp_path / "ws"),
            "--trace-api-url",
            "http://internal.svc",
            "--check-config",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 2

    # 直接调用 main() 覆盖进程内路径（含无 --check-config 与非法参数）
    from tidaltolabs.agent_evolve.worker import main as worker_main

    assert (
        worker_main(
            [
                "--runtime-key",
                "demo_rt",
                "--workspace-root",
                str(tmp_path / "ws"),
                "--trace-api-url",
                "https://internal.svc",
                "--report-api-url",
                "https://internal.svc",
                "--checkpoint-id",
                "ckpt-1",
                "--check-config",
            ]
        )
        == 0
    )
    assert worker_main(["--runtime-key", "demo_rt", "--workspace-root", str(tmp_path / "ws")]) == 1
    assert (
        worker_main(
            [
                "--runtime-key",
                "demo_rt",
                "--workspace-root",
                str(tmp_path / "ws"),
                "--checkpoint-id",
                "../x",
            ]
        )
        == 2
    )


async def test_engine_passes_deny_policy_and_replay_interceptor(tmp_path: Path) -> None:
    """EvolveConfig 应透传 deny_tools/deny_predicate 并挂载 ToolRecordReplayInterceptor 到 Probe。"""
    captured_replay: list[ToolRecordReplayInterceptor | None] = []
    probe_results: list[tuple[bool, bool]] = []

    class _ReplayAwareTarget(_StubTarget):
        async def run_probe(
            self,
            bundle: HarnessBundle,
            cases: Sequence[TraceCase],
            *,
            proposal_id: str,
            shadow_interceptor: ShadowWriteInterceptor,
            replay_interceptor: ToolRecordReplayInterceptor | None = None,
        ) -> ProbeResult:
            _ = (bundle, cases)
            captured_replay.append(replay_interceptor)
            ctx = AgentContext(
                user_id="u",
                username="u",
                mode="default",
                principal=None,
                conversation_uid="c",
                run_id=proposal_id,
                llm=None,
            )
            r_hit = await run_shadow_probe_tool_call(
                shadow_interceptor,
                self.tool_registry,
                ToolCallRequest(call_id="r1", name="read_kpi", arguments={"k": "gmv"}),
                self.mode_spec,
                ctx,
                replay_interceptor=replay_interceptor,
            )
            r_pred = await run_shadow_probe_tool_call(
                shadow_interceptor,
                self.tool_registry,
                ToolCallRequest(call_id="r2", name="read_kpi", arguments={"k": "secret"}),
                self.mode_spec,
                ctx,
                replay_interceptor=replay_interceptor,
            )
            probe_results.append((bool(r_hit.summary.get("replayed")), bool(r_pred.summary.get("shadow_intercepted"))))
            return ProbeResult(
                proposal_id=proposal_id,
                passed_cases=1,
                total_cases=1,
                shadow_records=shadow_interceptor.records,
            )

    class _OneDomGen:
        async def generate(
            self,
            dimension: ProposalDimension,
            *,
            evidence_dir: Path,
            base_bundle: HarnessBundle,
            validation_feedback: tuple[str, ...] = (),
            attempt: int = 0,
        ) -> EvolveProposal | None:
            _ = (evidence_dir, base_bundle, validation_feedback, attempt)
            if dimension != "DOM":
                return None
            return EvolveProposal(
                proposal_id="dom-replay",
                dimension="DOM",
                bundle=HarnessBundle(
                    system_prompts={"system_0": "replay prompt read_kpi"},
                    surface_paths=("surface/prompt.md",),
                    tool_refs=("read_kpi",),
                ),
            )

    fixture = ToolReplayFixture.from_entries(
        [
            ToolReplayEntry(
                tool_name="read_kpi",
                args_digest=ToolReplayFixture.canonical_args_digest("read_kpi", {"k": "gmv"}),
                result_text="100",
                ok=True,
            )
        ]
    )
    target = _ReplayAwareTarget()
    ws = EpochGitWorkspace(tmp_path, target.runtime_key)
    lib = ExperienceLibrary(tmp_path, target.runtime_key)
    engine = EvolveEngine(
        target,
        ws,
        lib,
        _OneDomGen(),
        config=EvolveConfig(
            deny_tools=("delete_kpi",),
            deny_predicate=lambda call, _spec, _ctx: "secret_arg" if call.arguments.get("k") == "secret" else None,
            replay_fixture=fixture,
            replay_on_miss="fail_closed",
        ),
    )
    await engine.run_round([TraceCase(case_id="c1", runtime_key=target.runtime_key)], checkpoint_id="ckpt-rep")
    assert len(captured_replay) == 1 and captured_replay[0] is not None
    assert captured_replay[0].hits == 1
    assert probe_results == [(True, True)]
