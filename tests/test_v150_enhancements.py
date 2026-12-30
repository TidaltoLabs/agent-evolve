"""v1.5.0 增强单元测试：G2 顶层 6 指标与 always_on prompt_chars、G4 三级槽位继承与 CI 计时倍率。"""

from __future__ import annotations

import json
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from tidaltolabs.agent_core import SurfaceSpec, ToolRiskLevel
from tidaltolabs.agent_core.checkpoint import HarnessBundle, ToolReplayFixture
from tidaltolabs.agent_eval import EvalSetSummary, ThreeSetGateConfig
from tidaltolabs.agent_llm import BudgetSnapshot, TokenUsage

from tidaltolabs.agent_evolve import (
    BaseOfflineEvolveTarget,
    EvolveConfig,
    EvolveEngine,
    EvolveProposal,
    EvolveResult,
    EvolveStageEvent,
    EvolveWorker,
    InMemoryEpochWorkspace,
    InMemoryEvolveStateStore,
    ProposalDimension,
    ProposalOutcome,
    StateStoreExperienceLibrary,
    StrongLlmSlotConfig,
    ThreeSetEvaluation,
    TraceCase,
    build_unified_eval_summary,
    compute_always_on_prompt_chars,
)
from tidaltolabs.agent_evolve._summary_helpers import build_archive_payloads


def _make_surface_spec(always_on_keys: tuple[str, ...] = ("system_0",)) -> SurfaceSpec:
    return SurfaceSpec(
        runtime_key="rt_v150",
        always_on_keys=always_on_keys,
        read_allowlist=("surface/**",),
        editable_surface=("surface/**",),
        max_risk_ceiling=ToolRiskLevel.READ,
    )


def _make_eval(
    diag_rate: float | None,
    reg_rate: float | None,
    hold_rate: float | None,
    *,
    tool_error_rate: float | None = None,
    avg_steps: float | None = None,
) -> ThreeSetEvaluation:
    def _summary(name: str, rate: float | None) -> EvalSetSummary:
        if rate is None:
            return EvalSetSummary(name=name, pass_rate=None, sample_size=0, passed_count=None)
        return EvalSetSummary(name=name, pass_rate=rate, sample_size=10, passed_count=int(rate * 10))

    return ThreeSetEvaluation(
        diag=_summary("diag", diag_rate),
        regression=_summary("regression", reg_rate),
        holdout=_summary("holdout", hold_rate),
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        cost_usd=0.001,
        tool_error_rate=tool_error_rate,
        avg_steps=avg_steps,
    )


# ---------------------------------------------------------------------------
# G2：compute_always_on_prompt_chars 与 6 项顶层汇总指标
# ---------------------------------------------------------------------------


def test_compute_always_on_prompt_chars_filtering_and_fallbacks() -> None:
    """优先累加 `surface_spec.always_on_keys`（去重），无 spec 或空键集时回落全量 `system_prompts`。"""
    bundle = HarnessBundle(
        system_prompts={
            "system_0": "abcde",  # 5
            "system_policy": "123",  # 3
            "skills/optional": "x" * 100,  # 非 always-on
        }
    )
    assert compute_always_on_prompt_chars(bundle, _make_surface_spec(("system_0", "system_policy"))) == 8
    # 重复 key 不双计，缺失 key 计 0
    assert compute_always_on_prompt_chars(bundle, _make_surface_spec(("system_0", "system_0", "missing"))) == 5
    # always_on_keys 为空时回落全量
    assert compute_always_on_prompt_chars(bundle, _make_surface_spec(())) == 108
    # 无 surface_spec 时回落全量
    assert compute_always_on_prompt_chars(bundle, None) == 108
    # 空 prompts
    assert compute_always_on_prompt_chars(HarnessBundle(), _make_surface_spec(("system_0",))) == 0


def test_build_unified_eval_summary_and_archive_payloads_preserve_none() -> None:
    """未评集合的得分必须严格保持为 `None`（绝不写 `0`），且 6 个顶层键完整写入。"""
    ungraded_eval = _make_eval(None, 0.8, None, tool_error_rate=0.125, avg_steps=3.25)
    result = EvolveResult(
        decision="KEEP_BASE",
        runtime_key="rt_v150",
        epoch_id="ep-1",
        dataset_sha256="a" * 64,
        selected_proposal_id=None,
        checkpoint_id=None,
        outcomes=(),
        baseline_eval=ungraded_eval,
        selected_eval=ungraded_eval,
        budget_snapshot=BudgetSnapshot(),
        selected_bundle=None,
    )
    summary = build_unified_eval_summary(result)
    assert summary["diag_score"] is None
    assert summary["regression_score"] == 0.8
    assert summary["holdout_score"] is None
    assert summary["tool_error_rate"] == 0.125
    assert summary["avg_steps"] == 3.25
    assert summary["prompt_chars"] is None

    # 显式传入 prompt_chars 优先级最高
    summary_with_chars = build_unified_eval_summary(result, prompt_chars=42)
    assert summary_with_chars["prompt_chars"] == 42

    # 未传入 prompt_chars 但存在 selected_bundle 时回落 compute_always_on_prompt_chars(selected_bundle)
    result_with_bundle = EvolveResult(
        decision="KEEP_BASE",
        runtime_key="rt_v150",
        epoch_id="ep-1",
        dataset_sha256="a" * 64,
        selected_proposal_id=None,
        checkpoint_id=None,
        outcomes=(),
        baseline_eval=ungraded_eval,
        selected_eval=ungraded_eval,
        budget_snapshot=BudgetSnapshot(),
        selected_bundle=HarnessBundle(system_prompts={"system_0": "hello", "extra": "world"}),
    )
    assert build_unified_eval_summary(result_with_bundle)["prompt_chars"] == 10
    # 显式传入 surface_spec 时与 worker.py 常驻口径完全一致
    assert (
        build_unified_eval_summary(
            result_with_bundle,
            surface_spec=_make_surface_spec(("system_0",)),
        )["prompt_chars"]
        == 5
    )

    # build_archive_payloads 同样写入 6 个顶层键并严格保留 None
    from tidaltolabs.agent_eval import ThreeSetGateVerdict

    verdict = ThreeSetGateVerdict(
        passed=True,
        status="accepted",
        checks={},
        deltas={"diag": None, "regression": 0.0, "holdout": None},
        reasons=(),
        overfit_suspected=False,
    )
    outcome = ProposalOutcome(
        proposal_id="p1",
        dimension="INV",
        status="accepted",
        evaluation=ungraded_eval,
        gate_verdict=verdict,
    )
    report, _ = build_archive_payloads(
        checkpoint_id="ckpt-1",
        runtime_key="rt_v150",
        epoch_id="ep-1",
        dimension="INV",
        proposal_id="p1",
        rationale="test",
        outcome=outcome,
        outcomes=(outcome,),
        baseline_eval=ungraded_eval,
        selected_eval=ungraded_eval,
        best_candidate_eval=ungraded_eval,
        budget_snapshot=BudgetSnapshot(),
        prompt_chars=17,
    )
    assert report["diag_score"] is None
    assert report["regression_score"] == 0.8
    assert report["holdout_score"] is None
    assert report["tool_error_rate"] == 0.125
    assert report["avg_steps"] == 3.25
    assert report["prompt_chars"] == 17


async def test_engine_and_worker_emit_always_on_prompt_chars_and_six_metrics(tmp_path: Path) -> None:
    """`eval_report.json`、`eval_summary` 与阶段事件按 `always_on_keys` 对齐 6 项顶层键。"""
    base_bundle = HarnessBundle(
        system_prompts={
            "system_0": "base_sys",  # 8
            "skills/extra": "E" * 200,
        },
        tool_refs=("read_kpi",),
    )
    cand_bundle = HarnessBundle(
        system_prompts={
            "system_0": "improved_sys_prompt",  # 19
            "skills/extra": "E" * 500,
        },
        tool_refs=("read_kpi",),
    )
    base_eval = _make_eval(0.5, 0.8, 0.5, tool_error_rate=0.2, avg_steps=4.0)
    cand_eval = _make_eval(0.9, 0.9, 0.8, tool_error_rate=0.05, avg_steps=2.25)

    def _eval_fn(bundle: HarnessBundle, cases: Sequence[TraceCase]) -> ThreeSetEvaluation:
        _ = cases
        return cand_eval if bundle.system_prompts.get("system_0") == "improved_sys_prompt" else base_eval

    target = BaseOfflineEvolveTarget(
        runtime_key="rt_v150",
        app_version="1.5.0",
        app_base_commit="deadbeef",
        surface_spec=_make_surface_spec(("system_0",)),
        base_bundle=base_bundle,
        tool_names=("read_kpi",),
        fixture=ToolReplayFixture(entries=()),
        evaluate_fn=_eval_fn,
    )

    class _WinGen:
        async def generate(
            self,
            dimension: ProposalDimension,
            *,
            evidence_dir: Any,
            base_bundle: HarnessBundle,
            validation_feedback: tuple[str, ...] = (),
            attempt: int = 0,
        ) -> EvolveProposal | None:
            _ = (evidence_dir, base_bundle, validation_feedback, attempt)
            if dimension != "INV":
                return None
            return EvolveProposal(
                proposal_id="inv-win",
                dimension="INV",
                bundle=cand_bundle,
                rationale="精简常驻提示词验证",
            )

    ws = InMemoryEpochWorkspace("rt_v150")
    lib = StateStoreExperienceLibrary(InMemoryEvolveStateStore(), "rt_v150")
    engine = EvolveEngine(
        target,
        ws,
        lib,
        _WinGen(),
        config=EvolveConfig(
            archive_dir=tmp_path / "archives",
            gate_config=ThreeSetGateConfig(min_holdout_samples=10),
        ),
    )
    events: list[EvolveStageEvent] = []
    worker = EvolveWorker(engine, reporter=lambda e: events.append(e))
    out = await worker.run(
        evolve_run_id="run-v150",
        checkpoint_id="ckpt-v150",
        cases=(TraceCase(case_id="c1", runtime_key="rt_v150", user_message="q"),),
    )
    assert out.final_stage == "awaiting_review"
    assert events[0].prompt_chars == len("base_sys")
    final_ev = events[-1]
    assert final_ev.prompt_chars == len("improved_sys_prompt")
    assert final_ev.eval_summary is not None
    expected_six: Mapping[str, Any] = {
        "diag_score": 0.9,
        "regression_score": 0.9,
        "holdout_score": 0.8,
        "tool_error_rate": 0.05,
        "avg_steps": 2.25,
        "prompt_chars": len("improved_sys_prompt"),
    }
    for key, val in expected_six.items():
        assert final_ev.eval_summary[key] == val

    assert out.result is not None and out.result.archive_result is not None
    assert out.result.archive_result.archive_path is not None
    with tarfile.open(out.result.archive_result.archive_path, "r:gz") as tf:
        eval_report = json.loads(tf.extractfile("eval_report.json").read().decode("utf-8"))  # type: ignore[union-attr]
    for key, val in expected_six.items():
        assert eval_report[key] == val

    # KEEP_BASE 终态同样包含 6 项顶层键且按 base_bundle always_on_keys 统计
    class _NoopGen:
        async def generate(self, *args: Any, **kwargs: Any) -> EvolveProposal | None:
            return None

    keep_events: list[EvolveStageEvent] = []
    keep_engine = EvolveEngine(target, InMemoryEpochWorkspace("rt_v150"), lib, _NoopGen())
    keep_out = await EvolveWorker(keep_engine, reporter=lambda e: keep_events.append(e)).run(
        evolve_run_id="run-v150-keep",
        checkpoint_id="ckpt-v150-keep",
        cases=(TraceCase(case_id="c1", runtime_key="rt_v150", user_message="q"),),
    )
    assert keep_out.final_stage == "rejected"
    assert keep_events[-1].prompt_chars == len("base_sys")
    assert keep_events[-1].eval_summary is not None
    assert keep_events[-1].eval_summary["diag_score"] == 0.5
    assert keep_events[-1].eval_summary["regression_score"] == 0.8
    assert keep_events[-1].eval_summary["holdout_score"] == 0.5
    assert keep_events[-1].eval_summary["tool_error_rate"] == 0.2
    assert keep_events[-1].eval_summary["avg_steps"] == 4.0
    assert keep_events[-1].eval_summary["prompt_chars"] == len("base_sys")


# ---------------------------------------------------------------------------
# G4：StrongLlmSlotConfig.for_role(role) 3 级槽位继承
# ---------------------------------------------------------------------------


def test_strong_slot_for_role_three_level_inheritance() -> None:
    """`override -> role_max -> self` 三级继承 `max_tokens`/`temperature`/`top_p`，且不突变原对象。"""
    diag_override = StrongLlmSlotConfig(
        base_url="https://diag.internal",
        model="diag-model",
        api_key="diag-key",
        reasoning_effort="high",
    )
    prop_override = StrongLlmSlotConfig(
        base_url="https://prop.internal",
        model="prop-model",
        temperature=0.0,  # 显式 0.0 不得被误判为空而回落
        top_p=0.5,
    )
    judge_override = StrongLlmSlotConfig(
        base_url="https://judge.internal",
        model="judge-model",
        max_tokens=512,
    )
    parent = StrongLlmSlotConfig(
        base_url="https://parent.internal",
        model="parent-model",
        max_tokens=2048,
        temperature=0.35,
        top_p=0.85,
        diagnoser_max_tokens=4096,
        diagnoser_override=diag_override,
        proposer_override=prop_override,
        judge_max_tokens=1024,
        judge_override=judge_override,
    )

    # diagnoser：override 全空 -> max_tokens 取 role_max=4096，temperature/top_p 继承父级
    eff_diag = parent.for_role("diagnoser")
    assert eff_diag.model == "diag-model"
    assert eff_diag.api_key == "diag-key"
    assert eff_diag.reasoning_effort == "high"
    assert eff_diag.max_tokens == 4096
    assert eff_diag.temperature == pytest.approx(0.35)
    assert eff_diag.top_p == pytest.approx(0.85)

    # proposer：override 无 max_tokens 且无 role_max -> 继承父级 2048；temperature=0.0 / top_p=0.5 显式覆盖
    eff_prop = parent.for_role("proposer")
    assert eff_prop.model == "prop-model"
    assert eff_prop.max_tokens == 2048
    assert eff_prop.temperature == 0.0
    assert eff_prop.top_p == pytest.approx(0.5)

    # judge：override.max_tokens=512 覆盖 role_max=1024 与父级 2048；temperature/top_p 继承父级
    eff_judge = parent.for_role("judge")
    assert eff_judge.model == "judge-model"
    assert eff_judge.max_tokens == 512
    assert eff_judge.temperature == pytest.approx(0.35)
    assert eff_judge.top_p == pytest.approx(0.85)

    # 原 override 对象未被突变
    assert diag_override.max_tokens is None
    assert diag_override.temperature is None
    assert diag_override.top_p is None
    assert prop_override.max_tokens is None
    assert judge_override.temperature is None
    assert judge_override.top_p is None


async def test_r14_p1_05_empty_and_zero_step_metrics_are_none() -> None:
    """R14-PY-P1-05：空样本/无有效步数严格返回 `None`；有步数且零错误仍返回 `0.0`。"""
    from tidaltolabs.agent_evolve import (
        EvolveLlmRouter,
        OfflineReplayProbeRunner,
        OfflineThreeSetEvaluator,
        OpenAiCompatResponse,
    )

    # 1. dataclass 默认值严格为 None
    empty_eval = ThreeSetEvaluation(
        diag=EvalSetSummary(name="diag", pass_rate=None, sample_size=0, passed_count=None),
        regression=EvalSetSummary(name="regression", pass_rate=None, sample_size=0, passed_count=None),
        holdout=EvalSetSummary(name="holdout", pass_rate=None, sample_size=0, passed_count=None),
    )
    assert empty_eval.tool_error_rate is None
    assert empty_eval.avg_steps is None

    # 2. OfflineThreeSetEvaluator：空样本 / 0 步样本 -> None；有步数零错误 -> 0.0
    class _OkJudge:
        async def complete(self, *args: Any, **kwargs: Any) -> OpenAiCompatResponse:
            _ = (args, kwargs)
            return OpenAiCompatResponse(
                content=json.dumps({"results": [{"case_id": "c1", "passed": True, "reason": "ok"}]}),
                usage=TokenUsage(),
            )

    evaluator = OfflineThreeSetEvaluator(
        llm_router=EvolveLlmRouter(clients={"judge": _OkJudge()}),
        reply_generator=lambda b, c: ("ok", "stop"),
    )
    res_empty = await evaluator.evaluate_three_sets(HarnessBundle(), diag_cases=())
    assert res_empty.tool_error_rate is None
    assert res_empty.avg_steps is None

    zero_step_case = TraceCase(case_id="c1", runtime_key="rt_v150", user_message="q")
    res_zero_step = await evaluator.evaluate_three_sets(HarnessBundle(), diag_cases=(zero_step_case,))
    assert res_zero_step.tool_error_rate is None
    assert res_zero_step.avg_steps is None

    with_steps_case = TraceCase(
        case_id="c1",
        runtime_key="rt_v150",
        user_message="q",
        step_count=4,
        tool_error_count=0,
    )
    res_zero_err = await evaluator.evaluate_three_sets(HarnessBundle(), diag_cases=(with_steps_case,))
    assert res_zero_err.tool_error_rate == 0.0
    assert res_zero_err.avg_steps == 4.0

    # 3. OfflineReplayProbeRunner：空样本 / 无计划工具调用 -> avg_steps is None
    runner = OfflineReplayProbeRunner(tool_names=("read_kpi",), fixture=ToolReplayFixture(entries=()))
    p_empty = await runner.run_probe(HarnessBundle(), (), proposal_id="p0")
    assert p_empty.avg_steps is None
    p_no_calls = await runner.run_probe(HarnessBundle(), (zero_step_case,), proposal_id="p1")
    assert p_no_calls.avg_steps is None
    p_with_calls = await runner.run_probe(
        HarnessBundle(),
        (TraceCase(case_id="c1", runtime_key="rt_v150", trajectory=({"tool_name": "read_kpi"},)),),
        proposal_id="p2",
    )
    assert p_with_calls.avg_steps == 1.0
