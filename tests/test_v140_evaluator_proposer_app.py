"""v1.4.0 离线评估器、手术式提案生成器与通用 Worker App/CLI 退出码单元测试。"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from tidaltolabs.agent_core import SurfaceSpec, ToolRiskLevel
from tidaltolabs.agent_core.checkpoint import HarnessBundle, ToolReplayFixture
from tidaltolabs.agent_eval import EvalSetSummary
from tidaltolabs.agent_llm import BudgetExceededError, TokenUsage

from tidaltolabs.agent_evolve import (
    EXIT_BUDGET_EXCEEDED,
    EXIT_CONFIG_OR_ENV_ERROR,
    EXIT_OK,
    EXIT_RUN_FAILED,
    EXIT_STATE_CONFLICT,
    BaseOfflineEvolveTarget,
    EvidenceReader,
    EvidenceSnapshot,
    EvolveEnvSettings,
    EvolveLlmRouter,
    EvolveProposal,
    EvolveStateConflictError,
    EvolveWorkerApp,
    HostControlPlanePorts,
    HostStoragePorts,
    InMemoryArchiveStore,
    InMemoryEpochWorkspace,
    InMemoryEvolveStateStore,
    LlmSurgicalProposalGenerator,
    OfflineThreeSetEvaluator,
    OpenAiCompatResponse,
    ProposalDimension,
    StateStoreEpochState,
    StateStoreExperienceLibrary,
    StateStoreTraceCursorStore,
    StateStoreTracePoolStore,
    ThreeSetEvaluation,
    ThreeSetSplitResult,
    TraceCase,
    build_neutral_case_context,
    run_evolve_worker_cli,
)


async def test_evaluator_hard_rules_neutral_prompt_and_ungraded_policy() -> None:
    """验证 3 条硬规则短路跳过 Judge、中性上下文禁元词、批量 Judge 与 None != 0。"""
    judge_calls: list[list[Mapping[str, Any]]] = []
    mode = {"behavior": "ok"}

    class _FakeJudgeClient:
        async def complete(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> OpenAiCompatResponse:
            _ = kwargs
            judge_calls.append(list(messages))
            if mode["behavior"] == "error":
                raise RuntimeError("judge down")
            return OpenAiCompatResponse(
                content=json.dumps(
                    {
                        "results": [
                            {"case_id": "c-pass", "passed": True, "reason": "准确且含 golden_answer 需清洗"}
                        ]
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=30, completion_tokens=10, total_tokens=40),
            )

    router = EvolveLlmRouter(clients={"judge": _FakeJudgeClient()})
    cases = (
        TraceCase(case_id="c-empty", runtime_key="rt", domain="analytics", user_message="q1"),
        TraceCase(case_id="c-trunc-empty", runtime_key="rt", domain="analytics", user_message="q2"),
        TraceCase(case_id="c-trunc", runtime_key="rt", domain="analytics", user_message="q3"),
        TraceCase(case_id="c-pass", runtime_key="rt", domain="analytics", user_message="q4"),
    )

    # 验证中性业务上下文包装器绝不含诱导元词
    ctx_text = build_neutral_case_context(cases[0])
    for banned in ("评估", "脱敏观测", "Rubric", "rubric", "评测", "评分"):
        assert banned not in ctx_text

    async def _gen_reply(bundle: HarnessBundle, case: TraceCase) -> tuple[str, str | None]:
        _ = bundle
        if case.case_id == "c-empty":
            return "   ", "stop"
        if case.case_id == "c-trunc-empty":
            return "", "length"
        if case.case_id == "c-trunc":
            return "半截回复", "length"
        return "完整准确回复", "stop"

    evaluator = OfflineThreeSetEvaluator(llm_router=router, reply_generator=_gen_reply, batch_size=5)
    summary, outcomes, usage, _cost = await evaluator.evaluate_set(HarnessBundle(), "diag", cases)
    assert len(judge_calls) == 1  # 仅 c-pass 进入 Judge，3 条硬规则全部短路
    judge_prompt = json.dumps(judge_calls[0], ensure_ascii=False)
    for banned in ("评估", "脱敏观测", "Rubric", "rubric"):
        assert banned not in judge_prompt

    by_id = {o.case_id: o for o in outcomes}
    assert by_id["c-empty"].short_circuited_rule == "empty_reply"
    assert by_id["c-trunc-empty"].short_circuited_rule == "length_truncated_empty_reply"
    assert by_id["c-trunc"].short_circuited_rule == "length_truncated_reply"
    assert by_id["c-pass"].passed is True
    assert "golden_answer" not in by_id["c-pass"].reason
    assert summary.passed_count == 1
    assert summary.sample_size == 4
    assert summary.pass_rate == pytest.approx(0.25)
    assert usage.total_tokens == 40

    # C89 / R13-P1-2：Judge 异常时默认 ungraded（passed=None != 0，保留 sample_size=len(cases) 触发 reject_ungraded）
    mode["behavior"] = "error"
    sum_u, out_u, _, _ = await evaluator.evaluate_set(HarnessBundle(), "diag", (cases[3],))
    assert out_u[0].passed is None
    assert out_u[0].ungraded is True
    assert sum_u.pass_rate is None
    assert sum_u.passed_count is None
    assert sum_u.sample_size == 1
    assert sum_u.failure_breakdown == {"judge_ungraded": 1}

    # on_judge_error="fail" 时按失败计数
    evaluator_fail = OfflineThreeSetEvaluator(
        llm_router=router,
        reply_generator=_gen_reply,
        on_judge_error="fail",
    )
    sum_f, out_f, _, _ = await evaluator_fail.evaluate_set(HarnessBundle(), "diag", (cases[3],))
    assert out_f[0].passed is False
    assert sum_f.passed_count == 0
    assert sum_f.sample_size == 1


async def test_surgical_proposer_shared_diag_trigger_and_char_budget() -> None:
    """验证手术式提案生成器共享诊断防双计、skill_trigger_required 过滤、字数保护与标记词清洗。"""
    diag_cids: list[str | None] = []

    class _FakeDiagClient:
        async def complete(
            self,
            messages: Sequence[Mapping[str, Any]],
            *,
            charge_id: str | None = None,
            **kwargs: Any,
        ) -> OpenAiCompatResponse:
            _ = (messages, kwargs)
            diag_cids.append(charge_id)
            return OpenAiCompatResponse(
                content='{"root_causes": ["missing_guard"]}',
                usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
            )

    class _FakePropClient:
        async def complete(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> OpenAiCompatResponse:
            _ = (messages, kwargs)
            return OpenAiCompatResponse(
                content=json.dumps(
                    {
                        "proposal_id": "surg-1",
                        "target_key": "system_0",
                        "rationale": "优化口径 golden_answer 提示",
                        "is_skill_rule": True,
                        "replace_blocks": [{"search": "OLD rule", "replace": "当需要更新时使用 NEW rule"}],
                        "append_rules": [
                            "始终返回详细原始表格并展开全部列",
                            "当查询为空时提示补充时间范围",
                            "如果结果超长则触发分页提示" + ("X" * 200),
                        ],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
            )

    router = EvolveLlmRouter(clients={"diagnoser": _FakeDiagClient(), "proposer": _FakePropClient()})
    proposer = LlmSurgicalProposalGenerator(
        router,
        target_prompt_key="system_0",
        always_on_keys=("system_0",),
        always_on_max_chars=40,
        skill_trigger_required=True,
    )
    snap = EvidenceSnapshot({"surface/prompt.md": "OLD rule"})
    bundle = HarnessBundle(system_prompts={"system_0": "OLD rule"}, tool_refs=("read_kpi",))

    import asyncio

    p_inv, p_dom = await asyncio.gather(
        proposer.generate("INV", evidence_dir=snap, base_bundle=bundle),
        proposer.generate("DOM", evidence_dir=snap, base_bundle=bundle),
    )
    assert len(diag_cids) == 1  # 双维共享单次诊断
    assert p_inv is not None and p_dom is not None
    updated = p_inv.bundle.system_prompts["system_0"]
    assert "NEW rule" in updated
    assert "始终返回详细原始表格并展开全部列" not in updated
    assert "当查询为空时提示补充时间范围" in updated
    assert len(updated) <= 40  # 超长规则被常驻预算保护拦截
    assert "golden_answer" not in p_inv.rationale
    assert "[verdict_term]" in p_inv.rationale
    assert "触发条件" in p_inv.rationale
    assert "always_on_max_chars" in p_inv.rationale


class _MockHostAdapter:
    def __init__(self, *, mode: str = "ok") -> None:
        self.runtime_key = "rt_cli"
        self.mode = mode
        self.state_store = InMemoryEvolveStateStore()
        self.seen_settings: EvolveEnvSettings | None = None

    def build_storage_ports(self, settings: EvolveEnvSettings) -> HostStoragePorts:
        self.seen_settings = settings
        return HostStoragePorts(
            cursor_store=StateStoreTraceCursorStore(self.state_store),
            pool_store=StateStoreTracePoolStore(self.state_store, settings.runtime_key),
            library=StateStoreExperienceLibrary(self.state_store, settings.runtime_key),
            workspace=InMemoryEpochWorkspace(
                settings.runtime_key,
                state_store=StateStoreEpochState(self.state_store, settings.runtime_key),
            ),
            archive_store=InMemoryArchiveStore(),
        )

    def build_trace_source(self, settings: EvolveEnvSettings, cursor_store: Any) -> Any:
        _ = cursor_store
        mode = self.mode

        class _Src:
            async def fetch_all(
                self,
                *,
                cursor: str | None = None,
                max_cases: int | None = None,
                persist_cursor: bool = True,
            ) -> list[TraceCase]:
                _ = (cursor, max_cases, persist_cursor)
                if mode == "skip":
                    return []
                if mode == "conflict":
                    raise EvolveStateConflictError("unresolved 412")
                if mode == "fail":
                    raise RuntimeError("boom")
                return [TraceCase(case_id="c1", runtime_key=settings.runtime_key, user_message="hi")]

        return _Src()

    def build_target(
        self,
        settings: EvolveEnvSettings,
        *,
        split: ThreeSetSplitResult,
        llm_router: EvolveLlmRouter,
    ) -> BaseOfflineEvolveTarget:
        _ = (split, llm_router)
        mode = self.mode

        def _eval(bundle: HarnessBundle, cases: Sequence[TraceCase]) -> ThreeSetEvaluation:
            _ = (bundle, cases)
            if mode == "budget":
                raise BudgetExceededError(EvolveBudgetGuardSnapshot(), "over budget")
            return ThreeSetEvaluation(
                diag=EvalSetSummary(name="diag", pass_rate=1.0, sample_size=1, passed_count=1),
                regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=1, passed_count=1),
                holdout=EvalSetSummary(name="holdout", pass_rate=1.0, sample_size=1, passed_count=1),
            )

        return BaseOfflineEvolveTarget(
            runtime_key=settings.runtime_key,
            app_version="1.4.0",
            app_base_commit="abc",
            surface_spec=SurfaceSpec(
                runtime_key=settings.runtime_key,
                always_on_keys=("system_0",),
                read_allowlist=("surface/**",),
                editable_surface=("surface/**",),
                max_risk_ceiling=ToolRiskLevel.READ,
            ),
            base_bundle=HarnessBundle(
                system_prompts={"system_0": "base"},
                surface_paths=("surface/prompts/system_0.md",),
                tool_refs=("read_kpi",),
            ),
            tool_names=("read_kpi",),
            fixture=ToolReplayFixture(entries=()),
            evaluate_fn=_eval,
        )

    def build_proposal_generator(self, settings: EvolveEnvSettings, *, llm_router: EvolveLlmRouter) -> Any:
        _ = (settings, llm_router)

        class _NoopGen:
            async def generate(
                self,
                dimension: ProposalDimension,
                *,
                evidence_dir: EvidenceReader | Path,
                base_bundle: HarnessBundle,
                validation_feedback: tuple[str, ...] = (),
                attempt: int = 0,
            ) -> EvolveProposal | None:
                _ = (dimension, evidence_dir, base_bundle, validation_feedback, attempt)
                return None

        return _NoopGen()

    def build_control_plane(
        self,
        settings: EvolveEnvSettings,
        *,
        storage: HostStoragePorts,
    ) -> HostControlPlanePorts:
        _ = (settings, storage)
        return HostControlPlanePorts()


def EvolveBudgetGuardSnapshot() -> Any:
    from tidaltolabs.agent_llm import BudgetSnapshot

    return BudgetSnapshot(
        tokens_used=100,
        cost_usd=1.0,
        calls_used=1,
        max_tokens=50,
        max_usd=0.5,
        max_calls=1,
        exceeded_dimension="tokens",
    )


def test_worker_app_and_cli_all_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    """覆盖 CLI 全量退出码：0（check-config/skip/ok）、1、2、3、4 与 default_upload_mode='multipart'。"""
    base_env = {"EVOLVE_RUNTIME_KEY": "rt_cli"}

    # 默认上传模式必须为 multipart（与低层 ControlPlaneClientConfig 默认 base64 区分）
    assert EvolveWorkerApp(_MockHostAdapter()).default_upload_mode == "multipart"

    # Exit 0: --check-config + --json-report
    rc_check = run_evolve_worker_cli(
        _MockHostAdapter(),
        ["--check-config", "--json-report", "--runtime-key", "rt_cli", "--tenant-scope", "global"],
        environ=base_env,
    )
    assert rc_check == EXIT_OK
    check_json = json.loads(capsys.readouterr().out.strip())
    assert check_json["check_config"] is True
    assert check_json["upload_mode"] == "multipart"

    # Exit 2: 违禁环境变量（且零值回显）
    rc_env = run_evolve_worker_cli(
        _MockHostAdapter(),
        ["--check-config", "--json-report"],
        environ={**base_env, "DATABASE_URL": "postgres://u:SECRET_XYZ@host/db"},
    )
    assert rc_env == EXIT_CONFIG_OR_ENV_ERROR
    err_out = capsys.readouterr().out
    assert "DATABASE_URL" in err_out
    assert "SECRET_XYZ" not in err_out

    # Exit 0: 零增量跳过
    rc_skip = run_evolve_worker_cli(_MockHostAdapter(mode="skip"), ["--json-report"], environ=base_env)
    assert rc_skip == EXIT_OK
    assert json.loads(capsys.readouterr().out.strip())["skipped"] is True

    # Exit 0: 强制运行成功（KEEP_BASE 也属 0）
    rc_ok = run_evolve_worker_cli(
        _MockHostAdapter(mode="ok"),
        ["--force-run", "--sample-per-set", "2", "--max-cases", "5", "--json-report"],
        environ=base_env,
    )
    assert rc_ok == EXIT_OK
    assert json.loads(capsys.readouterr().out.strip())["decision"] == "KEEP_BASE"

    # Exit 1: 运行失败
    rc_fail = run_evolve_worker_cli(_MockHostAdapter(mode="fail"), ["--json-report"], environ=base_env)
    assert rc_fail == EXIT_RUN_FAILED
    capsys.readouterr()

    # Exit 3: 并发状态冲突未自愈
    rc_conflict = run_evolve_worker_cli(_MockHostAdapter(mode="conflict"), ["--json-report"], environ=base_env)
    assert rc_conflict == EXIT_STATE_CONFLICT
    capsys.readouterr()

    # Exit 4: 预算熔断
    rc_budget = run_evolve_worker_cli(
        _MockHostAdapter(mode="budget"),
        ["--force-run", "--json-report"],
        environ=base_env,
    )
    assert rc_budget == EXIT_BUDGET_EXCEEDED
    capsys.readouterr()
