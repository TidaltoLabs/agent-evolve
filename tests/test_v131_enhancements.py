"""v1.3.1 六项增强全面单元测试：统一摘要、并发门控、提案/LLM 辅助、样本池、经验库清洗与回放构建器再导出。"""

from __future__ import annotations

import asyncio
import json
import os
import tarfile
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
    ToolRegistry,
    ToolResult,
    ToolRiskLevel,
    ToolSpec,
)
from tidaltolabs.agent_core.checkpoint import HarnessBundle
from tidaltolabs.agent_eval import EvalSetSummary, ThreeSetGateConfig
from tidaltolabs.agent_llm import BudgetExceededError, EvolveBudgetGuard, TokenUsage

from tidaltolabs.agent_evolve import (
    DEFAULT_SENSITIVE_TRACE_KEYS,
    SQL_BI_FORBIDDEN_TRACE_KEYS,
    EpochGitWorkspace,
    EvolveConfig,
    EvolveEngine,
    EvolveProposal,
    EvolveStageEvent,
    EvolveWorker,
    ExperienceLibrary,
    OpenAiCompatConfig,
    OpenAiCompatEvolveClient,
    ProbeResult,
    ProposalDimension,
    ReplayFixtureBuildResult,
    RestTraceSourceConfig,
    SharedDiagnosisProposalGenerator,
    SurgicalReplaceBlock,
    ThreeSetEvaluation,
    ToolContractSummary,
    TraceCase,
    TracePoolStore,
    TraceToReplayFixtureBuilder,
    apply_surgical_prompt_edits,
    build_unified_eval_summary,
    collect_with_backfill,
    extract_json_object,
    format_failure_breakdown_markdown,
    make_experience_entry,
    split_three_sets,
    strip_think_blocks,
)


class _V131StubTarget:
    def __init__(self, *, score_map: Mapping[str, ThreeSetEvaluation] | None = None) -> None:
        self.runtime_key = "rt_v131"
        self.app_version = "1.3.0"
        self.app_base_commit = "abc123def456"
        self._score_map = dict(score_map or {})
        self.tool_registry = ToolRegistry()

        async def _read(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
            _ = (args, ctx)
            return ToolResult(ok=True, text="ok")

        self.tool_registry.register(
            ToolSpec(
                name="read_kpi",
                description="读 KPI",
                parameters_schema={"type": "object"},
                handler=_read,
                risk_level=ToolRiskLevel.READ,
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
        return {"surface/prompt.md": bundle.system_prompts.get("system_0", "") + "\n"}

    async def run_probe(
        self,
        bundle: HarnessBundle,
        cases: Sequence[TraceCase],
        *,
        proposal_id: str,
        shadow_interceptor: ShadowWriteInterceptor,
    ) -> ProbeResult:
        _ = (bundle, cases, shadow_interceptor)
        return ProbeResult(
            proposal_id=proposal_id,
            passed_cases=1,
            total_cases=1,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15, cached_tokens=2),
            cost_usd=0.001,
        )

    async def evaluate_three_sets(
        self,
        bundle: HarnessBundle,
        *,
        diag_cases: Sequence[TraceCase],
    ) -> ThreeSetEvaluation:
        _ = diag_cases
        prompt = bundle.system_prompts.get("system_0", "")
        if prompt in self._score_map:
            return self._score_map[prompt]
        return ThreeSetEvaluation(
            diag=EvalSetSummary(
                name="diag",
                pass_rate=0.5,
                sample_size=4,
                passed_count=2,
                failure_breakdown={"sql_syntax": 2},
                sample_notes=(
                    {
                        "case_id": "c-fail-1",
                        "passed": False,
                        "stage": "eval",
                        "reason": "Expected pass_rate=1.0 and rubric match failed",
                    },
                ),
            ),
            regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=10, passed_count=10),
            holdout=EvalSetSummary(name="holdout", pass_rate=0.8, sample_size=10, passed_count=8),
            usage=TokenUsage(
                prompt_tokens=30,
                completion_tokens=20,
                total_tokens=50,
                cached_tokens=5,
                reasoning_tokens=8,
            ),
            cost_usd=0.005,
        )


def _make_bundle(prompt: str) -> HarnessBundle:
    return HarnessBundle(
        system_prompts={"system_0": prompt},
        surface_paths=("surface/prompt.md",),
        tool_refs=("read_kpi",),
    )


async def test_keep_base_and_promote_unified_eval_summary_and_token_breakdown(tmp_path: Path) -> None:
    """KEEP_BASE 与 PROMOTE_CANDIDATE 均须输出统一摘要、failure_breakdown 与四项 Token 细项。"""
    cand_bad_prompt = "candidate worse read_kpi"
    cand_good_prompt = "candidate better read_kpi"
    bad_eval = ThreeSetEvaluation(
        diag=EvalSetSummary(
            name="diag",
            pass_rate=0.75,
            sample_size=4,
            passed_count=3,
            failure_breakdown={"timeout": 1},
            sample_notes=({"case_id": "c2", "passed": False, "stage": "exec", "reason": "rubric timeout"},),
        ),
        regression=EvalSetSummary(name="regression", pass_rate=0.9, sample_size=10, passed_count=9),
        holdout=EvalSetSummary(name="holdout", pass_rate=0.7, sample_size=10, passed_count=7),
        usage=TokenUsage(
            prompt_tokens=40,
            completion_tokens=15,
            total_tokens=55,
            cached_tokens=4,
            reasoning_tokens=6,
        ),
        cost_usd=0.004,
    )
    good_eval = ThreeSetEvaluation(
        diag=EvalSetSummary(
            name="diag",
            pass_rate=1.0,
            sample_size=4,
            passed_count=4,
        ),
        regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=10, passed_count=10),
        holdout=EvalSetSummary(name="holdout", pass_rate=0.9, sample_size=10, passed_count=9),
        usage=TokenUsage(
            prompt_tokens=50,
            completion_tokens=25,
            total_tokens=75,
            cached_tokens=10,
            reasoning_tokens=12,
        ),
        cost_usd=0.006,
    )

    class _KeepBaseGen:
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
                proposal_id="dom-worse",
                dimension="DOM",
                bundle=_make_bundle(cand_bad_prompt),
                usage=TokenUsage(
                    prompt_tokens=20,
                    completion_tokens=10,
                    total_tokens=30,
                    cached_tokens=3,
                    reasoning_tokens=4,
                ),
            )

    target = _V131StubTarget(score_map={cand_bad_prompt: bad_eval, cand_good_prompt: good_eval})
    ws = EpochGitWorkspace(tmp_path / "keep", target.runtime_key)
    lib = ExperienceLibrary(tmp_path / "keep", target.runtime_key)
    engine = EvolveEngine(
        target,
        ws,
        lib,
        _KeepBaseGen(),
        config=EvolveConfig(gate_config=ThreeSetGateConfig(min_holdout_samples=10)),
    )
    events: list[EvolveStageEvent] = []
    worker = EvolveWorker(engine, reporter=lambda e: events.append(e))
    cases = [TraceCase(case_id="c1", runtime_key=target.runtime_key)]

    keep_out = await worker.run(evolve_run_id="run-keep", checkpoint_id="ckpt-keep-1", cases=cases)
    assert keep_out.final_stage == "rejected"
    assert keep_out.result is not None
    # KEEP_BASE 下 selected_eval 仍维持 baseline_eval，同时填充 best_candidate_eval
    assert keep_out.result.selected_eval == keep_out.result.baseline_eval
    assert keep_out.result.best_candidate_eval == bad_eval
    last_event = events[-1]
    assert last_event.eval_summary is not None
    ev_sum = last_event.eval_summary
    assert ev_sum["gatePassed"] is False
    assert ev_sum["baseline"]["diag"]["failure_breakdown"] == {"sql_syntax": 2}
    assert ev_sum["best_candidate"]["diag"]["failure_breakdown"] == {"timeout": 1}
    assert len(ev_sum["outcomes"]) == 1
    assert ev_sum["outcomes"][0]["proposal_id"] == "dom-worse"
    assert ev_sum["token_breakdown"] == {
        "prompt_tokens": last_event.prompt_tokens,
        "completion_tokens": last_event.completion_tokens,
        "cached_tokens": last_event.cached_tokens,
        "reasoning_tokens": last_event.reasoning_tokens,
    }
    assert last_event.reasoning_tokens == 8 + 4 + 6
    assert last_event.cached_tokens == 5 + 2 + 3 + 4
    assert build_unified_eval_summary(keep_out.result, include_token_breakdown=False).get("token_breakdown") is None

    # 验证 PROMOTE_CANDIDATE 终态与归档 eval_report.json / EVIDENCE.md（含清洗）
    class _PromoteGen:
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
            if dimension == "INV":
                return EvolveProposal(
                    proposal_id="inv-worse",
                    dimension="INV",
                    bundle=_make_bundle(cand_bad_prompt),
                )
            return EvolveProposal(
                proposal_id="dom-better",
                dimension="DOM",
                bundle=_make_bundle(cand_good_prompt),
                rationale="改进查询规范",
            )

    ws2 = EpochGitWorkspace(tmp_path / "prom", target.runtime_key)
    lib2 = ExperienceLibrary(tmp_path / "prom", target.runtime_key)
    eng2 = EvolveEngine(
        target,
        ws2,
        lib2,
        _PromoteGen(),
        config=EvolveConfig(gate_config=ThreeSetGateConfig(min_holdout_samples=10)),
    )
    prom_events: list[EvolveStageEvent] = []
    prom_out = await EvolveWorker(eng2, reporter=lambda e: prom_events.append(e)).run(
        evolve_run_id="run-prom",
        checkpoint_id="ckpt-prom-1",
        cases=cases,
    )
    assert prom_out.final_stage == "awaiting_review"
    assert prom_out.result is not None and prom_out.result.archive_result is not None
    prom_sum = prom_events[-1].eval_summary
    assert prom_sum is not None
    assert prom_sum["gatePassed"] is True
    assert prom_sum["baseline"]["diag"]["failure_breakdown"] == {"sql_syntax": 2}
    assert prom_sum["best_candidate"]["holdout"]["pass_rate"] == 0.9
    assert len(prom_sum["outcomes"]) == 2
    assert prom_sum["token_breakdown"]["reasoning_tokens"] > 0

    with tarfile.open(prom_out.result.archive_result.archive_path, "r:gz") as tf:
        eval_report = json.loads(tf.extractfile("eval_report.json").read().decode("utf-8"))  # type: ignore[union-attr]
        evidence_md = tf.extractfile("EVIDENCE.md").read().decode("utf-8")  # type: ignore[union-attr]
    assert "best_candidate" in eval_report and "outcomes" in eval_report and "token_breakdown" in eval_report
    assert "sql_syntax" in evidence_md
    assert "pass_rate" not in evidence_md.split("## 基线 失败明细", 1)[1]
    assert "rubric" not in evidence_md.split("## 基线 失败明细", 1)[1]
    assert "[verdict_term]" in evidence_md

    # 验证 budget_exceeded 与 failed 事件也透传四项 Token 细项
    low_eng = EvolveEngine(target, ws, lib, _KeepBaseGen(), config=EvolveConfig(max_tokens=10))
    b_events: list[EvolveStageEvent] = []
    b_out = await EvolveWorker(low_eng, reporter=lambda e: b_events.append(e)).run(
        evolve_run_id="run-b",
        checkpoint_id="ckpt-b-1",
        cases=cases,
    )
    assert b_out.final_stage == "budget_exceeded"
    assert b_events[-1].reasoning_tokens == 8
    assert b_events[-1].prompt_tokens == 30
    assert b_events[-1].completion_tokens == 20
    assert b_events[-1].cached_tokens == 5

    class _BoomGen:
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
            raise RuntimeError("boom")

    f_eng = EvolveEngine(target, ws, lib, _BoomGen())
    f_events: list[EvolveStageEvent] = []
    f_out = await EvolveWorker(f_eng, reporter=lambda e: f_events.append(e)).run(
        evolve_run_id="run-f",
        checkpoint_id="ckpt-f-1",
        cases=cases,
    )
    assert f_out.final_stage == "failed"
    assert f_events[-1].reasoning_tokens == 8
    assert format_failure_breakdown_markdown("空", good_eval) == []


async def test_proposal_concurrency_serial_and_parallel(tmp_path: Path) -> None:
    """proposal_concurrency=1 必须严格按 INV -> DOM 串行执行；>=2 时并发执行。"""
    with pytest.raises(ValueError, match="proposal_concurrency"):
        EvolveConfig(proposal_concurrency=0)
    with pytest.raises(ValueError, match="proposal_concurrency"):
        EvolveConfig(proposal_concurrency=True)  # type: ignore[arg-type]

    target = _V131StubTarget()
    cases = [TraceCase(case_id="c1", runtime_key=target.runtime_key)]

    timeline: list[tuple[str, str]] = []
    active = 0
    max_active = 0

    class _TracingGen:
        async def generate(
            self,
            dimension: ProposalDimension,
            *,
            evidence_dir: Path,
            base_bundle: HarnessBundle,
            validation_feedback: tuple[str, ...] = (),
            attempt: int = 0,
        ) -> EvolveProposal | None:
            nonlocal active, max_active
            _ = (evidence_dir, base_bundle, validation_feedback, attempt)
            active += 1
            max_active = max(max_active, active)
            timeline.append((dimension, "start"))
            await asyncio.sleep(0.03)
            timeline.append((dimension, "end"))
            active -= 1
            return None

    ws = EpochGitWorkspace(tmp_path / "ser", target.runtime_key)
    lib = ExperienceLibrary(tmp_path / "ser", target.runtime_key)
    serial_eng = EvolveEngine(target, ws, lib, _TracingGen(), config=EvolveConfig(proposal_concurrency=1))
    await serial_eng.run_round(cases, checkpoint_id="ckpt-ser")
    assert timeline == [("INV", "start"), ("INV", "end"), ("DOM", "start"), ("DOM", "end")]
    assert max_active == 1

    timeline.clear()
    active = 0
    max_active = 0
    par_eng = EvolveEngine(target, ws, lib, _TracingGen(), config=EvolveConfig(proposal_concurrency=2))
    await par_eng.run_round(cases, checkpoint_id="ckpt-par")
    assert max_active == 2


async def test_proposal_helpers_and_shared_diagnosis_generator(tmp_path: Path) -> None:
    """验证 <think> 剥离、JSON 提取、手术式编辑边界与 SharedDiagnosisProposalGenerator 单次挂账。"""
    raw = (
        "前缀<THINK>第一段\n<think>嵌套</think>思考</THINK>\n正文"
        "<think>未闭合尾部"
    )
    assert strip_think_blocks(raw) == "前缀\n正文"
    assert strip_think_blocks("ok</think>tail") == "ok</think>tail"

    parsed = extract_json_object('<think>{"wrong":1}</think>说明 ```json\n{"a": 1, "b": "hi"}\n```')
    assert parsed == {"a": 1, "b": "hi"}
    assert extract_json_object('前文 {"x": "{not_end}", "y": "\\"q\\""} 后文') == {"x": "{not_end}", "y": '"q"'}
    with pytest.raises(ValueError, match="dict"):
        extract_json_object("[1, 2, 3]")
    with pytest.raises(ValueError, match="dict"):
        extract_json_object("```json\n[1, 2]\n```")
    with pytest.raises(ValueError):
        extract_json_object("<think>only thought")

    edit = apply_surgical_prompt_edits(
        "规则A\n规则B",
        replace_blocks=[
            SurgicalReplaceBlock(search="规则A", replace="规则A_v2"),
            {"search": "不存在片段", "replace": "X", "label": "missing-1"},
        ],
        append_rules=["规则B", "规则C", "   "],
    )
    assert edit.changed is True
    assert edit.applied_count == 1
    assert edit.appended_count == 1
    assert edit.unmatched_blocks == ("missing-1",)
    assert edit.content == "规则A_v2\n规则B\n规则C"

    noop_edit = apply_surgical_prompt_edits("规则A", append_rules=["规则A"])
    assert noop_edit.changed is False

    # 共享单轮诊断生成器：并发调用仅执行一次 diagnose 并使用确定性 charge_id 防双计
    guard = EvolveBudgetGuard(max_tokens=10_000, max_calls=10)
    diag_calls: list[str] = []

    class _MySharedGen(SharedDiagnosisProposalGenerator):
        async def diagnose(
            self,
            *,
            evidence_dir: Path,
            base_bundle: HarnessBundle,
            charge_id: str,
        ) -> dict[str, str]:
            _ = (evidence_dir, base_bundle)
            diag_calls.append(charge_id)
            await asyncio.sleep(0.02)
            guard.record(TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150), charge_id=charge_id)
            return {"root_cause": "missing_date_guard"}

        async def propose_for_dimension(
            self,
            dimension: ProposalDimension,
            *,
            evidence_dir: Path,
            base_bundle: HarnessBundle,
            diagnosis: Any,
            validation_feedback: tuple[str, ...] = (),
            attempt: int = 0,
        ) -> EvolveProposal | None:
            _ = (evidence_dir, validation_feedback, attempt)
            assert diagnosis == {"root_cause": "missing_date_guard"}
            return EvolveProposal(
                proposal_id=f"{dimension.lower()}-1",
                dimension=dimension,
                bundle=_make_bundle(base_bundle.system_prompts["system_0"] + f" {dimension}"),
            )

    gen = _MySharedGen()
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    bundle = _make_bundle("base")
    p_inv, p_dom = await asyncio.gather(
        gen.generate("INV", evidence_dir=ev_dir, base_bundle=bundle),
        gen.generate("DOM", evidence_dir=ev_dir, base_bundle=bundle),
    )
    assert p_inv is not None and p_dom is not None
    assert len(diag_calls) == 1
    assert guard.snapshot().tokens_used == 150
    assert guard.snapshot().calls_used == 1


async def test_openai_compat_client_sse_downgrade_budget_and_limit() -> None:
    """OpenAiCompatEvolveClient 须支持流式 SSE、reasoning_tokens、504 单次降档、预算预检与超限拦截。"""
    with pytest.raises(ValueError):
        OpenAiCompatConfig(base_url="http://internal.svc", model="m1")
    with pytest.raises(ValueError):
        OpenAiCompatConfig(base_url="https://internal.svc", model="", api_key="k-secret")

    seen_efforts: list[str | None] = []
    seen_payloads: list[dict[str, Any]] = []
    attempt = 0

    def _sse_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempt
        attempt += 1
        body = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(body)
        seen_efforts.append(body.get("reasoning_effort"))
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        assert req.headers.get("Authorization") == "Bearer secret-key"
        if attempt == 1:
            return httpx.Response(504, text="gateway timeout")
        sse_text = (
            'data: {"model":"gpt-test","choices":[{"delta":{"content":"你"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"好"}}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":40,'
            '"total_tokens":140,"prompt_tokens_details":{"cached_tokens":20},'
            '"completion_tokens_details":{"reasoning_tokens":15}}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_text.encode("utf-8"),
        )

    cfg = OpenAiCompatConfig(
        base_url="https://llm.internal",
        model="gpt-test",
        api_key="secret-key",
        reasoning_effort="xhigh",
    )
    assert "secret-key" not in repr(cfg)
    guard = EvolveBudgetGuard(max_tokens=1000, max_calls=5)

    async with httpx.AsyncClient(base_url=cfg.base_url, transport=httpx.MockTransport(_sse_handler)) as http_client:
        cli = OpenAiCompatEvolveClient(cfg, budget_guard=guard, client=http_client)
        assert "secret-key" not in repr(cli)
        resp = await cli.complete(
            [{"role": "user", "content": "hi"}],
            extra_body={"stream": False, "stream_options": {}},
            charge_id="cid-1",
        )
        # 重复 charge_id 调用应幂等防双计
        await cli.complete([{"role": "user", "content": "hi"}], charge_id="cid-1")

    assert seen_efforts == ["xhigh", "high", "xhigh"]
    assert resp.content == "你好"
    assert resp.downgraded is True
    assert resp.reasoning_effort_used == "high"
    assert resp.model == "gpt-test"
    assert resp.usage.reasoning_tokens == 15
    assert resp.usage.cached_tokens == 20
    assert guard.snapshot().tokens_used == 140
    # 首轮 HTTP 504 已按 attempt 级 charge_id（cid-1:attempt0）记 1 次调用，次轮成功记 cid-1，重复调用仍幂等去重
    assert guard.snapshot().calls_used == 2

    # 连续 504 只执行单次降档重试（不继续降到第三档）
    efforts_504: list[str | None] = []

    def _always_504(req: httpx.Request) -> httpx.Response:
        efforts_504.append(json.loads(req.content.decode("utf-8")).get("reasoning_effort"))
        return httpx.Response(504)

    cfg_3 = OpenAiCompatConfig(
        base_url="https://llm.internal",
        model="m",
        reasoning_effort="xhigh",
        downgrade_chain=("xhigh", "high", "medium"),
    )
    async with httpx.AsyncClient(base_url=cfg_3.base_url, transport=httpx.MockTransport(_always_504)) as http_client:
        with pytest.raises(httpx.HTTPStatusError):
            await OpenAiCompatEvolveClient(cfg_3, client=http_client).complete([{"role": "user", "content": "hi"}])
    assert efforts_504 == ["xhigh", "high"]

    # TimeoutException 同样支持单次降档重试
    timeout_efforts: list[str | None] = []

    def _timeout_once(req: httpx.Request) -> httpx.Response:
        timeout_efforts.append(json.loads(req.content.decode("utf-8")).get("reasoning_effort"))
        if len(timeout_efforts) == 1:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')

    async with httpx.AsyncClient(base_url=cfg.base_url, transport=httpx.MockTransport(_timeout_once)) as http_client:
        t_resp = await OpenAiCompatEvolveClient(cfg, client=http_client).complete([{"role": "user", "content": "hi"}])
    assert timeout_efforts == ["xhigh", "high"]
    assert t_resp.downgraded is True and t_resp.content == "ok"

    # 响应超出 max_response_bytes 必须拦截；预算已满时发包前即抛 BudgetExceededError
    small_cfg = OpenAiCompatConfig(base_url="https://llm.internal", model="m", max_response_bytes=16)
    async with httpx.AsyncClient(
        base_url=small_cfg.base_url,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b"x" * 64)),
    ) as http_client:
        with pytest.raises(ValueError, match="max_response_bytes"):
            await OpenAiCompatEvolveClient(small_cfg, client=http_client).complete([{"role": "user", "content": "hi"}])

    exhausted_guard = EvolveBudgetGuard(max_tokens=10)
    exhausted_guard.record(TokenUsage(total_tokens=10))
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(lambda _r: pytest.fail("预算耗尽不应发送 HTTP 请求")),
    ) as http_client:
        with pytest.raises(BudgetExceededError):
            await OpenAiCompatEvolveClient(cfg, budget_guard=exhausted_guard, client=http_client).complete(
                [{"role": "user", "content": "hi"}]
            )


async def test_trace_pool_split_three_sets_and_collect_with_backfill(tmp_path: Path) -> None:
    """验证 TracePoolStore 防软链/高信号淘汰、split_three_sets 永久互斥与回填不覆盖持久游标。"""
    # 软链拦截
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym"
    os.symlink(real_dir, sym_dir)
    with pytest.raises(ValueError, match="符号链接"):
        TracePoolStore(sym_dir / "pool.jsonl")

    pool_path = real_dir / "pool.jsonl"
    store = TracePoolStore(pool_path, max_pool_size=3)
    c_low_old = TraceCase(case_id="low-old", runtime_key="rt", step_count=1)
    c_err = TraceCase(case_id="err-1", runtime_key="rt", error_tags=("timeout",), tool_error_count=1, step_count=2)
    c_steps = TraceCase(case_id="steps-5", runtime_key="rt", step_count=5)
    c_low_new = TraceCase(case_id="low-new", runtime_key="rt", step_count=1)

    kept = store.add_cases([c_low_old, c_err, c_steps, c_low_new])
    kept_ids = {c.case_id for c in kept}
    assert kept_ids == {"err-1", "steps-5", "low-new"}
    assert list(real_dir.glob("*.tmp")) == []

    # 去重合并覆盖
    updated = store.add_cases([TraceCase(case_id="low-new", runtime_key="rt", user_message="updated", step_count=1)])
    assert len(updated) == 3
    assert next(c for c in updated if c.case_id == "low-new").user_message == "updated"

    # split_three_sets 跨轮确定性互斥与 holdout >= 10
    base_cases = [
        TraceCase(
            case_id=f"case-{i}",
            runtime_key="rt",
            error_tags=("err",) if i % 7 == 0 else (),
            tool_error_count=1 if i % 7 == 0 else 0,
            step_count=(i % 5) + 1,
        )
        for i in range(36)
    ]
    split1 = split_three_sets(base_cases, salt="rt-salt", sample_per_set=10, min_holdout_samples=10)
    assert len(split1.holdout) >= 10
    assert len(split1.diag) == 10
    assert len(split1.regression) == 10
    s1_d = {c.case_id for c in split1.diag}
    s1_r = {c.case_id for c in split1.regression}
    s1_h = {c.case_id for c in split1.holdout}
    assert not (s1_d & s1_r) and not (s1_d & s1_h) and not (s1_r & s1_h)

    # 追加新样本后再次划分，旧样本仍保持各自互斥集合
    more_cases = [*base_cases, TraceCase(case_id="case-new-99", runtime_key="rt", step_count=10)]
    split2 = split_three_sets(more_cases, salt="rt-salt", sample_per_set=10, min_holdout_samples=10)
    s2_d = {c.case_id for c in split2.diag}
    s2_r = {c.case_id for c in split2.regression}
    s2_h = {c.case_id for c in split2.holdout}
    assert not (s2_d & s2_r) and not (s2_d & s2_h) and not (s2_r & s2_h)
    # 至少不会跨集迁移（原 diag 中旧样本绝不会落入 regression/holdout）
    assert not (s1_d & s2_r) and not (s1_d & s2_h)
    assert not (s1_r & s2_d) and not (s1_r & s2_h)
    assert not (s1_h & s2_d) and not (s1_h & s2_r)

    # collect_with_backfill：回填强制 persist_cursor=False；无新增时零 Token 跳过
    calls: list[dict[str, Any]] = []

    class _FakeSource:
        async def fetch(
            self,
            *,
            cursor: str | None = None,
            max_cases: int | None = None,
            persist_cursor: bool = True,
        ) -> list[TraceCase]:
            calls.append({"cursor": cursor, "max_cases": max_cases, "persist_cursor": persist_cursor})
            if cursor is None:
                return []
            return [TraceCase(case_id="bf-1", runtime_key="rt"), TraceCase(case_id="bf-2", runtime_key="rt")]

    bf_store = TracePoolStore(tmp_path / "bf_pool.jsonl", max_pool_size=20)
    dec1 = await collect_with_backfill(
        _FakeSource(),
        bf_store,
        min_new_cases=2,
        min_pool_size=5,
        backfill_max_cases=10,
        backfill_cursor="init-0",
    )
    assert dec1.should_skip is False
    assert dec1.backfilled_count == 2
    assert calls[0]["persist_cursor"] is True
    assert calls[1] == {"cursor": "init-0", "max_cases": 5, "persist_cursor": False}

    # 第二次无新增、池已有 2 条 -> 跳过
    class _EmptySource:
        async def fetch_all(
            self,
            *,
            cursor: str | None = None,
            max_cases: int | None = None,
            persist_cursor: bool = True,
        ) -> list[TraceCase]:
            _ = (cursor, max_cases, persist_cursor)
            return []

    dec2 = await collect_with_backfill(_EmptySource(), bf_store, min_new_cases=1)
    assert dec2.should_skip is True
    assert dec2.new_case_count == 0


def test_experience_library_sanitize_and_reexports(tmp_path: Path) -> None:
    """ExperienceLibrary 清洗与存量自愈应使 build_evidence_tree 零 LeakageError；验证常量与再导出。"""
    lib = ExperienceLibrary(tmp_path, "rt_v131")
    lib.record_entry(
        make_experience_entry(
            entry_id="e1",
            domain="bi",
            checkpoint_id="ckpt-1",
            epoch_id="1.3.0-abc",
            attribution="helped",
            summary="提升 pass_rate 并修复 rubric 对齐",
            evidence_refs=("eval:1",),
        )
    )
    review = lib.record_human_review(
        "ckpt-1",
        approved=False,
        note="驳回：expected_answer 与 pass_rate 描述不清",
    )
    assert "expected_answer" not in review.note and "pass_rate" not in review.note

    # 模拟存量未清洗 JSONL 文件直接落盘，rebuild_index 必须自动自愈 INDEX.md
    dirty_entries = lib.library_dir / "bi" / "entries.jsonl"
    with dirty_entries.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "kind": "experience",
                    "entry_id": "legacy-1",
                    "domain": "bi",
                    "checkpoint_id": "ckpt-old",
                    "epoch_id": "1.2.0-old",
                    "attribution": "no_observed_effect",
                    "dimension": "DOM",
                    "summary": "旧记录含 pass_rate 和 rubric 敏感词",
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    lib.rebuild_index()
    index_text = (lib.library_dir / "INDEX.md").read_text(encoding="utf-8")
    assert "pass_rate" not in index_text
    assert "rubric" not in index_text
    assert "[verdict_term]" in index_text

    target = _V131StubTarget()
    ws = EpochGitWorkspace(tmp_path, target.runtime_key)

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

    engine = EvolveEngine(target, ws, lib, _NoGen())
    # build_evidence_tree 内置 LeakageTripwire.assert_no_verdict_markers，此处必须零报错通过
    ev_dir = engine.build_evidence_tree(
        tmp_path / "evidence_check",
        cases=[TraceCase(case_id="c1", runtime_key=target.runtime_key)],
        bundle=target.base_bundle,
    )
    assert (ev_dir / "EXPERIENCE_INDEX.md").is_file()

    # 敏感键常量与默认值兼容
    assert "password" in DEFAULT_SENSITIVE_TRACE_KEYS
    assert set(DEFAULT_SENSITIVE_TRACE_KEYS).issubset(SQL_BI_FORBIDDEN_TRACE_KEYS)
    for k in ("sql", "sql_text", "sql_content", "rows", "raw_rows"):
        assert k in SQL_BI_FORBIDDEN_TRACE_KEYS
    cfg = RestTraceSourceConfig(base_url="https://internal.svc", runtime_key="rt_v131", auth_token="tok")
    assert cfg.forbidden_keys == ()

    # TraceToReplayFixtureBuilder 与 ReplayFixtureBuildResult 顶层再导出可用
    builder = TraceToReplayFixtureBuilder(allowed_tools=("read_kpi",))
    case_with_traj = TraceCase(
        case_id="c-traj",
        runtime_key=target.runtime_key,
        trajectory=({"tool_name": "read_kpi", "arguments": {"k": "gmv"}, "result": "100", "ok": True},),
    )
    res = builder.build_from_cases([case_with_traj])
    assert isinstance(res, ReplayFixtureBuildResult)
    assert res.recorded_calls == 1
