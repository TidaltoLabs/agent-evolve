"""v1.3.2 四项修复/增强单元测试：think 安全 JSON 提取、LLM 推理/截断与容错、录播统计透传、网络隐私键。"""

from __future__ import annotations

import json
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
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
from tidaltolabs.agent_eval import EvalSetSummary, LeakageError, ThreeSetGateConfig
from tidaltolabs.agent_llm import TokenUsage

import tidaltolabs.agent_evolve as agent_evolve
from tidaltolabs.agent_evolve import (
    DEFAULT_SENSITIVE_TRACE_KEYS,
    NETWORK_PRIVACY_TRACE_KEYS,
    SQL_BI_FORBIDDEN_TRACE_KEYS,
    CheckpointArchiver,
    EpochGitWorkspace,
    EvolveConfig,
    EvolveEngine,
    EvolveProposal,
    ExperienceLibrary,
    OpenAiCompatConfig,
    OpenAiCompatEvolveClient,
    ProbeResult,
    ProposalDimension,
    ProposalOutcome,
    RestTraceSource,
    RestTraceSourceConfig,
    ThreeSetEvaluation,
    ToolContractSummary,
    TraceCase,
    extract_json_object,
    run_shadow_probe_tool_call,
    strip_think_blocks,
    summarize_proposal_outcome,
)
from tidaltolabs.agent_evolve import trace_source as trace_source_mod
from tidaltolabs.agent_evolve._summary_helpers import (
    attach_replay_stats_if_missing,
    build_archive_payloads,
    format_replay_stats_markdown,
    sanitize_replay_stats,
)


def _make_eval(diag_rate: float, reg_rate: float, hold_rate: float) -> ThreeSetEvaluation:
    return ThreeSetEvaluation(
        diag=EvalSetSummary(name="diag", pass_rate=diag_rate, sample_size=10, passed_count=int(diag_rate * 10)),
        regression=EvalSetSummary(
            name="regression", pass_rate=reg_rate, sample_size=10, passed_count=int(reg_rate * 10)
        ),
        holdout=EvalSetSummary(name="holdout", pass_rate=hold_rate, sample_size=10, passed_count=int(hold_rate * 10)),
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        cost_usd=0.001,
    )


# ---------------------------------------------------------------------------
# P0-1: strip_think_blocks & extract_json_object
# ---------------------------------------------------------------------------


def test_strip_think_blocks_drop_unclosed_flag() -> None:
    """`drop_unclosed=False` 仅剥离已闭合思考块并保留末尾未闭合 `<think>` 片段。"""
    sample = '<think>draft</think>\n{"rule":"严禁 <think> 块"}'
    assert strip_think_blocks(sample, drop_unclosed=False) == '{"rule":"严禁 <think> 块"}'
    assert strip_think_blocks(sample) == '{"rule":"严禁'

    nested_unclosed = "<think>outer<think>inner</think>tail"
    assert strip_think_blocks(nested_unclosed, drop_unclosed=False) == nested_unclosed
    assert strip_think_blocks(nested_unclosed, drop_unclosed=True) == ""

    assert strip_think_blocks("<think>done</think>clean") == "clean"
    assert strip_think_blocks("") == ""


def test_extract_json_object_think_literal_edge_cases() -> None:
    """验证四段提取策略兼顾 `<think>` 字面量保留与前置/尾部草稿阻断。"""
    # 1. 空或纯空白直接报错
    with pytest.raises(ValueError, match="为空"):
        extract_json_object("")
    with pytest.raises(ValueError, match="为空"):
        extract_json_object("   \n\t  ")

    # 2. Path 1: 顶层 JSON 含未闭合或闭合 <think>
    assert extract_json_object('{"rule": "严禁输出 <think> 块", "ok": true}') == {
        "rule": "严禁输出 <think> 块",
        "ok": True,
    }
    assert extract_json_object('{"note": "<think>字面量</think>"}') == {"note": "<think>字面量</think>"}

    # 3. Path 2: 原始代码围栏内部含未闭合或闭合 <think>
    fenced_unclosed = '说明文本\n```json\n{"rule": "no <think> allowed"}\n```\n'
    assert extract_json_object(fenced_unclosed) == {"rule": "no <think> allowed"}
    fenced_closed = '```json\n{"rule": "<think>keep</think>"}\n```'
    assert extract_json_object(fenced_closed) == {"rule": "<think>keep</think>"}

    # 4. 前置闭合 <think> 内草稿围栏绝不被误提，后置合法 JSON 含 <think> 字面量完整保留
    draft_then_raw = (
        '<think>\n```json\n{"draft": true}\n```\n</think>\n'
        '{"rule": "严禁 <think> 块", "final": 1}'
    )
    assert extract_json_object(draft_then_raw) == {"rule": "严禁 <think> 块", "final": 1}

    draft_then_fenced = (
        '<think>\n```json\n{"draft": true}\n```\n</think>\n'
        '结论：\n```json\n{"rule": "filter <think> tags", "final": 2}\n```'
    )
    assert extract_json_object(draft_then_fenced) == {"rule": "filter <think> tags", "final": 2}

    # 5. 真正未闭合尾部 <think> 内部 JSON 绝不泄漏
    assert extract_json_object('前文 {"ok": 1} <think>{"leak": 2}') == {"ok": 1}
    assert extract_json_object('```json\n{"ok": 2}\n```\n<think>{"leak": 3}') == {"ok": 2}
    with pytest.raises(ValueError):
        extract_json_object('<think>{"leak": 99}')

    # 6. 顶层非 dict 数组立即拒绝（含前置思考块剥离后与围栏内数组）
    with pytest.raises(ValueError, match="dict"):
        extract_json_object("[1, 2, 3]")
    with pytest.raises(ValueError, match="dict"):
        extract_json_object("<think>draft</think>\n[1, 2]")
    with pytest.raises(ValueError, match="dict"):
        extract_json_object("```json\n[1, 2]\n```")

    # 7. 无合法 JSON 对象时抛出 ValueError
    with pytest.raises(ValueError, match="未能从模型输出中提取合法 JSON 对象"):
        extract_json_object("plain text without json")
    with pytest.raises(ValueError, match="未能从模型输出中提取合法 JSON 对象"):
        extract_json_object("<think>draft</think> plain {broken")


# ---------------------------------------------------------------------------
# P1-1: OpenAiCompatEvolveClient 增强
# ---------------------------------------------------------------------------


def test_openai_compat_config_service_tier_validation() -> None:
    """`service_tier` 若显式指定则必须为非空白字符串。"""
    cfg = OpenAiCompatConfig(base_url="https://llm.internal.example", model="m1", service_tier=" flex ")
    assert cfg.service_tier == " flex "
    with pytest.raises(ValueError, match="service_tier"):
        OpenAiCompatConfig(base_url="https://llm.internal.example", model="m1", service_tier="   ")
    with pytest.raises(ValueError, match="service_tier"):
        OpenAiCompatConfig(
            base_url="https://llm.internal.example",
            model="m1",
            service_tier=123,  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_openai_compat_sse_reasoning_finish_and_service_tier() -> None:
    """验证 SSE 聚合 `reasoning_content`（含片段列表）、`finish_reason` 抗覆盖与 `service_tier` 透传。"""
    captured_payloads: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        if len(captured_payloads) == 1:
            sse_lines = [
                'data: {"model":"m-r1","choices":[{"delta":{"reasoning_content":"先分析"}}]}',
                'data: {"choices":[{"delta":{"reasoning_content":["，再",{"type":"text","text":"输出"},123]}}]}',
                'data: {"choices":[{"delta":{"content":[{"text":"{"},{"text":"\\"a\\":1}"}]}}]}',
                'data: {"choices":[{"delta":{},"finish_reason":"length"}]}',
                'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}}',
                "data: [DONE]",
            ]
        else:
            sse_lines = [
                'data: {"model":"m-r2","choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}',
                'data: {"choices":[{"delta":{},"finish_reason":null}]}',
                'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}',
                "data: [DONE]",
            ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=("\n\n".join(sse_lines) + "\n\n").encode("utf-8"),
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="https://llm.internal.example", transport=transport) as http_client:
        client_with_tier = OpenAiCompatEvolveClient(
            OpenAiCompatConfig(base_url="https://llm.internal.example", model="m-r1", service_tier=" flex "),
            client=http_client,
        )
        resp1 = await client_with_tier.complete([{"role": "user", "content": "hi"}])
        assert captured_payloads[0]["service_tier"] == "flex"
        assert resp1.reasoning_content == "先分析，再输出"
        assert resp1.content == '{"a":1}'
        assert resp1.finish_reason == "length"
        assert resp1.is_length_truncated is True
        assert resp1.usage.total_tokens == 30
        assert resp1.model == "m-r1"

        client_no_tier = OpenAiCompatEvolveClient(
            OpenAiCompatConfig(base_url="https://llm.internal.example", model="m-r2"),
            client=http_client,
        )
        resp2 = await client_no_tier.complete([{"role": "user", "content": "hi2"}])
        assert "service_tier" not in captured_payloads[1]
        assert resp2.content == "done"
        assert resp2.reasoning_content == ""
        assert resp2.finish_reason == "stop"
        assert resp2.is_length_truncated is False


@pytest.mark.asyncio
async def test_openai_compat_non_stream_json_fallback_and_size_limit() -> None:
    """非流式 `application/json` 容错路径须完整提取字段并严守 `max_response_bytes`。"""
    mode = {"case": "ok"}

    async def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        if mode["case"] == "ok":
            body = {
                "model": "m-json",
                "choices": [
                    {
                        "message": {
                            "content": [{"type": "text", "text": "hello"}],
                            "reasoning_content": "thought",
                        },
                        "finish_reason": "length",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 8, "total_tokens": 13},
            }
            return httpx.Response(200, headers={"content-type": "application/json"}, json=body)
        if mode["case"] == "array":
            return httpx.Response(200, headers={"content-type": "application/json"}, json=[1, 2])
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=b'{"choices":[{"message":{"content":"' + b"x" * 200 + b'"}}]}',
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="https://llm.internal.example", transport=transport) as http_client:
        client = OpenAiCompatEvolveClient(
            OpenAiCompatConfig(
                base_url="https://llm.internal.example",
                model="m-json",
                max_response_bytes=64,
            ),
            client=http_client,
        )
        # 先验证超限拒绝
        mode["case"] = "big"
        with pytest.raises(ValueError, match="max_response_bytes"):
            await client.complete([{"role": "user", "content": "big"}])

        # 非对象 JSON 拒绝
        mode["case"] = "array"
        with pytest.raises(ValueError, match="object"):
            await client.complete([{"role": "user", "content": "arr"}])

    async with httpx.AsyncClient(base_url="https://llm.internal.example", transport=transport) as http_client:
        mode["case"] = "ok"
        client_ok = OpenAiCompatEvolveClient(
            OpenAiCompatConfig(base_url="https://llm.internal.example", model="m-json"),
            client=http_client,
        )
        resp = await client_ok.complete([{"role": "user", "content": "ok"}])
        assert resp.content == "hello"
        assert resp.reasoning_content == "thought"
        assert resp.finish_reason == "length"
        assert resp.is_length_truncated is True
        assert resp.model == "m-json"
        assert resp.usage.total_tokens == 13


# ---------------------------------------------------------------------------
# P1-2: ProbeResult.replay_stats 冻结、自动回填、白名单清洗与归档渲染
# ---------------------------------------------------------------------------


def test_probe_result_replay_stats_frozen_and_validated() -> None:
    """`ProbeResult.replay_stats` 须浅冻结为 `MappingProxyType` 并拒绝非 `Mapping`。"""
    raw = {"hits": 2, "misses": 1}
    probe = ProbeResult(proposal_id="p1", passed_cases=1, total_cases=1, replay_stats=raw)
    assert isinstance(probe.replay_stats, MappingProxyType)
    raw["hits"] = 99
    assert probe.replay_stats["hits"] == 2
    with pytest.raises(TypeError):
        probe.replay_stats["hits"] = 3  # type: ignore[index]

    with pytest.raises(TypeError, match="Mapping"):
        ProbeResult(
            proposal_id="p2",
            passed_cases=1,
            total_cases=1,
            replay_stats=["bad"],  # type: ignore[arg-type]
        )


def test_sanitize_replay_stats_strict_whitelist() -> None:
    """白名单清洗须剔除未知敏感键、拒绝 `bool` 当 `int` 并截断超长串与列表。"""
    raw: dict[str, Any] = {
        "hits": 3,
        "misses": 1,
        "real_handler_calls": 0,
        "fixture_entries": 4,
        "recorded_calls": True,  # bool 须拒收
        "skipped_calls": -1,  # 负数须拒收
        "total_calls": 4,
        "hit_rate": 0.75,
        "offline_only": True,
        "on_miss": "fail_closed",
        "fixture_sha256": "a" * 200,
        "missed_tools": [f"tool_{i}" for i in range(60)] + [123],
        "unique_tools": ["read_kpi", "secret_verdict_marker"],
        # 以下敏感键须全部丢弃
        "args": {"password": "123"},
        "result_text": "raw sql rows",
        "sql": "SELECT * FROM users",
    }
    cleaned = sanitize_replay_stats(raw, markers=("secret_verdict_marker",))
    assert cleaned["hits"] == 3
    assert cleaned["misses"] == 1
    assert cleaned["real_handler_calls"] == 0
    assert cleaned["fixture_entries"] == 4
    assert cleaned["total_calls"] == 4
    assert cleaned["hit_rate"] == 0.75
    assert cleaned["offline_only"] is True
    assert cleaned["on_miss"] == "fail_closed"
    assert len(cleaned["fixture_sha256"]) == 128
    assert len(cleaned["missed_tools"]) == 50
    assert "recorded_calls" not in cleaned
    assert "skipped_calls" not in cleaned
    assert "args" not in cleaned
    assert "result_text" not in cleaned
    assert "sql" not in cleaned
    assert "secret_verdict_marker" not in " ".join(cleaned["unique_tools"])

    # 非有限 hit_rate 与字符串冒充列表须忽略
    bad = sanitize_replay_stats(
        {"hit_rate": float("nan"), "offline_only": 1, "missed_tools": "not_a_list"}
    )
    assert bad == {}
    assert sanitize_replay_stats({"hit_rate": float("inf")}) == {}
    assert sanitize_replay_stats({"hit_rate": True}) == {}


def test_summarize_outcome_omits_replay_stats_when_absent() -> None:
    """缺省 `replay_stats` 时不得写入该键，保持与 v1.3.1 零 diff。"""
    outcome_empty = ProposalOutcome(proposal_id="p_none", dimension="INV", status="rejected_validation")
    assert "replay_stats" not in summarize_proposal_outcome(outcome_empty)

    probe_only_bad = ProbeResult(
        proposal_id="p_bad",
        passed_cases=1,
        total_cases=1,
        replay_stats={"raw_args": {"secret": "x"}},
    )
    outcome_bad = ProposalOutcome(
        proposal_id="p_bad",
        dimension="INV",
        status="rejected_validation",
        probe=probe_only_bad,
    )
    assert "replay_stats" not in summarize_proposal_outcome(outcome_bad)
    assert format_replay_stats_markdown((outcome_empty, outcome_bad)) == []

    # 已有 replay_stats 时 attach 不覆盖
    fixture = ToolReplayFixture(entries=())
    interceptor = ToolRecordReplayInterceptor(fixture)
    preset = ProbeResult(proposal_id="p_pre", passed_cases=1, total_cases=1, replay_stats={"hits": 9})
    assert attach_replay_stats_if_missing(preset, interceptor, fixture_entries=5) is preset

    # 仅含非核心白名单字段时 markdown 兜底展示
    probe_misc = ProbeResult(
        proposal_id="p_misc",
        passed_cases=1,
        total_cases=1,
        replay_stats={"hit_rate": 0.5, "offline_only": True},
    )
    misc_md = "\n".join(
        format_replay_stats_markdown(
            (ProposalOutcome(proposal_id="p_misc", dimension="DOM", status="accepted", probe=probe_misc),)
        )
    )
    assert "## 离线录播回放统计" in misc_md
    assert "hit_rate=0.5" in misc_md


class _ReplayTarget:
    def __init__(self) -> None:
        self.runtime_key = "rt_v132"
        self.app_version = "1.3.2"
        self.app_base_commit = "abc123def456"
        self.tool_registry = ToolRegistry()

        async def _read(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
            _ = (args, ctx)
            return ToolResult(ok=True, text="real-output")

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
        replay_interceptor: ToolRecordReplayInterceptor | None = None,
    ) -> ProbeResult:
        _ = (bundle, cases)
        ctx = AgentContext(
            user_id="u1",
            username="u1",
            mode="default",
            principal=None,
            conversation_uid="s1",
            run_id="r1",
            llm=None,
        )
        # 第一次命中录播夹具，第二次未命中（触发 missed_tools）
        await run_shadow_probe_tool_call(
            shadow_interceptor,
            self.tool_registry,
            ToolCallRequest(call_id="c1", name="read_kpi", arguments={"metric": "gmv"}),
            self.mode_spec,
            ctx,
            replay_interceptor=replay_interceptor,
        )
        await run_shadow_probe_tool_call(
            shadow_interceptor,
            self.tool_registry,
            ToolCallRequest(call_id="c2", name="read_kpi", arguments={"metric": "dau"}),
            self.mode_spec,
            ctx,
            replay_interceptor=replay_interceptor,
        )
        # 返回 replay_stats=None，验证引擎自动回填 stats_dict() + fixture_entries
        return ProbeResult(proposal_id=proposal_id, passed_cases=1, total_cases=1)

    async def evaluate_three_sets(
        self,
        bundle: HarnessBundle,
        *,
        diag_cases: Sequence[TraceCase],
    ) -> ThreeSetEvaluation:
        _ = diag_cases
        if "improved" in bundle.system_prompts.get("system_0", ""):
            return _make_eval(0.9, 0.9, 0.9)
        return _make_eval(0.6, 0.8, 0.6)


class _SingleWinnerGenerator:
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
        if dimension != "INV":
            return None
        return EvolveProposal(
            proposal_id="inv_replay_win",
            dimension="INV",
            bundle=HarnessBundle(
                system_prompts={"system_0": "improved prompt read_kpi"},
                surface_paths=("surface/prompt.md",),
                tool_refs=("read_kpi",),
            ),
            rationale="验证录播统计透传",
        )


@pytest.mark.asyncio
async def test_engine_attaches_replay_stats_and_archives_safely(tmp_path: Path) -> None:
    """引擎须自动回填 `replay_interceptor.stats_dict()` 并安全写入归档且通过 `verify()`。"""
    target = _ReplayTarget()
    workspace = EpochGitWorkspace(tmp_path / "ws", runtime_key=target.runtime_key)
    library = ExperienceLibrary(workspace.persistent_dir / "library", target.runtime_key)
    fixture = ToolReplayFixture(
        entries=(
            ToolReplayEntry(
                tool_name="read_kpi",
                args_digest=ToolReplayFixture.canonical_args_digest("read_kpi", {"metric": "gmv"}),
                result_text="cached-gmv-100",
                ok=True,
            ),
        )
    )
    engine = EvolveEngine(
        target,
        workspace,
        library,
        _SingleWinnerGenerator(),
        config=EvolveConfig(
            gate_config=ThreeSetGateConfig(diag_min_delta=0.1, diag_require_improvement=True, min_holdout_samples=10),
            replay_fixture=fixture,
            replay_on_miss="fail_closed",
        ),
    )
    result = await engine.run_round(
        (TraceCase(case_id="c1", runtime_key=target.runtime_key, user_message="gmv"),),
        checkpoint_id="ckpt_v132",
    )
    assert result.decision == "PROMOTE_CANDIDATE"
    assert result.archive_result is not None
    archiver = CheckpointArchiver(leak_globs=target.surface_spec.leak_globs)
    assert archiver.verify(result.archive_result.archive_path).ok is True

    winner_outcome = result.outcomes[0]
    assert winner_outcome.probe is not None
    assert isinstance(winner_outcome.probe.replay_stats, MappingProxyType)
    assert winner_outcome.probe.replay_stats["hits"] == 1
    assert winner_outcome.probe.replay_stats["misses"] == 1
    assert winner_outcome.probe.replay_stats["missed_tools"] == ["read_kpi"]
    assert winner_outcome.probe.replay_stats["fixture_entries"] == 1

    with tarfile.open(result.archive_result.archive_path, "r:gz") as tf:
        eval_report = json.loads(tf.extractfile("eval_report.json").read().decode("utf-8"))  # type: ignore[union-attr]
        evidence_md = tf.extractfile("EVIDENCE.md").read().decode("utf-8")  # type: ignore[union-attr]

    assert eval_report["replay_stats"]["hits"] == 1
    assert eval_report["replay_stats"]["misses"] == 1
    assert eval_report["replay_stats"]["fixture_entries"] == 1
    assert eval_report["outcomes"][0]["replay_stats"]["missed_tools"] == ["read_kpi"]
    assert "## 离线录播回放统计" in evidence_md
    assert "inv_replay_win" in evidence_md
    assert "hits=1" in evidence_md
    assert "misses=1" in evidence_md
    assert "fixture_entries=1" in evidence_md
    assert "read_kpi" in evidence_md

    # 额外直接验证 build_archive_payloads 会剥离未知敏感键
    assert winner_outcome.gate_verdict is not None
    dirty_probe = ProbeResult(
        proposal_id="inv_dirty",
        passed_cases=1,
        total_cases=1,
        replay_stats={
            "hits": 2,
            "real_handler_calls": 0,
            "args": {"token": "DO_NOT_LEAK"},
            "result_text": "SENSITIVE_OUTPUT",
        },
    )
    dirty_outcome = ProposalOutcome(
        proposal_id="inv_dirty",
        dimension="INV",
        status="accepted",
        probe=dirty_probe,
        evaluation=_make_eval(0.9, 0.9, 0.9),
        gate_verdict=winner_outcome.gate_verdict,
    )
    dirty_report, dirty_md = build_archive_payloads(
        checkpoint_id="ckpt_dirty",
        runtime_key="rt_v132",
        epoch_id="ep1",
        dimension="INV",
        proposal_id="inv_dirty",
        rationale="test",
        outcome=dirty_outcome,
        outcomes=(dirty_outcome,),
        baseline_eval=_make_eval(0.6, 0.8, 0.6),
        selected_eval=_make_eval(0.9, 0.9, 0.9),
        best_candidate_eval=_make_eval(0.9, 0.9, 0.9),
        budget_snapshot=result.budget_snapshot,
    )
    assert "DO_NOT_LEAK" not in json.dumps(dirty_report)
    assert "SENSITIVE_OUTPUT" not in dirty_md
    assert "real_handler_calls=0" in dirty_md


# ---------------------------------------------------------------------------
# P1-3: NETWORK_PRIVACY_TRACE_KEYS
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_network_privacy_trace_keys_export_and_rest_blocking() -> None:
    """`NETWORK_PRIVACY_TRACE_KEYS` 须正确导出且不改变既有常量，并可被 `RestTraceSource` 拦截。"""
    expected = ("ip", "client_ip", "remote_addr", "x_forwarded_for", "user_agent")
    assert NETWORK_PRIVACY_TRACE_KEYS == expected
    assert trace_source_mod.NETWORK_PRIVACY_TRACE_KEYS == expected
    assert "NETWORK_PRIVACY_TRACE_KEYS" in trace_source_mod.__all__
    assert "NETWORK_PRIVACY_TRACE_KEYS" in agent_evolve.__all__
    for key in expected:
        assert key not in DEFAULT_SENSITIVE_TRACE_KEYS
        assert key not in SQL_BI_FORBIDDEN_TRACE_KEYS

    async def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "case_id": "c_ip",
                        "runtime_key": "rt_priv",
                        "user_message": "hello",
                        "metadata": {
                            "x-forwarded-for": "203.0.113.10",
                            "clientIp": "198.51.100.7",
                        },
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="https://internal.example", transport=transport) as http_client:
        src = RestTraceSource(
            RestTraceSourceConfig(
                base_url="https://internal.example",
                runtime_key="rt_priv",
                auth_token="tok",
                forbidden_keys=(*DEFAULT_SENSITIVE_TRACE_KEYS, *NETWORK_PRIVACY_TRACE_KEYS),
            ),
            client=http_client,
        )
        with pytest.raises(LeakageError) as exc_info:
            await src.fetch_page()
        msg = str(exc_info.value)
        assert "203.0.113.10" not in msg
        assert "198.51.100.7" not in msg
        matched_markers = {f.marker for f in exc_info.value.findings}
        assert "forbidden_key:x-forwarded-for" in matched_markers
        assert "forbidden_key:clientIp" in matched_markers
