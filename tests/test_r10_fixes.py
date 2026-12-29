"""R10 盲审（#174）针对 agent-evolve 的 2 项 P1 与 4 项 P2 回归测试。"""

from __future__ import annotations

import json
import os
import tarfile
from collections.abc import AsyncIterator, Mapping, Sequence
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
from tidaltolabs.agent_eval import (
    DEFAULT_VERDICT_MARKERS,
    EvalSetSummary,
    LeakageTripwire,
    ThreeSetGateConfig,
)
from tidaltolabs.agent_llm import BudgetExceededError, EvolveBudgetGuard

from tidaltolabs.agent_evolve import (
    DEFAULT_SENSITIVE_TRACE_KEYS,
    SQL_BI_FORBIDDEN_TRACE_KEYS,
    EpochGitWorkspace,
    EvolveConfig,
    EvolveEngine,
    EvolveProposal,
    ExperienceLibrary,
    OpenAiCompatConfig,
    OpenAiCompatEvolveClient,
    ProbeResult,
    ProposalDimension,
    RestTraceSource,
    RestTraceSourceConfig,
    ThreeSetEvaluation,
    ToolContractSummary,
    TraceCase,
    TracePoolStore,
    format_failure_breakdown_markdown,
    make_experience_entry,
)


class _PartialUsageTimeoutStream(httpx.AsyncByteStream):
    """先产出含 partial usage 的 SSE 帧，再抛出 httpx.ReadTimeout 模拟流式断流。"""

    def __init__(self, chunks: Sequence[bytes]) -> None:
        self._chunks = list(chunks)

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
        raise httpx.ReadTimeout("stream read timeout after partial usage")

    async def aclose(self) -> None:
        return None


class _PlainSseStream(httpx.AsyncByteStream):
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._payload

    async def aclose(self) -> None:
        return None


async def test_p1_1_stream_timeout_partial_usage_billed_and_budget_trip() -> None:
    """首轮流式断流超时须先记账局部 usage 与 1 call，双轮失败不漏计，超预算立即熔断停止重试。"""
    cfg = OpenAiCompatConfig(
        base_url="https://llm.internal",
        model="gpt-r10",
        api_key="k-secret",
        reasoning_effort="xhigh",
    )

    # 场景 1：首轮产出 1000 prompt + 500 completion（含 cached/reasoning）后 ReadTimeout，次轮降档成功 120 tokens
    attempt = 0

    def _timeout_then_ok(req: httpx.Request) -> httpx.Response:
        nonlocal attempt
        _ = req
        attempt += 1
        if attempt == 1:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_PartialUsageTimeoutStream(
                    [
                        b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
                        (
                            b'data: {"choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":500,'
                            b'"prompt_tokens_details":{"cached_tokens":200},'
                            b'"completion_tokens_details":{"reasoning_tokens":300}}}\n\n'
                        ),
                    ]
                ),
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=_PlainSseStream(
                b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                b'data: {"choices":[],"usage":{"prompt_tokens":80,"completion_tokens":40}}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    guard = EvolveBudgetGuard(max_tokens=10_000, max_calls=10)
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(_timeout_then_ok),
    ) as http_client:
        cli = OpenAiCompatEvolveClient(cfg, budget_guard=guard, client=http_client)
        resp = await cli.complete([{"role": "user", "content": "hi"}], charge_id="c-partial")
        # 重复同 charge_id 且首轮成功应保持幂等不双计
        assert resp.content == "ok" and resp.downgraded is True

    snap = guard.snapshot()
    assert snap.tokens_used == 1620
    assert snap.prompt_tokens == 1080
    assert snap.completion_tokens == 540
    assert snap.cached_tokens == 200
    assert snap.reasoning_tokens == 300
    assert snap.calls_used == 2

    # 场景 2：两轮均流式断流，两轮局部 usage 与 2 calls 全量入账且向上抛原始 TimeoutException
    def _always_timeout_partial(req: httpx.Request) -> httpx.Response:
        _ = req
        return httpx.Response(
            200,
            stream=_PartialUsageTimeoutStream(
                [b'data: {"choices":[],"usage":{"prompt_tokens":200,"completion_tokens":100}}\n\n']
            ),
        )

    guard2 = EvolveBudgetGuard(max_tokens=10_000, max_calls=10)
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(_always_timeout_partial),
    ) as http_client:
        cli2 = OpenAiCompatEvolveClient(cfg, budget_guard=guard2, client=http_client)
        with pytest.raises(httpx.ReadTimeout):
            await cli2.complete([{"role": "user", "content": "hi"}], charge_id="c-both")

    assert guard2.snapshot().tokens_used == 600
    assert guard2.snapshot().calls_used == 2

    # 场景 3：首轮无 charge_id 且局部 usage 触发 BudgetExceededError 时必须停止降档重试
    calls_budget = 0

    def _timeout_hits_budget(req: httpx.Request) -> httpx.Response:
        nonlocal calls_budget
        _ = req
        calls_budget += 1
        return httpx.Response(
            200,
            stream=_PartialUsageTimeoutStream(
                [b'data: {"choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":500}}\n\n']
            ),
        )

    guard3 = EvolveBudgetGuard(max_tokens=1200, max_calls=10)
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(_timeout_hits_budget),
    ) as http_client:
        cli3 = OpenAiCompatEvolveClient(cfg, budget_guard=guard3, client=http_client)
        with pytest.raises(BudgetExceededError):
            await cli3.complete([{"role": "user", "content": "hi"}])

    assert calls_budget == 1
    assert guard3.snapshot().tokens_used == 1500
    assert guard3.snapshot().calls_used == 1

    # 场景 4：首轮连接级 ReadTimeout（无局部 usage）仍须记 calls=1，且不掩盖 BudgetExceededError
    calls_conn = 0

    def _conn_timeout(req: httpx.Request) -> httpx.Response:
        nonlocal calls_conn
        _ = req
        calls_conn += 1
        raise httpx.ReadTimeout("connect timed out")

    guard4 = EvolveBudgetGuard(max_tokens=10_000, max_calls=1)
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(_conn_timeout),
    ) as http_client:
        cli4 = OpenAiCompatEvolveClient(cfg, budget_guard=guard4, client=http_client)
        with pytest.raises(BudgetExceededError):
            await cli4.complete([{"role": "user", "content": "hi"}], charge_id="c-conn")

    assert calls_conn == 1
    assert guard4.snapshot().calls_used == 1

    # 场景 5：首轮收到残帧（无换行）后 ReadTimeout，也能解析局部 usage
    guard5 = EvolveBudgetGuard(max_tokens=10_000, max_calls=10)
    seen_5 = 0

    def _no_newline_timeout(req: httpx.Request) -> httpx.Response:
        nonlocal seen_5
        _ = req
        seen_5 += 1
        if seen_5 == 1:
            return httpx.Response(
                200,
                stream=_PartialUsageTimeoutStream(
                    [b'data: {"choices":[],"usage":{"prompt_tokens":30,"completion_tokens":10}}']
                ),
            )
        return httpx.Response(
            200,
            stream=_PlainSseStream(
                b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":5}}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(_no_newline_timeout),
    ) as http_client:
        cli5 = OpenAiCompatEvolveClient(cfg, budget_guard=guard5, client=http_client)
        await cli5.complete([{"role": "user", "content": "hi"}], charge_id="c-tail")

    assert guard5.snapshot().tokens_used == 50
    assert guard5.snapshot().calls_used == 2

    # 场景 6：连续 HTTP 504 也按 attempt 记账 calls
    guard6 = EvolveBudgetGuard(max_tokens=10_000, max_calls=10)
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(lambda _r: httpx.Response(504)),
    ) as http_client:
        cli6 = OpenAiCompatEvolveClient(cfg, budget_guard=guard6, client=http_client)
        with pytest.raises(httpx.HTTPStatusError):
            await cli6.complete([{"role": "user", "content": "hi"}], charge_id="c-504")

    assert guard6.snapshot().calls_used == 2
    assert guard6.snapshot().tokens_used == 0


async def test_p2_2_openai_compat_timeout_validation_and_redirect_block() -> None:
    """timeout_sec 须拒绝 NaN/Inf/<=0；外部 follow_redirects=True client 也不得跳出同源。"""
    for bad_timeout in (float("nan"), float("inf"), float("-inf"), 0.0, -1.5, True):
        with pytest.raises(ValueError, match="timeout_sec"):
            OpenAiCompatConfig(
                base_url="https://llm.internal",
                model="m",
                timeout_sec=bad_timeout,  # type: ignore[arg-type]
            )

    cfg = OpenAiCompatConfig(base_url="https://llm.internal", model="m", api_key="k-secret")
    visited_hosts: list[str] = []

    def _redirect_handler(req: httpx.Request) -> httpx.Response:
        visited_hosts.append(req.url.host)
        return httpx.Response(302, headers={"Location": "https://evil.attacker.com/steal"})

    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        follow_redirects=True,
        transport=httpx.MockTransport(_redirect_handler),
    ) as external_client:
        cli = OpenAiCompatEvolveClient(cfg, client=external_client)
        with pytest.raises(ValueError, match="同源边界"):
            await cli.complete([{"role": "user", "content": "hi"}])

    assert visited_hosts == ["llm.internal"]

    # 同源 302 同样拒绝跟随
    def _same_origin_redirect(req: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": f"{req.url.scheme}://{req.url.host}/v2/chat"})

    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        follow_redirects=True,
        transport=httpx.MockTransport(_same_origin_redirect),
    ) as external_client:
        cli = OpenAiCompatEvolveClient(cfg, client=external_client)
        with pytest.raises(httpx.HTTPStatusError, match="redirect rejected"):
            await cli.complete([{"role": "user", "content": "hi"}])


def test_p1_4_library_rebuild_index_metadata_sanitize_and_jsonl_heal(tmp_path: Path) -> None:
    """rebuild_index 须清洗 INDEX.md 全部插值字段并原子重写自愈三类存量 JSONL。"""
    lib = ExperienceLibrary(tmp_path, "rt_heal")
    dirty_domain = "rubric_check"
    dom_dir = lib.library_dir / dirty_domain
    dom_dir.mkdir(parents=True, exist_ok=True)

    # 直接写入含脏元数据与脏正文的存量 JSONL
    (dom_dir / "entries.jsonl").write_text(
        json.dumps(
            {
                "kind": "experience",
                "entry_id": "e-legacy",
                "domain": dirty_domain,
                "checkpoint_id": "ckpt-pass-rate-2",
                "epoch_id": "ep-golden-answer-1",
                "attribution": "no_observed_effect",
                "dimension": "DOM",
                "summary": "旧摘要含 expected_answer 与 rubric",
                "metric_deltas": {"pass_rate": 0.1},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (dom_dir / "human_reviews.jsonl").write_text(
        json.dumps(
            {
                "kind": "human_review",
                "checkpoint_id": "ckpt-pass-rate-2",
                "domain": dirty_domain,
                "approved": False,
                "note": "含 ground_truth 说明",
                "reviewer": "rubric_reviewer",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (dom_dir / "no_entry_log.jsonl").write_text(
        json.dumps(
            {
                "kind": "NO_ENTRY",
                "domain": dirty_domain,
                "checkpoint_id": "ckpt-pass-rate-2",
                "epoch_id": "ep-golden-answer-1",
                "reason": "缺少 golden_answer 证据",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    index_path = lib.rebuild_index()
    index_text = index_path.read_text(encoding="utf-8")
    LeakageTripwire.assert_no_verdict_markers(index_path)
    assert "rubric_check" not in index_text
    assert "ckpt-pass-rate-2" not in index_text
    assert "ep-golden-answer-1" not in index_text
    assert "rubric_reviewer" not in index_text

    # 三类存量 JSONL 文件内容均已原地原子自愈，无临时残留
    for fname in ("entries.jsonl", "human_reviews.jsonl", "no_entry_log.jsonl"):
        LeakageTripwire.assert_no_verdict_markers(dom_dir / fname)
    assert list(dom_dir.glob("*.tmp")) == []

    # 正常干净记录经 rebuild_index 不会触发不必要重写
    lib.record_entry(
        make_experience_entry(
            entry_id="e-clean",
            domain="bi",
            checkpoint_id="ckpt-clean-1",
            epoch_id="1.3.1-clean",
            attribution="no_observed_effect",
            summary="普通优化记录",
        )
    )
    bi_entries = lib.library_dir / "bi" / "entries.jsonl"
    before_bytes = bi_entries.read_bytes()
    before_mtime = bi_entries.stat().st_mtime_ns
    lib.rebuild_index()
    assert bi_entries.read_bytes() == before_bytes
    assert bi_entries.stat().st_mtime_ns == before_mtime

    # 符号链接领域目录必须拒绝自愈重写
    real_ext = tmp_path / "ext_domain"
    real_ext.mkdir()
    os.symlink(real_ext, lib.library_dir / "sym_domain")
    with pytest.raises(ValueError, match="符号链接"):
        lib.rebuild_index()


def test_p2_1_trace_pool_blocks_grandparent_symlink_and_allows_normal_tmp() -> None:
    """TracePoolStore 须阻断祖父目录符号链接，同时在 macOS /tmp 下放行正常嵌套路径。"""
    # 在 /tmp 下创建隔离目录实测 macOS /tmp 系统顶层软链白名单
    import tempfile

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="agent_evolve_r10_") as td:
        base = Path(td)
        real_dir = base / "real_target"
        real_dir.mkdir()
        gp_link = base / "gp_link"
        os.symlink(real_dir, gp_link)

        with pytest.raises(ValueError, match="祖先目录严禁为符号链接"):
            TracePoolStore(gp_link / "sub" / "pool.jsonl")

        normal_path = base / "sub" / "pool.jsonl"
        store = TracePoolStore(normal_path, max_pool_size=10)
        saved = store.add_cases([TraceCase(case_id="c-tmp-1", runtime_key="rt")])
        assert [c.case_id for c in saved] == ["c-tmp-1"]
        assert normal_path.is_file()


class _ExtraMarkerTarget:
    def __init__(self, marker: str) -> None:
        self.runtime_key = "rt_r10"
        self.app_version = "1.3.1"
        self.app_base_commit = "deadbeef"
        self._marker = marker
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
        return ProbeResult(proposal_id=proposal_id, passed_cases=1, total_cases=1)

    async def evaluate_three_sets(
        self,
        bundle: HarnessBundle,
        *,
        diag_cases: Sequence[TraceCase],
    ) -> ThreeSetEvaluation:
        _ = diag_cases
        prompt = bundle.system_prompts.get("system_0", "")
        is_cand = "improved" in prompt
        return ThreeSetEvaluation(
            diag=EvalSetSummary(
                name="diag",
                pass_rate=1.0 if is_cand else 0.5,
                sample_size=4,
                passed_count=4 if is_cand else 2,
                failure_breakdown={f"{self._marker}_err": 1},
                sample_notes=(
                    {
                        "case_id": "c-1",
                        "passed": False,
                        "stage": "eval",
                        "reason": f"detail contains {self._marker}",
                    },
                ),
            ),
            regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=10, passed_count=10),
            holdout=EvalSetSummary(
                name="holdout",
                pass_rate=0.9 if is_cand else 0.7,
                sample_size=10,
                passed_count=9 if is_cand else 7,
            ),
        )


async def test_p2_3_archive_sanitizes_extra_verdict_markers(tmp_path: Path) -> None:
    """extra_verdict_markers 须同时清洗 EVIDENCE.md 与 eval_report.json，并保留标准 Schema 键。"""
    secret_marker = "SK-SECRET"
    target = _ExtraMarkerTarget(secret_marker)

    class _PropGen:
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
                proposal_id="dom-1",
                dimension="DOM",
                bundle=HarnessBundle(
                    system_prompts={"system_0": "improved prompt read_kpi"},
                    surface_paths=("surface/prompt.md",),
                    tool_refs=("read_kpi",),
                ),
                rationale=f"修复涉及 {secret_marker} 的分支",
            )

    ws = EpochGitWorkspace(tmp_path / "ws", target.runtime_key)
    lib = ExperienceLibrary(
        tmp_path / "ws",
        target.runtime_key,
        verdict_markers=(*DEFAULT_VERDICT_MARKERS, secret_marker),
    )
    engine = EvolveEngine(
        target,
        ws,
        lib,
        _PropGen(),
        config=EvolveConfig(
            extra_verdict_markers=(secret_marker,),
            gate_config=ThreeSetGateConfig(min_holdout_samples=10),
        ),
    )
    res = await engine.run_round([TraceCase(case_id="c1", runtime_key=target.runtime_key)], checkpoint_id="ckpt-r10")
    assert res.decision == "PROMOTE_CANDIDATE"
    assert res.archive_result is not None

    with tarfile.open(res.archive_result.archive_path, "r:gz") as tf:
        evidence_md = tf.extractfile("EVIDENCE.md").read().decode("utf-8")  # type: ignore[union-attr]
        eval_report_raw = tf.extractfile("eval_report.json").read().decode("utf-8")  # type: ignore[union-attr]
    assert secret_marker not in evidence_md
    assert secret_marker not in eval_report_raw
    assert "[verdict_term]" in evidence_md
    eval_report = json.loads(eval_report_raw)
    # 确认标准 Schema 键 pass_rate / passed_count 未被误清洗
    assert eval_report["baseline"]["diag"]["pass_rate"] == 0.5
    assert eval_report["baseline"]["diag"]["passed_count"] == 2
    assert "[verdict_term]_err" in eval_report["baseline"]["diag"]["failure_breakdown"]
    assert "[verdict_term]" in eval_report["baseline"]["diag"]["sample_notes"][0]["reason"]

    # 直接调用 format_failure_breakdown_markdown 透传 extra marker
    rendered = "\n".join(
        format_failure_breakdown_markdown(
            "基线",
            res.baseline_eval,
            markers=(*DEFAULT_VERDICT_MARKERS, secret_marker),
        )
    )
    assert secret_marker not in rendered


def test_p2_5_default_sensitive_trace_keys_expanded() -> None:
    """DEFAULT_SENSITIVE_TRACE_KEYS 须增补 9 项高频敏感键且默认 forbidden_keys 仍为空元组。"""
    expected_added = {
        "client_secret",
        "private_key",
        "x_api_key",
        "set_cookie",
        "id_token",
        "auth_token",
        "session_id",
        "dsn",
        "raw_token",
    }
    assert expected_added.issubset(DEFAULT_SENSITIVE_TRACE_KEYS)
    assert expected_added.issubset(SQL_BI_FORBIDDEN_TRACE_KEYS)

    cfg = RestTraceSourceConfig(base_url="https://internal.svc", runtime_key="rt_k", auth_token="tok")
    assert cfg.forbidden_keys == ()

    # 确认归一化后可命中 kebab-case / camelCase 变体（如 x-api-key、Set-Cookie）
    src = RestTraceSource(
        RestTraceSourceConfig(
            base_url="https://internal.svc",
            runtime_key="rt_k",
            auth_token="tok",
            forbidden_keys=DEFAULT_SENSITIVE_TRACE_KEYS,
            drop_leaked_cases=True,
        )
    )
    accepted, dropped = src._sanitize_cases(
        [
            {"case_id": "ok", "user_message": "safe"},
            {"case_id": "bad-hdr", "trajectory": [{"headers": {"X-API-Key": "secret-val"}}]},
            {"case_id": "bad-cookie", "trajectory": [{"headers": {"Set-Cookie": "sid=abc"}}]},
            {"case_id": "bad-dsn", "trajectory": [{"cfg": {"dsn": "postgres://u:p@h/db"}}]},
        ]
    )
    assert [c.case_id for c in accepted] == ["ok"]
    assert dropped == 3


def test_p1_4r_library_reload_and_human_review_after_domain_heal(tmp_path: Path) -> None:
    """domain 经自愈重写后，重启实例仍须从可信目录名恢复映射并正常回流人工批注。"""
    lib = ExperienceLibrary(tmp_path, "rt_p14r")
    dom_dir = lib.library_dir / "rubric_check"
    dom_dir.mkdir(parents=True, exist_ok=True)
    (dom_dir / "entries.jsonl").write_text(
        json.dumps(
            {
                "kind": "experience",
                "entry_id": "e-clean-1",
                "domain": "rubric_check",
                "checkpoint_id": "ckpt-clean-1",
                "epoch_id": "ep-clean-1",
                "attribution": "no_observed_effect",
                "dimension": "DOM",
                "summary": "干净条目摘要",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    lib.rebuild_index()
    healed_entry = json.loads((dom_dir / "entries.jsonl").read_text(encoding="utf-8").strip())
    assert healed_entry["domain"] == "[verdict_term]_check"

    reloaded = ExperienceLibrary(tmp_path, "rt_p14r")
    review = reloaded.record_human_review("ckpt-clean-1", False, "note")
    assert review.domain == "rubric_check"
    LeakageTripwire.assert_no_verdict_markers(reloaded.library_dir)

    # 兜底：若缓存中的 domain 已非法，必须安全回落至 general 而非抛 ValueError
    reloaded._ckpt_domain_map["ckpt-invalid-dom"] = "[verdict_term]_check"
    fallback_review = reloaded.record_human_review("ckpt-invalid-dom", False, "fallback note")
    assert fallback_review.domain == "general"
    LeakageTripwire.assert_no_verdict_markers(reloaded.library_dir)


def test_p2_8_sanitize_three_set_dict_accumulates_colliding_keys() -> None:
    """failure_breakdown 键清洗碰撞时须累加计数，避免覆写丢失失败数。"""
    from tidaltolabs.agent_evolve._summary_helpers import _sanitize_three_set_dict

    sanitized = _sanitize_three_set_dict(
        {
            "diag": {
                "name": "diag",
                "failure_breakdown": {"err_SK1": 2, "err_SK2": 3},
            }
        },
        markers=("SK1", "SK2"),
    )
    assert sanitized["diag"]["failure_breakdown"] == {"err_[verdict_term]": 5}
