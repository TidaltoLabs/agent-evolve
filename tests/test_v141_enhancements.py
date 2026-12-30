"""v1.4.1 回归单元测试：F2 空安全 `None != 0`、F3 槽位参数与 URL 归一化、F4 状态解码防护与游标批写、CI 递归边界。"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
import pytest
from tidaltolabs.agent_core import SurfaceSpec, ToolRiskLevel
from tidaltolabs.agent_core.checkpoint import HarnessBundle, ToolReplayFixture
from tidaltolabs.agent_eval import EvalSetSummary, ThreeSetGateVerdict
from tidaltolabs.agent_llm import EvolveBudgetGuard, TokenUsage

from tidaltolabs.agent_evolve import (
    BaseOfflineEvolveTarget,
    EvolveEngine,
    EvolveLlmRouter,
    EvolveProposal,
    EvolveResult,
    EvolveStateDecodeError,
    EvolveWorker,
    InMemoryEpochWorkspace,
    InMemoryEvolveStateStore,
    OfflineThreeSetEvaluator,
    OpenAiCompatConfig,
    OpenAiCompatEvolveClient,
    OpenAiCompatResponse,
    ProbeLlmSlotConfig,
    ProposalOutcome,
    RestEvolveStateStore,
    RestTraceSource,
    RestTraceSourceConfig,
    StateStoreExperienceLibrary,
    StateStoreTracePoolStore,
    StrongLlmSlotConfig,
    ThreeSetEvaluation,
    TraceCase,
    extract_json_object,
    load_evolve_env_config,
    normalize_openai_compat_url,
    pick_best_candidate_eval,
)
from tidaltolabs.agent_evolve._summary_helpers import _select_representative_verdict
from tidaltolabs.agent_evolve.app import _build_default_llm_router

# ---------------------------------------------------------------------------
# F2：严格 None != 0 与全链路空安全
# ---------------------------------------------------------------------------


async def test_f2_empty_and_ungraded_return_none_pass_rate() -> None:
    """空样本集与全 ungraded（Judge 异常）时 pass_rate 严格为 None 而非 0.0。"""

    class _ErrorJudge:
        async def complete(self, *args: Any, **kwargs: Any) -> OpenAiCompatResponse:
            raise RuntimeError("judge unreachable")

    router = EvolveLlmRouter(clients={"judge": _ErrorJudge()})
    evaluator = OfflineThreeSetEvaluator(
        llm_router=router,
        reply_generator=lambda b, c: ("valid answer", "stop"),
        on_judge_error="ungraded",
    )

    empty_sum, empty_out, _, _ = await evaluator.evaluate_set(HarnessBundle(), "diag", ())
    assert empty_out == []
    assert empty_sum.sample_size == 0
    assert empty_sum.passed_count is None
    assert empty_sum.pass_rate is None

    case = TraceCase(case_id="c1", runtime_key="rt_f2", user_message="hello")
    ungraded_sum, ungraded_out, _, _ = await evaluator.evaluate_set(HarnessBundle(), "diag", (case,))
    assert ungraded_out[0].passed is None
    assert ungraded_sum.sample_size == 1
    assert ungraded_sum.passed_count is None
    assert ungraded_sum.pass_rate is None
    assert ungraded_sum.failure_breakdown == {"judge_ungraded": 1}


async def test_r13_p1_2_partial_ungraded_fails_closed_reject_ungraded() -> None:
    """部分样本 ungraded 时严禁从分母剔除，必须返回 pass_rate=None 并触发 ThreeSetGate reject_ungraded。"""
    from tidaltolabs.agent_eval import ThreeSetGate, ThreeSetGateConfig

    class _PartialJudge:
        async def complete(self, *args: Any, **kwargs: Any) -> OpenAiCompatResponse:
            _ = (args, kwargs)
            return OpenAiCompatResponse(
                content=json.dumps({"results": [{"case_id": "c1", "passed": True, "reason": "ok"}]}),
                usage=TokenUsage(),
            )

    router = EvolveLlmRouter(clients={"judge": _PartialJudge()})
    evaluator = OfflineThreeSetEvaluator(
        llm_router=router,
        reply_generator=lambda b, c: ("valid reply", "stop"),
        on_judge_error="ungraded",
    )
    cases = tuple(TraceCase(case_id=f"c{i}", runtime_key="rt_pu", user_message="q") for i in range(1, 6))
    summary, outcomes, _, _ = await evaluator.evaluate_set(HarnessBundle(), "diag", cases)
    assert sum(1 for o in outcomes if o.passed is None) == 4
    assert summary.pass_rate is None
    assert summary.passed_count is None
    assert summary.sample_size == 5
    assert summary.failure_breakdown == {"judge_ungraded": 4}

    gate = ThreeSetGate(ThreeSetGateConfig(min_diag_samples=1, min_regression_samples=1, min_holdout_samples=1))
    base_diag = EvalSetSummary(name="diag", pass_rate=0.6, sample_size=5, passed_count=3)
    same = EvalSetSummary(name="regression", pass_rate=0.8, sample_size=5, passed_count=4)
    hold = EvalSetSummary(name="holdout", pass_rate=0.8, sample_size=5, passed_count=4)
    verdict = gate.evaluate(
        baseline_diag=base_diag,
        candidate_diag=summary,
        baseline_regression=same,
        candidate_regression=same,
        baseline_holdout=hold,
        candidate_holdout=hold,
    )
    assert verdict.passed is False
    assert verdict.status == "reject_ungraded"


def test_f2_pick_best_and_representative_verdict_none_safe() -> None:
    """pick_best_candidate_eval 与 _select_representative_verdict 对 None 严格全序且零 TypeError。"""
    ev_none = ThreeSetEvaluation(
        diag=EvalSetSummary(name="diag", pass_rate=None, sample_size=0, passed_count=None),
        regression=EvalSetSummary(name="regression", pass_rate=None, sample_size=0, passed_count=None),
        holdout=EvalSetSummary(name="holdout", pass_rate=None, sample_size=0, passed_count=None),
    )
    ev_zero = ThreeSetEvaluation(
        diag=EvalSetSummary(name="diag", pass_rate=0.0, sample_size=1, passed_count=0),
        regression=EvalSetSummary(name="regression", pass_rate=0.0, sample_size=1, passed_count=0),
        holdout=EvalSetSummary(name="holdout", pass_rate=0.0, sample_size=1, passed_count=0),
    )
    o_none = ProposalOutcome(proposal_id="p-none", dimension="INV", status="rejected_gate", evaluation=ev_none)
    o_zero = ProposalOutcome(proposal_id="p-zero", dimension="DOM", status="rejected_gate", evaluation=ev_zero)
    assert pick_best_candidate_eval((o_none, o_zero)) is ev_zero
    assert pick_best_candidate_eval((o_none,)) is ev_none

    v_none = ThreeSetGateVerdict(
        passed=False,
        status="rejected",
        checks={"holdout": False},
        deltas={"diag": None, "regression": None, "holdout": None},
        reasons=("ungraded",),
        overfit_suspected=False,
    )
    v_real = ThreeSetGateVerdict(
        passed=False,
        status="rejected",
        checks={"holdout": False},
        deltas={"diag": 0.1, "regression": 0.0, "holdout": -0.2},
        reasons=("drop",),
        overfit_suspected=False,
    )
    result = EvolveResult(
        decision="KEEP_BASE",
        runtime_key="rt_f2",
        epoch_id="ep1",
        dataset_sha256="sha",
        selected_proposal_id=None,
        checkpoint_id=None,
        outcomes=(
            ProposalOutcome(proposal_id="p1", dimension="INV", status="rejected_gate", gate_verdict=v_none),
            ProposalOutcome(proposal_id="p2", dimension="DOM", status="rejected_gate", gate_verdict=v_real),
        ),
        baseline_eval=ev_none,
        selected_eval=ev_none,
        budget_snapshot=EvolveBudgetGuard().snapshot(),
    )
    rep_verdict, overfit = _select_representative_verdict(result)
    assert rep_verdict is v_real
    assert overfit is False


async def test_f2_engine_and_worker_passthrough_none_scores() -> None:
    """Engine 选中含 None delta 提案与 Worker 上报 None 分数时零 TypeError 且不伪造 0.0。"""
    ev_none = ThreeSetEvaluation(
        diag=EvalSetSummary(name="diag", pass_rate=None, sample_size=0, passed_count=None),
        regression=EvalSetSummary(name="regression", pass_rate=None, sample_size=0, passed_count=None),
        holdout=EvalSetSummary(name="holdout", pass_rate=None, sample_size=0, passed_count=None),
    )

    class _NoneTarget(BaseOfflineEvolveTarget):
        async def evaluate_three_sets(
            self,
            bundle: HarnessBundle,
            *,
            diag_cases: Sequence[TraceCase],
        ) -> ThreeSetEvaluation:
            _ = (bundle, diag_cases)
            return ev_none

    class _NoopGen:
        async def generate(self, *args: Any, **kwargs: Any) -> EvolveProposal | None:
            _ = (args, kwargs)
            return None

    spec = SurfaceSpec(
        runtime_key="rt_f2w",
        always_on_keys=("system_0",),
        read_allowlist=("surface/**",),
        editable_surface=("surface/**",),
        max_risk_ceiling=ToolRiskLevel.READ,
    )
    target = _NoneTarget(
        runtime_key="rt_f2w",
        app_version="1.4.1",
        app_base_commit="abc",
        surface_spec=spec,
        base_bundle=HarnessBundle(system_prompts={"system_0": "base"}),
        tool_names=("read_kpi",),
        fixture=ToolReplayFixture(entries=()),
    )
    engine = EvolveEngine(
        target,
        InMemoryEpochWorkspace("rt_f2w"),
        StateStoreExperienceLibrary(InMemoryEvolveStateStore(), "rt_f2w"),
        _NoopGen(),
    )
    events: list[Any] = []
    worker = EvolveWorker(engine, reporter=lambda ev: events.append(ev))
    outcome = await worker.run(evolve_run_id="r-f2", checkpoint_id="ckpt-f2", cases=())
    assert outcome.final_stage == "rejected"
    final_ev = events[-1]
    assert final_ev.diag_score is None
    assert final_ev.regression_score is None
    assert final_ev.holdout_score is None


# ---------------------------------------------------------------------------
# F3：槽位级 max_tokens / temperature / top_p 与 /v1 安全 URL 归一化
# ---------------------------------------------------------------------------


def test_f3_normalize_openai_compat_url_cases() -> None:
    """验证 /v1 去重、反代子路径保留、幂等及非法 '..'/'//' 拒绝。"""
    assert normalize_openai_compat_url("https://llm.internal") == (
        "https://llm.internal",
        "/v1/chat/completions",
    )
    assert normalize_openai_compat_url("https://llm.internal/v1") == (
        "https://llm.internal",
        "/v1/chat/completions",
    )
    assert normalize_openai_compat_url("https://llm.internal/v1/") == (
        "https://llm.internal",
        "/v1/chat/completions",
    )
    assert normalize_openai_compat_url("https://llm.internal/proxy/v1") == (
        "https://llm.internal",
        "/proxy/v1/chat/completions",
    )
    assert normalize_openai_compat_url("https://llm.internal/v1/chat/completions") == (
        "https://llm.internal",
        "/v1/chat/completions",
    )
    assert normalize_openai_compat_url("https://llm.internal/gateway") == (
        "https://llm.internal",
        "/gateway/v1/chat/completions",
    )
    assert normalize_openai_compat_url("https://[::1]:8443/proxy/v1") == (
        "https://[::1]:8443",
        "/proxy/v1/chat/completions",
    )
    assert normalize_openai_compat_url("https://llm.internal/proxy/v1/chat/completions") == (
        "https://llm.internal",
        "/proxy/v1/chat/completions",
    )
    assert normalize_openai_compat_url("https://llm.internal/v1", "/v1") == (
        "https://llm.internal",
        "/v1",
    )
    for bad_base, bad_ep in (
        ("https://llm.internal/v1/../admin", "/v1/chat/completions"),
        ("https://llm.internal/a//b", "/v1/chat/completions"),
        ("https://llm.internal/v1", "/v1/../secret"),
        ("https://llm.internal", "/v1//chat/completions"),
        ("https://llm.internal/v1", "/v1/%2e%2e/admin"),
        ("https://llm.internal/v1", "/v1/%2f/admin"),
        ("https://llm.internal/v1", "/v1/%5c..%5cadmin"),
        ("https://llm.internal/v1/%252e%252e/admin", "/v1/chat/completions"),
    ):
        with pytest.raises(ValueError):
            normalize_openai_compat_url(bad_base, bad_ep)

    cfg = OpenAiCompatConfig(base_url="https://llm.internal/proxy/v1", model="m1")
    assert cfg.resolved_endpoint_path == "/proxy/v1/chat/completions"


async def test_f3_client_uses_normalized_path_without_double_v1() -> None:
    """OpenAiCompatEvolveClient 实发请求路径去重且保持同源校验。"""
    seen_urls: list[str] = []

    async def _handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    cfg = OpenAiCompatConfig(base_url="https://llm.internal/proxy/v1", model="m1")
    async with httpx.AsyncClient(
        base_url="https://llm.internal/proxy/v1",
        transport=httpx.MockTransport(_handler),
    ) as hc:
        client = OpenAiCompatEvolveClient(cfg, client=hc)
        resp = await client.complete([{"role": "user", "content": "hi"}])
    assert resp.content == "ok"
    assert seen_urls == ["https://llm.internal/proxy/v1/chat/completions"]


async def test_f3_slot_defaults_overrides_and_env_loading() -> None:
    """验证各角色 max_tokens/temperature/top_p 回落、显式覆盖、不覆盖 extra_body['top_p'] 与 env 解析。"""
    with pytest.raises(ValueError):
        StrongLlmSlotConfig(base_url="https://llm.internal", model="m", max_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        StrongLlmSlotConfig(base_url="https://llm.internal", model="m", temperature=2.5)
    with pytest.raises(ValueError):
        ProbeLlmSlotConfig(base_url="https://probe.internal", model="m", top_p=0.0)
    with pytest.raises(ValueError):
        ProbeLlmSlotConfig(base_url="https://probe.internal", model="m", max_tokens=0)

    captured: list[dict[str, Any]] = []

    class _RecordingClient:
        async def complete(
            self,
            messages: Sequence[Mapping[str, Any]],
            *,
            reasoning_effort: str | None = None,
            temperature: float | None = None,
            max_tokens: int | None = None,
            extra_body: Mapping[str, Any] | None = None,
            charge_id: str | None = None,
            cost_usd: float | None = None,
            budget_guard: EvolveBudgetGuard | None = None,
        ) -> OpenAiCompatResponse:
            _ = (messages, reasoning_effort, charge_id, cost_usd, budget_guard)
            captured.append(
                {
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "extra_body": dict(extra_body) if extra_body is not None else None,
                }
            )
            return OpenAiCompatResponse(content="ok", usage=TokenUsage())

    settings = load_evolve_env_config(
        {
            "EVOLVE_RUNTIME_KEY": "rt_f3",
            "EVOLVE_STRONG_LLM_BASE_URL": "https://llm.internal/v1",
            "EVOLVE_STRONG_LLM_MODEL": "strong-m",
            "EVOLVE_STRONG_LLM_MAX_TOKENS": "2048",
            "EVOLVE_DIAGNOSER_MAX_TOKENS": "4096",
            "EVOLVE_PROPOSER_MAX_TOKENS": "3072",
            "EVOLVE_JUDGE_MAX_TOKENS": "1024",
            "EVOLVE_PROBE_LLM_BASE_URL": "https://probe.internal/v1",
            "EVOLVE_PROBE_LLM_MODEL": "probe-m",
            "EVOLVE_PROBE_MAX_TOKENS": "512",
            "EVOLVE_PROBE_TEMPERATURE": "0.2",
            "EVOLVE_PROBE_TOP_P": "0.85",
        }
    )
    built = _build_default_llm_router(settings, EvolveBudgetGuard())
    assert built.strong_config is not None
    assert built.strong_config.for_role("diagnoser").max_tokens == 4096
    assert built.strong_config.for_role("proposer").max_tokens == 3072
    assert built.strong_config.for_role("judge").max_tokens == 1024
    assert built.probe_config is not None
    assert built.probe_config.max_tokens == 512
    assert built.probe_config.temperature == pytest.approx(0.2)
    assert built.probe_config.top_p == pytest.approx(0.85)

    router = EvolveLlmRouter(
        strong_config=built.strong_config,
        probe_config=built.probe_config,
        clients={"strong": _RecordingClient(), "probe": _RecordingClient()},
    )
    await router.complete("diagnoser", [{"role": "user", "content": "d"}])
    await router.complete("judge", [{"role": "user", "content": "j"}], max_tokens=256)
    await router.complete("probe", [{"role": "user", "content": "p"}])
    await router.complete(
        "probe",
        [{"role": "user", "content": "p2"}],
        temperature=0.7,
        extra_body={"top_p": 0.5},
    )
    assert captured[0] == {"temperature": None, "max_tokens": 4096, "extra_body": None}
    assert captured[1] == {"temperature": None, "max_tokens": 256, "extra_body": None}
    assert captured[2] == {"temperature": 0.2, "max_tokens": 512, "extra_body": {"top_p": 0.85}}
    assert captured[3] == {"temperature": 0.7, "max_tokens": 512, "extra_body": {"top_p": 0.5}}

    # R13-P2-4：直接入参严格范围校验 & extra_body["top_p"]=None 不下发 null
    with pytest.raises(ValueError):
        await router.complete("probe", [{"role": "user", "content": "x"}], top_p=9.9)
    with pytest.raises(ValueError):
        await router.complete("probe", [{"role": "user", "content": "x"}], temperature=-0.1)
    with pytest.raises(ValueError):
        await router.complete("probe", [{"role": "user", "content": "x"}], max_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await router.complete("probe", [{"role": "user", "content": "x"}], extra_body={"top_p": 1.5})

    bare_router = EvolveLlmRouter(clients={"probe": _RecordingClient()})
    await bare_router.complete("probe", [{"role": "user", "content": "null-tp"}], extra_body={"top_p": None})
    assert captured[-1]["extra_body"] is None


# ---------------------------------------------------------------------------
# F4：EvolveStateDecodeError 与游标批写优化
# ---------------------------------------------------------------------------


async def test_f4_rest_state_store_decode_error_and_no_false_positive() -> None:
    """HTTP 200 HTML/problem+json/错误信封抛 EvolveStateDecodeError，合法对象不误杀。"""
    resp_holder: dict[str, httpx.Response] = {}

    async def _handler(req: httpx.Request) -> httpx.Response:
        _ = req
        return resp_holder["resp"]

    async with httpx.AsyncClient(base_url="https://cp.internal", transport=httpx.MockTransport(_handler)) as hc:
        store = RestEvolveStateStore(base_url="https://cp.internal", auth_token="tok", client=hc)

        for ctype, body in (
            ("text/html; charset=utf-8", b"<html>404</html>"),
            ("application/problem+json", b'{"title":"Not Found","status":404}'),
            ("application/json", b'{"code":404,"message":"not found"}'),
            ("application/json", b'{"code":"ERR","error":"missing"}'),
            ("application/json", b'\xef\xbb\xbf{"code":404,"message":"bom not found"}'),
            ("application/json", b'{"statusCode":404,"message":"missing"}'),
            ("application/json", b'{"status":500,"error":"boom"}'),
            ("application/json", b'{"detail":"not found"}'),
            ("application/x-ndjson", b'{"code":404,"message":"ndjson envelope"}'),
            ("text/plain", b'{"code":404,"message":"plain envelope"}'),
        ):
            resp_holder["resp"] = httpx.Response(200, headers={"Content-Type": ctype}, content=body)
            with pytest.raises(EvolveStateDecodeError) as exc_info:
                await store.get_state("rt", "trace_pool")
            assert exc_info.value.code == "STATE_PAYLOAD_DECODE_ERROR"
            assert exc_info.value.status_code == 502

        # experience_library 单行错误信封同样拦截
        resp_holder["resp"] = httpx.Response(
            200,
            headers={"Content-Type": "application/x-ndjson"},
            content=b'{"status":404,"message":"library missing"}',
        )
        with pytest.raises(EvolveStateDecodeError):
            await store.get_state("rt", "experience_library")

        # JSON 命名空间错误信封同样拦截
        resp_holder["resp"] = httpx.Response(
            200,
            headers={"Content-Type": "application/json"},
            content=b'{"code":404,"detail":"state missing"}',
        )
        with pytest.raises(EvolveStateDecodeError):
            await store.get_state("rt", "trace_cursor")
        with pytest.raises(EvolveStateDecodeError):
            await store.get_state("rt", "epoch_meta")

        # 合法对象即使含扩展键 code/message（同时含预期载荷键）也绝不误杀
        legit_cursor = json.dumps({"rt": {"cursor": "c1"}, "code": "OK", "message": "meta"}).encode("utf-8")
        resp_holder["resp"] = httpx.Response(
            200,
            headers={"Content-Type": "application/json"},
            content=legit_cursor,
        )
        got = await store.get_state("rt", "trace_cursor")
        assert got is not None and got.payload == legit_cursor


async def test_f4_trace_pool_bridge_decode_errors() -> None:
    """StateStoreTracePoolStore 与 StateStoreExperienceLibrary 对 BOM/错误信封/坏 JSON 抛 EvolveStateDecodeError。"""
    store = InMemoryEvolveStateStore()
    pool = StateStoreTracePoolStore(store, "rt_f4")
    lib = StateStoreExperienceLibrary(store, "rt_f4")

    for bad_payload in (
        b'{"code":404,"message":"not found"}',
        b'\xef\xbb\xbf{"code":404,"message":"bom not found"}',
        b'{"case_id":"","code":404,"message":"empty case_id"}',
        b'{\n  "code": 404,\n  "message": "pretty not found"\n}',
        b"not-json",
        b"[1, 2, 3]",
    ):
        await store.put_state("rt_f4", "trace_pool", bad_payload)
        with pytest.raises(EvolveStateDecodeError):
            await pool.load()

    for bad_lib in (
        b'\xef\xbb\xbf{"code":404,"message":"bom lib"}',
        b'{"statusCode":404,"message":"missing lib"}',
        b'{"detail":"missing"}',
        b"not-json",
        b"[1, 2]",
    ):
        await store.put_state("rt_f4", "experience_library", bad_lib)
        with pytest.raises(EvolveStateDecodeError):
            await lib.list_entries()
        with pytest.raises(EvolveStateDecodeError):
            await lib.render_index_markdown()


async def test_f4_cursor_commit_every_pages_and_exception_flush() -> None:
    """cursor_commit_every_pages=3 拉 7 页仅提交 3 次（c3/c6/c7）；中断不丢最后成功页游标且不掩盖原异常。"""
    with pytest.raises(ValueError):
        RestTraceSourceConfig(
            base_url="https://cp.internal",
            runtime_key="rt_c",
            auth_token="tok",
            cursor_commit_every_pages=0,
        )

    committed: list[str | None] = []

    class _MemCursor:
        def load_cursor(self, runtime_key: str, *, tenant_scope: str = "global") -> str | None:
            _ = (runtime_key, tenant_scope)
            return None

        def save_cursor(self, runtime_key: str, cursor: str | None, *, tenant_scope: str = "global") -> None:
            _ = (runtime_key, tenant_scope)
            committed.append(cursor)

    call_idx = {"n": 0}
    fail_on_page: dict[str, int | None] = {"n": None}

    async def _handler(req: httpx.Request) -> httpx.Response:
        _ = req
        call_idx["n"] += 1
        n = call_idx["n"]
        if fail_on_page["n"] == n:
            return httpx.Response(400)
        return httpx.Response(
            200,
            json={
                "items": [{"case_id": f"case-{n}", "runtime_key": "rt_c", "user_message": "u"}],
                "next_cursor": f"c{n}",
                "has_more": n < 7,
            },
        )

    cfg = RestTraceSourceConfig(
        base_url="https://cp.internal",
        runtime_key="rt_c",
        auth_token="tok",
        cursor_commit_every_pages=3,
        max_retries=0,
    )
    async with httpx.AsyncClient(base_url="https://cp.internal", transport=httpx.MockTransport(_handler)) as hc:
        src = RestTraceSource(cfg, cursor_store=_MemCursor(), client=hc)
        cases = await src.fetch_all()
        assert len(cases) == 7
        assert committed == ["c3", "c6", "c7"]

        # 第 5 页异常：保留原 HTTPStatusError，且 finally 落盘最后成功页 c4
        committed.clear()
        call_idx["n"] = 0
        fail_on_page["n"] = 5
        with pytest.raises(httpx.HTTPStatusError):
            await src.fetch_all()
        assert committed == ["c3", "c4"]

        # R13-P2-3a：save_cursor 自身抛错时，finally 不得重复提交同一游标
        fail_on_page["n"] = None
        call_idx["n"] = 0
        save_attempts: list[str | None] = []

        class _FailingCursor:
            def load_cursor(self, runtime_key: str, *, tenant_scope: str = "global") -> str | None:
                _ = (runtime_key, tenant_scope)
                return None

            def save_cursor(self, runtime_key: str, cursor: str | None, *, tenant_scope: str = "global") -> None:
                _ = (runtime_key, tenant_scope)
                save_attempts.append(cursor)
                raise RuntimeError("cursor store down")

        src_fail_save = RestTraceSource(cfg, cursor_store=_FailingCursor(), client=hc)
        with pytest.raises(RuntimeError, match="cursor store down"):
            await src_fail_save.fetch_all()
        assert save_attempts == ["c3"]

        # R13-P2-3b：初始游标预置 seen_cursors，遇同游标立即止环
        loop_calls = {"n": 0}

        async def _dup_handler(req: httpx.Request) -> httpx.Response:
            _ = req
            loop_calls["n"] += 1
            return httpx.Response(
                200,
                json={"items": [], "next_cursor": "dup", "has_more": True},
            )

        async with httpx.AsyncClient(
            base_url="https://cp.internal",
            transport=httpx.MockTransport(_dup_handler),
        ) as dup_hc:
            dup_src = RestTraceSource(cfg, client=dup_hc)
            await dup_src.fetch_all(cursor="dup", persist_cursor=False)
        assert loop_calls["n"] == 1


# ---------------------------------------------------------------------------
# CI 稳定性：低栈深下的 RecursionError 交由线性扫描器
# ---------------------------------------------------------------------------


def test_ci_whole_json_recursion_error_falls_back_to_linear_scanner(monkeypatch: pytest.MonkeyPatch) -> None:
    """当 json.loads 在深度 <= 1000 触发 RecursionError 时，畸形前缀+合法尾对象仍返回尾对象。"""
    import tidaltolabs.agent_evolve._json_scan_helpers as scan_mod

    payload = ('{"x": ' * 300) + "bad" + ("}" * 300) + ' {"ok": 1}'
    old_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(200)
        assert extract_json_object(payload) == {"ok": 1}
        with pytest.raises(ValueError, match="嵌套层级过深"):
            extract_json_object(('{"a": ' * 1200) + "1" + ("}" * 1200))
    finally:
        sys.setrecursionlimit(old_limit)

    # 确定性模拟 Python 3.10/3.11/3.13 栈余量不足时整段 json.loads 抛 RecursionError
    orig_loads = scan_mod.json.loads

    def _mock_loads(s: str, *args: Any, **kwargs: Any) -> Any:
        if s.startswith('{"x": '):
            raise RecursionError("simulated stack overflow")
        return orig_loads(s, *args, **kwargs)

    monkeypatch.setattr(scan_mod.json, "loads", _mock_loads)
    assert extract_json_object(payload) == {"ok": 1}

    # R13-P2-6：围栏内 JSON 深度 <= 1000 触发 RecursionError 同样回落线性扫描器
    fenced_payload = "```json\n" + payload + "\n```"
    assert extract_json_object(fenced_payload) == {"ok": 1}
    with pytest.raises(ValueError, match="嵌套层级过深"):
        extract_json_object("```json\n" + ('{"a": ' * 1200) + "1" + ("}" * 1200) + "\n```")
