"""v1.4.0 环境变量防泄密、多角色 LLM 路由降档计账与离线克隆回放 Probe 单元测试。"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
import pytest
from tidaltolabs.agent_core import (
    SurfaceSpec,
    ToolCallRequest,
    ToolResult,
    ToolRiskLevel,
)
from tidaltolabs.agent_core.checkpoint import HarnessBundle, ToolReplayEntry, ToolReplayFixture
from tidaltolabs.agent_eval import EvalSetSummary
from tidaltolabs.agent_llm import ChatResponse, EvolveBudgetGuard, TokenUsage

from tidaltolabs.agent_evolve import (
    AgentLlmRouterEvolveAdapter,
    BaseOfflineEvolveTarget,
    EvolveLlmClient,
    EvolveLlmRouter,
    ForbiddenEnvironmentError,
    OfflineReplayProbeRunner,
    OpenAiCompatResponse,
    ProbeLlmSlotConfig,
    StrongLlmSlotConfig,
    ThreeSetEvaluation,
    TraceCase,
    assert_no_forbidden_env,
    extract_sanitized_observation_summary,
    load_evolve_env_config,
)


def test_forbidden_env_zero_value_echo_and_allowed_keys() -> None:
    """违禁环境变量报错严禁回显任何取值，且支持 `allowed_keys` 显式放行。"""
    secret_dsn = "postgres://admin:SUPER_SECRET_PASSWORD_999@db.prod/app"
    secret_custom = "TOP_SECRET_CUSTOM_VAL_888"
    env = {
        "DATABASE_URL": secret_dsn,
        "MY_APP_DB_PASSWORD": secret_custom,
        "EVOLVE_RUNTIME_KEY": "rt_env",
        "EMPTY_IGNORED_DATABASE_URL": "   ",
    }
    with pytest.raises(ForbiddenEnvironmentError) as exc_info:
        assert_no_forbidden_env(env)
    msg = str(exc_info.value)
    assert exc_info.value.forbidden_keys == ("DATABASE_URL", "MY_APP_DB_PASSWORD")
    assert secret_dsn not in msg
    assert secret_custom not in msg
    assert "SUPER_SECRET_PASSWORD_999" not in msg

    # 显式放行后通过
    assert_no_forbidden_env(env, allowed_keys=("DATABASE_URL", "MY_APP_DB_PASSWORD"))

    # load_evolve_env_config 解析强类型配置且敏感字段 repr 脱敏
    settings = load_evolve_env_config(
        {
            "EVOLVE_RUNTIME_KEY": "rt_ok",
            "EVOLVE_AUTH_TOKEN": "tok-never-repr",
            "EVOLVE_STRONG_LLM_BASE_URL": "https://llm.internal",
            "EVOLVE_STRONG_LLM_MODEL": "strong-1",
            "EVOLVE_STRONG_LLM_API_KEY": "sk-never-repr",
            "EVOLVE_UPLOAD_MODE": "multipart",
        }
    )
    assert settings.runtime_key == "rt_ok"
    assert "tok-never-repr" not in repr(settings)
    assert "sk-never-repr" not in repr(settings)


async def test_agent_llm_router_adapter_duck_typing() -> None:
    """验证 `AgentLlmRouterEvolveAdapter` 可鸭子适配 `LlmRouter` 且不硬绑供应商。"""

    class _FakeRoutedChat:
        async def complete(self, messages: Sequence[Any], *, options: Any = None) -> ChatResponse:
            assert len(messages) == 1
            assert options is not None and options.reasoning_effort == "high"
            return ChatResponse(
                content='{"ok": true}',
                thinking="internal",
                finish_reason="stop",
                model="duck-model",
                usage=TokenUsage(prompt_tokens=12, completion_tokens=8, total_tokens=20),
            )

    class _FakeLlmRouter:
        def chat(self, slot: str = "chat.main") -> _FakeRoutedChat:
            assert slot == "evolve.strong"
            return _FakeRoutedChat()

    guard = EvolveBudgetGuard(max_tokens=1000, max_calls=5)
    adapter = AgentLlmRouterEvolveAdapter(_FakeLlmRouter(), slot="evolve.strong", budget_guard=guard)
    assert isinstance(adapter, EvolveLlmClient)
    resp = await adapter.complete(
        [{"role": "user", "content": "hi"}],
        reasoning_effort="high",
        charge_id="duck-1",
    )
    assert resp.content == '{"ok": true}'
    assert resp.reasoning_content == "internal"
    assert guard.snapshot().tokens_used == 20


async def test_llm_router_400_strip_429_backoff_504_downgrade_and_accounting() -> None:
    """验证 HTTP 400 单次剥离、429 尊重 Retry-After、504 单次降档防双计、Probe 0 元与并发原子计账。"""
    sleeps: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    # 1. HTTP 400 单次剥离 response_format 与 stream_options
    calls_400: list[dict[str, Any]] = []

    class _StripClient:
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
            include_stream_options: bool = True,
        ) -> OpenAiCompatResponse:
            _ = (messages, reasoning_effort, temperature, max_tokens, charge_id, cost_usd, budget_guard)
            calls_400.append({"extra": dict(extra_body or {}), "iso": include_stream_options})
            if len(calls_400) == 1:
                raise httpx.HTTPStatusError(
                    "bad req",
                    request=httpx.Request("POST", "https://llm.internal/v1/chat/completions"),
                    response=httpx.Response(400),
                )
            return OpenAiCompatResponse(
                content="ok-400",
                usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150, cached_tokens=20),
                model="m-strong",
            )

    # 2. HTTP 429 指数退避尊重 Retry-After
    calls_429 = 0

    class _Retry429Client:
        async def complete(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> OpenAiCompatResponse:
            nonlocal calls_429
            _ = (messages, kwargs)
            calls_429 += 1
            if calls_429 == 1:
                raise httpx.HTTPStatusError(
                    "rate limit",
                    request=httpx.Request("POST", "https://llm.internal/v1/chat/completions"),
                    response=httpx.Response(429, headers={"Retry-After": "1.5"}),
                )
            return OpenAiCompatResponse(
                content="ok-429",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

    # 3. HTTP 504 单次降档 + 独立 attempt 级 charge_id 防双计
    efforts_504: list[str | None] = []
    cids_504: list[str | None] = []

    class _Downgrade504Client:
        async def complete(
            self,
            messages: Sequence[Mapping[str, Any]],
            *,
            reasoning_effort: str | None = None,
            charge_id: str | None = None,
            **kwargs: Any,
        ) -> OpenAiCompatResponse:
            _ = (messages, kwargs)
            efforts_504.append(reasoning_effort)
            cids_504.append(charge_id)
            if len(efforts_504) == 1:
                raise httpx.HTTPStatusError(
                    "timeout",
                    request=httpx.Request("POST", "https://llm.internal/v1/chat/completions"),
                    response=httpx.Response(504),
                )
            return OpenAiCompatResponse(
                content="ok-504",
                usage=TokenUsage(prompt_tokens=200, completion_tokens=100, total_tokens=300),
                reasoning_effort_used=reasoning_effort,
            )

    # 4. Probe 角色费用固定 0.0
    class _ProbeClient:
        async def complete(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> OpenAiCompatResponse:
            _ = (messages, kwargs)
            return OpenAiCompatResponse(
                content="probe-ok",
                usage=TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
            )

    strong_cfg = StrongLlmSlotConfig(
        base_url="https://llm.internal",
        model="strong-main",
        reasoning_effort="xhigh",
        downgrade_chain=("xhigh", "high"),
        prompt_usd_per_1m=10.0,
        completion_usd_per_1m=30.0,
        cached_usd_per_1m=2.0,
        judge_override=StrongLlmSlotConfig(
            base_url="https://llm.internal",
            model="judge-fast",
            prompt_usd_per_1m=5.0,
            completion_usd_per_1m=15.0,
        ),
    )
    probe_cfg = ProbeLlmSlotConfig(base_url="https://probe.internal", model="local-7b")
    guard = EvolveBudgetGuard(max_tokens=100_000, max_usd=10.0, max_calls=20)
    router = EvolveLlmRouter(
        strong_config=strong_cfg,
        probe_config=probe_cfg,
        budget_guard=guard,
        clients={
            "diagnoser": _StripClient(),
            "judge": _Retry429Client(),
            "proposer": _Downgrade504Client(),
            "probe": _ProbeClient(),
        },
        sleep_fn=_fake_sleep,
    )

    r_diag = await router.complete(
        "diagnoser",
        [{"role": "user", "content": "d"}],
        extra_body={"response_format": {"type": "json_object"}},
        charge_id="diag-1",
    )
    assert r_diag.stripped_params == ("response_format", "stream_options")
    assert calls_400[1]["extra"] == {}
    assert calls_400[1]["iso"] is False
    # 费用：(80/1e6)*10 + (20/1e6)*2 + (50/1e6)*30 = 0.0008 + 0.00004 + 0.0015 = 0.00234
    assert r_diag.cost_usd == pytest.approx(0.00234)

    r_judge = await router.complete("judge", [{"role": "user", "content": "j"}], charge_id="judge-1")
    assert r_judge.content == "ok-429"
    assert sleeps == [1.5]

    r_prop = await router.complete("proposer", [{"role": "user", "content": "p"}], charge_id="prop-1")
    assert efforts_504 == ["xhigh", "high"]
    assert cids_504 == ["prop-1:attempt0", "prop-1:attempt1"]
    assert r_prop.downgraded is True
    assert r_prop.reasoning_effort_used == "high"

    # 重复相同 charge_id 不双计（但不同 attempt 独立计数）
    r_probe = await router.complete("probe", [{"role": "user", "content": "x"}], charge_id="probe-1")
    assert r_probe.cost_usd == 0.0

    # 并发 probe 调用验证 threading.Lock 原子计账
    await asyncio.gather(
        router.complete("probe", [{"role": "user", "content": "a"}], charge_id="probe-c1"),
        router.complete("probe", [{"role": "user", "content": "b"}], charge_id="probe-c2"),
    )
    summary = router.total_usage_summary()
    assert summary["by_role"]["probe"]["cost_usd"] == 0.0
    assert summary["by_role"]["probe"]["calls"] == 3
    assert summary["calls"] == 3 + 2 + 2 + 2  # probe(3) + diag(2) + judge(2) + prop(2)
    assert summary["total_tokens"] == 150 + 15 + 300 + 4500


async def test_offline_replay_probe_runner_dual_dimension_clone() -> None:
    """验证 C96/C97：自动只读阻断桩、real_handler_calls=0、双维克隆各命中 1 次与脱敏摘要。"""
    entry = ToolReplayEntry(
        tool_name="read_kpi",
        args_digest=ToolReplayFixture.canonical_args_digest("read_kpi", {"metric": "gmv"}),
        result_text="gmv=100 expected_answer=leak",
        ok=True,
    )
    fixture = ToolReplayFixture(entries=(entry,))
    runner = OfflineReplayProbeRunner(
        tool_names=("read_kpi",),
        fixture=fixture,
        on_miss="fail_closed",
    )
    case = TraceCase(
        case_id="c1",
        runtime_key="rt_probe",
        trajectory=({"tool_name": "read_kpi", "arguments": {"metric": "gmv"}},),
    )
    bundle = HarnessBundle(system_prompts={"system_0": "p"}, tool_refs=("read_kpi",))

    # INV 与 DOM 并发回放同一夹具，因每次克隆隔离 _consumed，各维度必须均命中 1 次且零真实调用
    res_inv, res_dom = await asyncio.gather(
        runner.run_probe(bundle, (case,), proposal_id="inv-1"),
        runner.run_probe(bundle, (case,), proposal_id="dom-1"),
    )
    for res in (res_inv, res_dom):
        assert res.passed_cases == 1
        assert res.replay_stats is not None
        assert res.replay_stats["hits"] == 1
        assert res.replay_stats["misses"] == 0
        assert res.replay_stats["real_handler_calls"] == 0
        assert res.replay_stats["hit_rate"] == 1.0
        assert len(res.replay_stats["fixture_sha256"]) == 64

    # 脱敏观测摘要自动剥离裁决标记词
    obs = extract_sanitized_observation_summary(ToolResult(ok=True, text="gmv=100 golden_answer=secret"))
    assert "golden_answer" not in obs["text_preview"]
    assert "[verdict_term]" in obs["text_preview"]

    # BaseOfflineEvolveTarget 集成验证
    target = BaseOfflineEvolveTarget(
        runtime_key="rt_probe",
        app_version="1.4.0",
        app_base_commit="abc",
        surface_spec=SurfaceSpec(
            runtime_key="rt_probe",
            always_on_keys=("system_0",),
            read_allowlist=("surface/**",),
            editable_surface=("surface/**",),
            max_risk_ceiling=ToolRiskLevel.READ,
        ),
        base_bundle=bundle,
        tool_names=("read_kpi",),
        fixture=fixture,
        call_planner=lambda b, c: (ToolCallRequest(call_id="1", name="read_kpi", arguments={"metric": "gmv"}),),
        evaluate_fn=lambda b, c: ThreeSetEvaluation(
            diag=EvalSetSummary(name="diag", pass_rate=1.0, sample_size=1, passed_count=1),
            regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=1, passed_count=1),
            holdout=EvalSetSummary(name="holdout", pass_rate=1.0, sample_size=1, passed_count=1),
        ),
    )
    assert len(target.list_tool_contracts()) == 1
    _ = ToolCallRequest
