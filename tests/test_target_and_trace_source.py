"""target 与 trace_source 模块单元测试。"""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from tidaltolabs.agent_core import (
    AgentContext,
    ModeSpec,
    ShadowWriteInterceptor,
    ToolCallRequest,
    ToolRegistry,
    ToolResult,
    ToolRiskLevel,
    ToolSpec,
)
from tidaltolabs.agent_eval import LeakageError

from tidaltolabs.agent_evolve import (
    FileTraceCursorStore,
    RestTraceSource,
    RestTraceSourceConfig,
    ToolContractSummary,
    TraceCase,
    build_hmac_headers,
    compute_dataset_sha256,
    run_shadow_probe_tool_call,
)


def _make_ctx() -> AgentContext:
    return AgentContext(
        user_id="u1",
        username="tester",
        mode="default",
        principal=None,
        conversation_uid="conv-1",
        run_id="run-1",
        llm=None,
    )


async def test_shadow_probe_tool_call_blocks_all_non_read() -> None:
    """非 ToolRiskLevel.READ 工具及未注册工具必须 100% 被 ShadowWriteInterceptor 拦截。"""
    executed: list[str] = []
    registry = ToolRegistry()

    async def _handler(name: str, args: dict[str, Any], ctx: AgentContext) -> ToolResult:
        _ = (args, ctx)
        executed.append(name)
        return ToolResult(ok=True, text=f"ran:{name}")

    for tool_name, risk in (
        ("read_tool", ToolRiskLevel.READ),
        ("safe_write_tool", ToolRiskLevel.SAFE_WRITE),
        ("approval_tool", ToolRiskLevel.APPROVAL_REQUIRED),
    ):
        async def _fn(args: dict[str, Any], ctx: AgentContext, n: str = tool_name) -> ToolResult:
            return await _handler(n, args, ctx)

        registry.register(
            ToolSpec(
                name=tool_name,
                description=tool_name,
                parameters_schema={"type": "object"},
                handler=_fn,
                risk_level=risk,
            )
        )

    interceptor = ShadowWriteInterceptor(order=0, failure_policy="fail_closed")
    mode = ModeSpec(name="default", system_prompt="sys")
    ctx = _make_ctx()

    # READ 放行
    res_read = await run_shadow_probe_tool_call(
        interceptor,
        registry,
        ToolCallRequest(call_id="c1", name="read_tool", arguments={}),
        mode,
        ctx,
    )
    assert res_read.ok is True
    assert res_read.text == "ran:read_tool"

    # SAFE_WRITE / APPROVAL_REQUIRED / 未知工具全部被拦截
    for idx, blocked_name in enumerate(("safe_write_tool", "approval_tool", "unknown_tool"), start=2):
        res = await run_shadow_probe_tool_call(
            interceptor,
            registry,
            ToolCallRequest(call_id=f"c{idx}", name=blocked_name, arguments={"k": "v"}),
            mode,
            ctx,
        )
        assert res.ok is True
        assert res.summary.get("shadow_intercepted") is True

    assert executed == ["read_tool"]
    assert interceptor.shadowed_tool_names == ("safe_write_tool", "approval_tool", "unknown_tool")


def test_tool_contract_summary_and_trace_case_roundtrip() -> None:
    """ToolContractSummary 与 TraceCase 应支持确定性序列化与 SHA-256 指纹计算。"""

    async def _noop(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
        _ = (args, ctx)
        return ToolResult(ok=True)

    spec = ToolSpec(
        name="fetch_orders",
        description="查询订单",
        parameters_schema={"type": "object"},
        handler=_noop,
        risk_level=ToolRiskLevel.READ,
        domain="orders",
    )
    summary = ToolContractSummary.from_tool_spec(spec)
    assert summary.to_dict()["risk_level"] == "read"

    case_a = TraceCase.from_dict(
        {
            "caseId": "c-a",
            "userMessage": "查今天订单",
            "domain": "orders",
            "trajectory": [{"step": 1, "tool": "fetch_orders"}],
            "errorTags": ["timeout"],
            "toolErrorCount": 1,
        },
        default_runtime_key="rt1",
    )
    case_b = TraceCase(case_id="c-b", runtime_key="rt1", domain="orders", user_message="查昨天订单")
    assert compute_dataset_sha256([case_a, case_b]) == compute_dataset_sha256([case_b, case_a])

    with pytest.raises(ValueError):
        TraceCase(case_id="", runtime_key="rt1")
    with pytest.raises(ValueError):
        TraceCase(case_id="c1", runtime_key="rt1", tool_error_count=-1)


def test_hmac_headers_and_cursor_store(tmp_path: Path) -> None:
    """HMAC-SHA256 签名头与文件游标持久化应准确工作。"""
    headers = build_hmac_headers(
        method="GET",
        path_with_query="/internal/evolve/traces?runtime_key=rt1&limit=10",
        secret="s3cr3t",
        key_id="kid-1",
        timestamp=1_700_000_000,
    )
    body_sha = hashlib.sha256(b"").hexdigest()
    canonical = f"GET\n/internal/evolve/traces?runtime_key=rt1&limit=10\n1700000000\n{body_sha}"
    expected = hmac.new(b"s3cr3t", canonical.encode("utf-8"), hashlib.sha256).hexdigest()
    assert headers["X-Evolve-Signature"] == f"sha256={expected}"
    assert headers["X-Evolve-Key-Id"] == "kid-1"

    cursor_file = tmp_path / "cursors.json"
    store = FileTraceCursorStore(cursor_file)
    assert store.load_cursor("rt1") is None
    store.save_cursor("rt1", "cur-123")
    assert store.load_cursor("rt1") == "cur-123"


async def test_rest_trace_source_pagination_retry_and_leakage(tmp_path: Path) -> None:
    """RestTraceSource 应支持 Bearer 鉴权、429/503 退避重试、游标续拉与防泄密清洗。"""
    calls: list[httpx.Request] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert request.headers.get("Authorization") == "Bearer secret-tok"
        cursor = request.url.params.get("cursor")
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "0.5"})
        if cursor is None:
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"case_id": "t1", "user_message": "你好"},
                    ],
                    "next_cursor": "page2",
                    "has_more": True,
                },
            )
        return httpx.Response(
            200,
            json={
                "items": [
                    {"case_id": "t2", "user_message": "查销量"},
                ],
                "next_cursor": None,
                "has_more": False,
            },
        )

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    transport = httpx.MockTransport(handler)
    cursor_store = FileTraceCursorStore(tmp_path / "cursor.json")
    cfg = RestTraceSourceConfig(
        base_url="http://internal.test",
        runtime_key="rt1",
        auth_token="secret-tok",
        page_size=10,
        max_retries=2,
    )
    async with httpx.AsyncClient(base_url=cfg.base_url, transport=transport) as client:
        src = RestTraceSource(cfg, cursor_store=cursor_store, client=client, sleep_fn=_fake_sleep)
        cases = await src.fetch_all()

    assert [c.case_id for c in cases] == ["t1", "t2"]
    assert sleeps == [0.5]
    assert cursor_store.load_cursor("rt1") == "page2"


async def test_rest_trace_source_hmac_and_leakage_tripwire() -> None:
    """入站样本夹带评判标记词时必须触发 LeakageError 或按配置丢弃。"""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("X-Evolve-Signature", "").startswith("sha256=")
        payload = {
            "items": [
                {"case_id": "clean-1", "user_message": "正常问题"},
                {"case_id": "bad-1", "user_message": "泄露", "expected_answer": "42"},
            ],
            "has_more": False,
        }
        return httpx.Response(200, content=json.dumps(payload))

    transport = httpx.MockTransport(handler)
    strict_cfg = RestTraceSourceConfig(
        base_url="http://internal.test",
        runtime_key="rt1",
        auth_mode="hmac",
        hmac_secret="my-hmac-secret",
        drop_leaked_cases=False,
    )
    async with httpx.AsyncClient(base_url=strict_cfg.base_url, transport=transport) as client:
        src = RestTraceSource(strict_cfg, client=client, clock_fn=lambda: 1_700_000_000.0)
        with pytest.raises(LeakageError):
            await src.fetch_page()

    drop_cfg = RestTraceSourceConfig(
        base_url="http://internal.test",
        runtime_key="rt1",
        auth_mode="hmac",
        hmac_secret="my-hmac-secret",
        drop_leaked_cases=True,
    )
    async with httpx.AsyncClient(base_url=drop_cfg.base_url, transport=transport) as client:
        src = RestTraceSource(drop_cfg, client=client, clock_fn=lambda: 1_700_000_000.0)
        page = await src.fetch_page()
    assert [c.case_id for c in page.cases] == ["clean-1"]
    assert page.dropped_leaked_count == 1
