"""R12 第 1 轮全部 3 项 P0 + 7 项 P1 + 9 项 P2 的 PoC 回归测试。"""

from __future__ import annotations

import gzip
import io
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from tidaltolabs.agent_core import (
    ShadowWriteInterceptor,
    SurfaceSpec,
    ToolResult,
    ToolRiskLevel,
)
from tidaltolabs.agent_core.checkpoint import (
    HarnessBundle,
    ToolRecordReplayInterceptor,
    ToolReplayEntry,
    ToolReplayFixture,
)
from tidaltolabs.agent_eval import EvalSetSummary
from tidaltolabs.agent_llm import EvolveBudgetGuard, TokenUsage

from tidaltolabs.agent_evolve import (
    BaseOfflineEvolveTarget,
    CheckpointArchiveError,
    CheckpointArchiver,
    ControlPlaneClientConfig,
    EvidenceSnapshot,
    EvolveConfig,
    EvolveEngine,
    EvolveEnvSettings,
    EvolveLlmRouter,
    EvolveProposal,
    EvolveStateConflictError,
    EvolveStateError,
    EvolveStateLeakageError,
    EvolveStateTooLargeError,
    EvolveWorker,
    EvolveWorkerApp,
    FileEvolveStateStore,
    ForbiddenEnvironmentError,
    HostControlPlanePorts,
    HostStoragePorts,
    InMemoryArchiveStore,
    InMemoryEpochWorkspace,
    InMemoryEvolveStateStore,
    LlmSurgicalProposalGenerator,
    ObjectStorageEvolveStateStore,
    OfflineReplayProbeRunner,
    OfflineThreeSetEvaluator,
    OpenAiCompatConfig,
    OpenAiCompatEvolveClient,
    OpenAiCompatResponse,
    RestCheckpointPublisher,
    RestEvolveStateStore,
    RestReviewFeedbackSyncer,
    RestStageReporter,
    RestTraceSource,
    RestTraceSourceConfig,
    StateStoreEpochState,
    StateStoreExperienceLibrary,
    StateStoreTraceCursorStore,
    StateStoreTracePoolStore,
    StrongLlmSlotConfig,
    ThreeSetEvaluation,
    TraceCase,
    assert_no_forbidden_env,
    build_evidence_snapshot,
    build_neutral_case_context,
    copy_evolve_state,
    extract_json_object,
    extract_sanitized_observation_summary,
    load_evolve_env_config,
    make_experience_entry,
    scan_state_leak_markers,
)
from tidaltolabs.agent_evolve._state_core import parse_strict_cas_etag


def _sample_archive_files() -> dict[str, bytes]:
    return {
        "manifest.json": json.dumps({"runtime_key": "rt", "checkpoint_id": "ckpt-r12"}).encode("utf-8"),
        "eval_report.json": json.dumps({"ok": True}).encode("utf-8"),
        "EVIDENCE.md": b"# Evidence\n\nclean\n",
        "surface/prompt.md": b"You are helpful.\n",
        "patches/hint.patch": b"",
    }


def _surface_spec(rk: str = "rt_r12") -> SurfaceSpec:
    return SurfaceSpec(
        runtime_key=rk,
        always_on_keys=("system_0",),
        read_allowlist=("surface/**",),
        editable_surface=("surface/**",),
        max_risk_ceiling=ToolRiskLevel.READ,
    )


async def test_p0_1_billing_no_undercount_no_doublecount_and_legacy_compat() -> None:
    """P0-1：共用同一 BudgetGuard 时 12 次 LLM 调用 == router 12 == budget_guard 12，且旧自定义目标仍正常计账。"""
    guard = EvolveBudgetGuard(max_tokens=100_000, max_usd=10.0, max_calls=100)
    strong_cfg = StrongLlmSlotConfig(
        base_url="https://llm.internal",
        model="strong",
        prompt_usd_per_1m=10.0,
        completion_usd_per_1m=10.0,
    )
    seen_judge_cids: list[str | None] = []
    seen_diag_cids: list[str | None] = []
    seen_prop_cids: list[str | None] = []

    class _JudgeClient:
        async def complete(
            self,
            messages: Sequence[Mapping[str, Any]],
            *,
            charge_id: str | None = None,
            **kwargs: Any,
        ) -> OpenAiCompatResponse:
            _ = kwargs
            seen_judge_cids.append(charge_id)
            user_payload = json.loads(str(messages[-1]["content"]))
            results = [{"case_id": it["case_id"], "passed": True, "reason": "ok"} for it in user_payload["items"]]
            return OpenAiCompatResponse(
                content=json.dumps({"results": results}),
                usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
            )

    class _DiagClient:
        async def complete(
            self,
            messages: Sequence[Mapping[str, Any]],
            *,
            charge_id: str | None = None,
            **kwargs: Any,
        ) -> OpenAiCompatResponse:
            _ = (messages, kwargs)
            seen_diag_cids.append(charge_id)
            return OpenAiCompatResponse(
                content='{"root_causes":["rc1"]}',
                usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
            )

    class _PropClient:
        def __init__(self) -> None:
            self._n = 0

        async def complete(
            self,
            messages: Sequence[Mapping[str, Any]],
            *,
            charge_id: str | None = None,
            **kwargs: Any,
        ) -> OpenAiCompatResponse:
            _ = (messages, kwargs)
            seen_prop_cids.append(charge_id)
            self._n += 1
            return OpenAiCompatResponse(
                content=json.dumps(
                    {
                        "proposal_id": f"p-{self._n}",
                        "target_key": "system_0",
                        "rationale": "r",
                        "append_rules": [f"当触发条件{self._n}出现时执行提示{self._n}"],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
            )

    router = EvolveLlmRouter(
        strong_config=strong_cfg,
        budget_guard=guard,
        clients={"judge": _JudgeClient(), "diagnoser": _DiagClient(), "proposer": _PropClient()},
    )
    diag_cases = (TraceCase(case_id="d1", runtime_key="rt_r12", user_message="q1"),)
    reg_cases = (TraceCase(case_id="r1", runtime_key="rt_r12", user_message="q2"),)
    hold_cases = (TraceCase(case_id="h1", runtime_key="rt_r12", user_message="q3"),)

    evaluator = OfflineThreeSetEvaluator(
        llm_router=router,
        reply_generator=lambda b, c: ("valid answer", "stop"),
        regression_cases=reg_cases,
        holdout_cases=hold_cases,
    )
    target = BaseOfflineEvolveTarget(
        runtime_key="rt_r12",
        app_version="1.4.0",
        app_base_commit="abc",
        surface_spec=_surface_spec(),
        base_bundle=HarnessBundle(system_prompts={"system_0": "base"}, tool_refs=("read_kpi",)),
        tool_names=("read_kpi",),
        fixture=ToolReplayFixture(entries=()),
        evaluate_fn=lambda b, cs: evaluator.evaluate_three_sets(b, diag_cases=cs),
    )
    proposer = LlmSurgicalProposalGenerator(router, target_prompt_key="system_0")
    ws = InMemoryEpochWorkspace("rt_r12")
    lib = StateStoreExperienceLibrary(InMemoryEvolveStateStore(), "rt_r12")
    engine = EvolveEngine(target, ws, lib, proposer, config=EvolveConfig(proposal_concurrency=1))

    res = await engine.run_round(diag_cases, checkpoint_id="ckpt-bill-1", budget_guard=guard)
    # 计账：baseline 3 + inv_eval 3 + dom_eval 3 + diag 1 + inv_prop 1 + dom_prop 1 = 12 次
    assert len(seen_judge_cids) == 9
    assert len(set(seen_judge_cids)) == 9
    assert len(seen_diag_cids) == 1
    assert len(seen_prop_cids) == 2
    assert len(set(seen_prop_cids)) == 2
    assert router.total_usage_summary()["calls"] == 12
    assert guard.snapshot().calls_used == 12
    assert res.budget_snapshot.calls_used == 12
    assert guard.snapshot().tokens_used == 9 * 20 + 1 * 10 + 2 * 10
    assert router.total_usage_summary()["total_tokens"] == guard.snapshot().tokens_used

    # 跨轮复用同实例：清空诊断缓存后重跑相同证据，charge_id 不撞键
    proposer.clear_diagnosis_cache()
    snap = EvidenceSnapshot({"surface/p.md": "same"})
    await proposer.generate("INV", evidence_dir=snap, base_bundle=target.base_bundle)
    assert len(set(seen_diag_cids)) == 2
    assert len(set(seen_prop_cids)) == 3

    # router 绑定 guard_a，engine 显式传另一个 guard_b 时，guard_b 不会静默漏计
    guard_b = EvolveBudgetGuard(max_tokens=10_000, max_calls=50)
    await engine.run_round(diag_cases, checkpoint_id="ckpt-bill-2", budget_guard=guard_b)
    assert guard_b.snapshot().calls_used > 0

    # 旧自定义目标与生成器（未接 router，usage_already_recorded=False）仍正常计账
    class _LegacyGen:
        async def generate(
            self,
            dimension: Any,
            *,
            evidence_dir: Any,
            base_bundle: HarnessBundle,
            validation_feedback: tuple[str, ...] = (),
            attempt: int = 0,
        ) -> EvolveProposal | None:
            _ = (dimension, evidence_dir, base_bundle, validation_feedback, attempt)
            return None

    legacy_guard = EvolveBudgetGuard(max_calls=10)
    legacy_target = BaseOfflineEvolveTarget(
        runtime_key="rt_r12",
        app_version="1.4.0",
        app_base_commit="abc",
        surface_spec=_surface_spec(),
        base_bundle=HarnessBundle(system_prompts={"system_0": "base"}),
        tool_names=("read_kpi",),
        fixture=ToolReplayFixture(entries=()),
        evaluate_fn=lambda b, cs: ThreeSetEvaluation(
            diag=EvalSetSummary(name="diag", pass_rate=1.0, sample_size=1, passed_count=1),
            regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=1, passed_count=1),
            holdout=EvalSetSummary(name="holdout", pass_rate=1.0, sample_size=1, passed_count=1),
            usage=TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        ),
    )
    legacy_engine = EvolveEngine(legacy_target, InMemoryEpochWorkspace("rt_r12"), lib, _LegacyGen())
    await legacy_engine.run_round(diag_cases, checkpoint_id="ckpt-legacy", budget_guard=legacy_guard)
    assert legacy_guard.snapshot().calls_used == 1
    assert legacy_guard.snapshot().tokens_used == 5


def test_p0_2_invalid_utf8_and_json_unicode_escape_blocked() -> None:
    """P0-2：状态防泄密与归档扫描严禁放行非法 UTF-8 或 JSON \\u 转义与超深嵌套。"""
    # 非法 UTF-8 字节必须拒收
    with pytest.raises(EvolveStateLeakageError):
        scan_state_leak_markers(b"\xff\xfe\x00hello", ("secret_marker",))
    # 混杂非法字节的私钥与标记词
    with pytest.raises(EvolveStateLeakageError):
        scan_state_leak_markers(b"\xff-----BEGIN RSA PRIVATE KEY-----\xfe")
    # JSON 字符串 \u 转义绕过必须拦截（\u0067 = 'g' -> golden_answer）
    escaped_json = json.dumps({"note": "leak \\u0067olden_answer"}).replace("\\\\u", "\\u")
    with pytest.raises(EvolveStateLeakageError):
        scan_state_leak_markers(escaped_json.encode("utf-8"), ("golden_answer",))
    # 超深嵌套 JSON（含 Unicode 转义）必须触发深度护栏拒收，且含明文标记词直接拦截
    deep_json = ('{"a":' * 40) + '"\\u0067olden_answer"' + ("}" * 40)
    with pytest.raises(EvolveStateLeakageError):
        scan_state_leak_markers(deep_json.encode("utf-8"), ("golden_answer",))

    # 归档端同步拦截
    arch = CheckpointArchiver(verdict_markers=("golden_answer",))
    base = _sample_archive_files()
    with pytest.raises(CheckpointArchiveError):
        arch.pack_bytes({**base, "surface/bad.md": b"\xff\xfeinvalid"})
    with pytest.raises(CheckpointArchiveError):
        arch.pack_bytes({**base, "surface/esc.json": escaped_json.encode("utf-8")})
    with pytest.raises(CheckpointArchiveError):
        arch.pack_bytes({**base, "manifest.json": b'{"k":"\\u002d----BEGIN PRIVATE KEY-----"}'})
    with pytest.raises(CheckpointArchiveError):
        arch.pack_bytes({**base, "surface/deep.json": deep_json.encode("utf-8")})


async def test_p0_3_and_p2_6_state_experience_library_sanitize_and_dedup() -> None:
    """P0-3 / P2-6：StateStoreExperienceLibrary 默认清洗标记词防永久自锁，去重键防冒号碰撞。"""
    store = InMemoryEvolveStateStore(leak_markers=("golden_answer",))
    lib = StateStoreExperienceLibrary(store, "rt_lib")
    entry = make_experience_entry(
        entry_id="e1",
        domain="analytics",
        checkpoint_id="ckpt-1",
        epoch_id="ep1",
        attribution="no_observed_effect",
        summary="包含 golden_answer 词汇的经验",
    )
    await lib.record_entry(entry)
    await lib.record_no_entry(
        domain="analytics",
        checkpoint_id="ckpt-2",
        epoch_id="ep1",
        reason="包含 golden_answer 原因",
    )
    await lib.record_human_review("ckpt-1", False, "含 golden_answer 批注", domain="analytics")

    # 即使绕过库直接写入带 marker 的脏行，render_index_markdown 仍自动清洗
    raw_store = InMemoryEvolveStateStore()
    dirty_lib = StateStoreExperienceLibrary(raw_store, "rt_dirty")
    dirty_payload = (
        json.dumps(
            {
                "kind": "experience",
                "entry_id": "d1",
                "domain": "analytics",
                "checkpoint_id": "ck",
                "attribution": "no_observed_effect",
                "summary": "dirty golden_answer text",
            }
        )
        + "\n"
    ).encode("utf-8")
    await raw_store.put_state("rt_dirty", "experience_library", dirty_payload)
    md = await dirty_lib.render_index_markdown()
    assert "golden_answer" not in md

    # 可正常送入 build_evidence_snapshot 不触发自锁
    target = BaseOfflineEvolveTarget(
        runtime_key="rt_lib",
        app_version="1.4.0",
        app_base_commit="abc",
        surface_spec=_surface_spec("rt_lib"),
        base_bundle=HarnessBundle(system_prompts={"system_0": "ok"}),
        tool_names=("read_kpi",),
        fixture=ToolReplayFixture(entries=()),
    )
    snap = build_evidence_snapshot(
        target,
        cases=(),
        bundle=target.base_bundle,
        experience_index_markdown=await lib.render_index_markdown(),
    )
    assert "golden_answer" not in snap.read_text("EXPERIENCE_INDEX.md")

    # P2-6：含冒号字段的 dedup key 绝不碰撞
    k1 = StateStoreExperienceLibrary._record_dedup_key(
        {"kind": "human_review", "checkpoint_id": "a:b", "approved": True, "reviewer": "c", "note": "d"}
    )
    k2 = StateStoreExperienceLibrary._record_dedup_key(
        {"kind": "human_review", "checkpoint_id": "a", "approved": True, "reviewer": "b:c", "note": "d"}
    )
    assert k1 != k2


def test_p1_1_extract_json_object_nested_open_braces_linear() -> None:
    """P1-1：'{' * 5000 + '{\"x\":1}' + '}' * 5000 与带空白变体必须呈线性毫秒级。"""
    payload_a = "{" * 5000 + '{"x":1}' + "}" * 5000
    t0 = time.perf_counter()
    assert extract_json_object(payload_a) == {"x": 1}
    assert (time.perf_counter() - t0) * 1000.0 < 100.0

    payload_b = "{" * 5000 + " " * 5000 + '{"x":1}' + "}" * 5000
    t1 = time.perf_counter()
    assert extract_json_object(payload_b) == {"x": 1}
    assert (time.perf_counter() - t1) * 1000.0 < 100.0


async def test_p1_2_worker_app_small_pool_no_diag_leakage() -> None:
    """P1-2：小样本池切分后 split.diag 为空时跳过，绝不把 holdout/regression 塞进 diag。"""
    class _SmallPoolAdapter:
        runtime_key = "rt_small"

        def build_storage_ports(self, settings: EvolveEnvSettings) -> HostStoragePorts:
            st = InMemoryEvolveStateStore()
            return HostStoragePorts(
                cursor_store=StateStoreTraceCursorStore(st),
                pool_store=StateStoreTracePoolStore(st, settings.runtime_key),
                library=StateStoreExperienceLibrary(st, settings.runtime_key),
                workspace=InMemoryEpochWorkspace(
                    settings.runtime_key,
                    state_store=StateStoreEpochState(st, settings.runtime_key),
                ),
                archive_store=InMemoryArchiveStore(),
            )

        def build_trace_source(self, settings: EvolveEnvSettings, cursor_store: Any) -> Any:
            _ = cursor_store

            class _OneCaseSrc:
                async def fetch_all(self, **kwargs: Any) -> list[TraceCase]:
                    _ = kwargs
                    return [TraceCase(case_id="only-1", runtime_key=settings.runtime_key, user_message="u")]

            return _OneCaseSrc()

        def build_target(self, settings: EvolveEnvSettings, **kwargs: Any) -> Any:
            raise AssertionError("split.diag 为空时不应启动目标评估造成三集泄漏")

        def build_proposal_generator(self, settings: EvolveEnvSettings, **kwargs: Any) -> Any:
            raise AssertionError("split.diag 为空时不应启动提案生成")

        def build_control_plane(self, settings: EvolveEnvSettings, **kwargs: Any) -> HostControlPlanePorts:
            _ = (settings, kwargs)
            return HostControlPlanePorts()

    app = EvolveWorkerApp(_SmallPoolAdapter())
    settings = app.load_settings(environ={"EVOLVE_RUNTIME_KEY": "rt_small", "EVOLVE_SAMPLE_PER_SET": "5"})
    report = await app.run(settings=settings, force_run=True)
    assert report["status"] == "skipped"
    assert report["skipped"] is True
    assert "diag_split_empty" in report["reason"]


async def test_p1_3_and_p1_4_no_redirects_same_origin_and_delete_state() -> None:
    """P1-3 / P1-4：全部 REST 客户端拒绝对 302 跟随重定向；delete_state 精确对齐 404/200/412 与 If-Match。"""
    visited_urls: list[str] = []

    async def _redirect_handler(req: httpx.Request) -> httpx.Response:
        visited_urls.append(str(req.url))
        return httpx.Response(302, headers={"Location": "https://evil.example/steal"})

    async with httpx.AsyncClient(
        base_url="https://cp.internal",
        transport=httpx.MockTransport(_redirect_handler),
    ) as hc:
        cp_cfg = ControlPlaneClientConfig(base_url="https://cp.internal", auth_mode="hmac", hmac_secret="sec")
        rest_state = RestEvolveStateStore(
            base_url="https://cp.internal",
            auth_mode="hmac",
            hmac_secret="sec",
            client=hc,
        )
        with pytest.raises((EvolveStateError, ValueError)):
            await rest_state.get_state("rt", "trace_pool")
        pub = RestCheckpointPublisher(cp_cfg, client=hc)
        with pytest.raises((httpx.HTTPStatusError, ValueError)):
            await pub.register_checkpoint(
                runtime_key="rt",
                checkpoint_id="ckpt-1",
                bundle=HarnessBundle(),
                eval_summary={},
            )
        syncer = RestReviewFeedbackSyncer(
            cp_cfg,
            StateStoreExperienceLibrary(InMemoryEvolveStateStore(), "rt"),
            runtime_key="rt",
            state_store=StateStoreReviewSyncStateDummy(),
            client=hc,
        )
        with pytest.raises((httpx.HTTPStatusError, ValueError)):
            await syncer.sync()
        reporter = RestStageReporter(base_url="https://cp.internal", auth_mode="hmac", hmac_secret="sec", client=hc)
        from tidaltolabs.agent_evolve.worker import EvolveStageEvent

        with pytest.raises((httpx.HTTPStatusError, ValueError)):
            await reporter(EvolveStageEvent(evolve_run_id="r1", runtime_key="rt", stage="collecting"))
        ts = RestTraceSource(
            RestTraceSourceConfig(
                base_url="https://cp.internal",
                runtime_key="rt",
                auth_mode="hmac",
                hmac_secret="sec",
            ),
            client=hc,
        )
        with pytest.raises((httpx.HTTPStatusError, ValueError)):
            await ts.fetch_page()
    assert all("evil.example" not in u for u in visited_urls)

    # P1-4：delete_state 精确映射
    state = {"status": 200}
    last_headers: dict[str, str] = {}

    async def _del_handler(req: httpx.Request) -> httpx.Response:
        last_headers.clear()
        last_headers.update({k.lower(): v for k, v in req.headers.items()})
        if state["status"] == 404:
            return httpx.Response(404)
        if state["status"] == 412:
            return httpx.Response(412)
        return httpx.Response(200, json={"deleted": True})

    async with httpx.AsyncClient(base_url="https://cp.internal", transport=httpx.MockTransport(_del_handler)) as hc:
        rest = RestEvolveStateStore(base_url="https://cp.internal", auth_token="tok", client=hc)
        assert await rest.delete_state("rt", "trace_pool", expected_etag="abc123") is True
        assert last_headers.get("if-match") == '"abc123"'
        state["status"] = 404
        assert await rest.delete_state("rt", "trace_pool") is False
        state["status"] = 412
        with pytest.raises(EvolveStateConflictError):
            await rest.delete_state("rt", "trace_pool", expected_etag="stale")


class StateStoreReviewSyncStateDummy:
    async def load(self) -> tuple[str | None, set[str]]:
        return None, set()

    async def save(self, since: str | None, processed: set[str]) -> None:
        _ = (since, processed)


def test_p1_5_archive_rejects_trailing_nul_smuggled_and_concat_gzip() -> None:
    """P1-5：拒绝 tar EOF 内部非零走私、尾随 NUL 垃圾、gzip 尾随字节与拼接多成员 gzip。"""
    arch = CheckpointArchiver()
    raw, _ = arch.pack_bytes(_sample_archive_files())
    assert arch.verify_bytes(raw).ok is True

    # 1. 拼接两个合法 gzip 成员
    concat = raw + raw
    with pytest.raises(CheckpointArchiveError):
        arch.verify_bytes(concat)
    with pytest.raises(CheckpointArchiveError):
        arch.verify_stream(io.BytesIO(concat))

    # 2. gzip EOF 后尾随 NUL
    with pytest.raises(CheckpointArchiveError):
        arch.verify_bytes(raw + b"\x00")

    # 3. tar EOF 后 10240B 内部非零走私
    tar_smuggled = bytearray(gzip.decompress(raw))
    tar_smuggled[-1] = ord("X")
    with pytest.raises(CheckpointArchiveError):
        arch.verify_bytes(gzip.compress(bytes(tar_smuggled), mtime=0))

    # 4. tar EOF 后多余 512B NUL 填充
    tar_extra_nul = gzip.decompress(raw) + (b"\x00" * 512)
    with pytest.raises(CheckpointArchiveError):
        arch.verify_bytes(gzip.compress(tar_extra_nul, mtime=0))


async def test_p1_6_strict_cas_etag_rejects_empty_and_weak(tmp_path: Path) -> None:
    """P1-6：空引号、纯空白与弱 ETag 一律抛 EvolveStateConflictError，严禁跳过 CAS。"""
    assert parse_strict_cas_etag(None) is None
    for bad in ("", "   ", '""', '"   "', 'W/"abc"', 'w/"abc"', '"a b"', 'a"b'):
        with pytest.raises(EvolveStateConflictError):
            parse_strict_cas_etag(bad)

    mem = InMemoryEvolveStateStore()
    fs = FileEvolveStateStore(tmp_path / "st")
    await mem.put_state("rt", "trace_pool", b"{}")
    await fs.put_state("rt", "trace_pool", b"{}")
    for st in (mem, fs):
        for bad in ('""', "   ", 'W/"abc"'):
            with pytest.raises(EvolveStateConflictError):
                await st.put_state("rt", "trace_pool", b'{"x":1}', expected_etag=bad)
            with pytest.raises(EvolveStateConflictError):
                await st.delete_state("rt", "trace_pool", expected_etag=bad)


async def test_p1_7_surgical_proposer_trigger_bypass_blocked() -> None:
    """P1-7：replace_blocks 新增无触发行与单字'当'/'若'伪词均被拦截。"""
    class _Diag:
        async def complete(self, *args: Any, **kwargs: Any) -> OpenAiCompatResponse:
            return OpenAiCompatResponse(content='{"root_causes":[]}', usage=TokenUsage())

    class _Prop:
        async def complete(self, *args: Any, **kwargs: Any) -> OpenAiCompatResponse:
            return OpenAiCompatResponse(
                content=json.dumps(
                    {
                        "proposal_id": "p-bypass",
                        "target_key": "skills/demo",
                        "replace_blocks": [
                            {"search": "base line", "replace": "base line\n始终展开全部结果"},
                            {"search": "base line", "replace": "base line\n如果结果为空则提示重试"},
                        ],
                        "append_rules": [
                            "应当始终详细回复",
                            "当前需要及时刷新缓存",
                            "若干事项一律执行",
                            "当查询超时时返回降级提示",
                            "when timeout occurs retry once",
                        ],
                    },
                    ensure_ascii=False,
                ),
                usage=TokenUsage(),
            )

    router = EvolveLlmRouter(clients={"diagnoser": _Diag(), "proposer": _Prop()})
    gen = LlmSurgicalProposalGenerator(router, target_prompt_key="skills/demo", always_on_keys=())
    bundle = HarnessBundle(system_prompts={"skills/demo": "base line"})
    prop = await gen.generate("DOM", evidence_dir=EvidenceSnapshot({"surface/a.md": "x"}), base_bundle=bundle)
    assert prop is not None
    updated = prop.bundle.system_prompts["skills/demo"]
    assert "始终展开全部结果" not in updated
    assert "应当始终详细回复" not in updated
    assert "当前需要及时刷新缓存" not in updated
    assert "若干事项一律执行" not in updated
    assert "如果结果为空则提示重试" in updated
    assert "当查询超时时返回降级提示" in updated
    assert "when timeout occurs retry once" in updated


async def test_p2_2_to_p2_10_regressions() -> None:
    """集中回归 P2-2 至 P2-10 全部修复项。"""
    # P2-2：非有限 EVOLVE_MAX_USD 与扩展禁键正则
    for bad_usd in ("nan", "inf", "-inf"):
        with pytest.raises(ValueError, match="有限"):
            load_evolve_env_config({"EVOLVE_RUNTIME_KEY": "rt", "EVOLVE_MAX_USD": bad_usd})
    for bad_key in (
        "MY_DB_URL",
        "POSTGRES_URI",
        "APP_POSTGRES_PASSWORD",
        "PRIMARY_REDIS_URL",
        "MONGODB_URL",
        "SQLITE_URL",
        "DATABASE_URI",
    ):
        with pytest.raises(ForbiddenEnvironmentError) as exc_info:
            assert_no_forbidden_env({bad_key: "SECRET_VAL_XYZ"})
        assert "SECRET_VAL_XYZ" not in str(exc_info.value)

    # P2-3：流式超时降档保留并累加 partial_usage
    sse_partial = b'data: {"usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}\n\n'
    attempt_no = {"n": 0}

    class _PartialTimeoutStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> Any:
            yield sse_partial
            raise httpx.ReadTimeout("stream cut")

    async def _stream_handler(req: httpx.Request) -> httpx.Response:
        _ = req
        attempt_no["n"] += 1
        if attempt_no["n"] == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_PartialTimeoutStream(),
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )

    cfg = StrongLlmSlotConfig(
        base_url="https://llm.internal",
        model="m1",
        reasoning_effort="xhigh",
        downgrade_chain=("xhigh", "high"),
    )
    guard_p23 = EvolveBudgetGuard(max_tokens=1000, max_calls=10)
    async with httpx.AsyncClient(
        base_url="https://llm.internal",
        transport=httpx.MockTransport(_stream_handler),
    ) as hc:
        client = OpenAiCompatEvolveClient(
            OpenAiCompatConfig(base_url="https://llm.internal", model="m1", downgrade_chain=()),
            client=hc,
        )
        router_p23 = EvolveLlmRouter(strong_config=cfg, budget_guard=guard_p23, clients={"strong": client})
        res_p23 = await router_p23.complete("diagnoser", [{"role": "user", "content": "hi"}], charge_id="t1")
    assert res_p23.downgraded is True
    assert guard_p23.snapshot().tokens_used == 18 + 30

    # P2-4：单价校验 + 不支持 include_stream_options 的客户端不空转剥离
    for bad_price in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            StrongLlmSlotConfig(base_url="https://llm.internal", model="m", prompt_usd_per_1m=bad_price)

    plain_calls = {"n": 0}

    class _NoIsoClient:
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
            _ = (messages, reasoning_effort, temperature, max_tokens, extra_body, charge_id, cost_usd, budget_guard)
            plain_calls["n"] += 1
            raise httpx.HTTPStatusError(
                "400",
                request=httpx.Request("POST", "https://llm.internal/v1/chat/completions"),
                response=httpx.Response(400),
            )

    router_p24 = EvolveLlmRouter(clients={"diagnoser": _NoIsoClient()})
    with pytest.raises(httpx.HTTPStatusError):
        await router_p24.complete("diagnoser", [{"role": "user", "content": "x"}])
    assert plain_calls["n"] == 1

    # P2-5：copy_evolve_state 两阶段（第二项命中泄密时，第一项也不写入目标）
    src = InMemoryEvolveStateStore()
    dst = InMemoryEvolveStateStore()
    await src.put_state("rt", "trace_cursor", b'{"a":1}')
    await src.put_state("rt", "trace_pool", b'{"x":"LEAK_ITEM"}')
    with pytest.raises(EvolveStateLeakageError):
        await copy_evolve_state(
            src,
            dst,
            runtime_key="rt",
            namespaces=("trace_cursor", "trace_pool"),
            leak_markers=("LEAK_ITEM",),
        )
    assert await dst.get_state("rt", "trace_cursor") is None

    # P2-7：create_only + expected_etag 冲突报错、边界参数与 ObjectStorage 元数据/prefix/读上限
    with pytest.raises(ValueError):
        await dst.put_state("rt", "trace_pool", b"{}", create_only=True, expected_etag="abc")
    with pytest.raises(ValueError):
        RestEvolveStateStore(base_url="https://cp.internal", auth_token="t", timeout_seconds=float("nan"))
    with pytest.raises(ValueError):
        RestEvolveStateStore(base_url="https://cp.internal", auth_token="t", max_response_bytes=0)

    class _MemObj:
        def __init__(self) -> None:
            self.kv: dict[str, bytes] = {}

        async def put_bytes(self, key: str, data: bytes, *, content_type: str = "") -> None:
            _ = content_type
            self.kv[key] = data

        async def get_bytes(self, key: str) -> bytes:
            return self.kv[key]

        async def delete_object(self, key: str) -> bool:
            return self.kv.pop(key, None) is not None

    with pytest.raises(ValueError):
        ObjectStorageEvolveStateStore(_MemObj(), prefix="../bad")
    obj_st = ObjectStorageEvolveStateStore(_MemObj(), prefix="custom/ns", max_read_bytes=16)
    await obj_st.put_state(
        "rt",
        "trace_cursor",
        b'{"ok":1}',
        content_type="application/x-custom",
        schema_version=3,
        updated_by="alice",
    )
    loaded = await obj_st.get_state("rt", "trace_cursor")
    assert loaded is not None
    assert loaded.schema_version == 3
    assert loaded.updated_by == "alice"
    assert loaded.content_type == "application/x-custom"
    # 超过读取上限抛出 EvolveStateTooLargeError
    obj_big = ObjectStorageEvolveStateStore(obj_st._backend, prefix="custom/ns", max_read_bytes=2)
    with pytest.raises(EvolveStateTooLargeError):
        await obj_big.get_state("rt", "trace_cursor")

    # P2-8：尊重 replay_fixture 覆盖、读取实际 on_miss、清洗 error_code 与 summary_keys
    obs = extract_sanitized_observation_summary(
        ToolResult(ok=False, error_code="golden_answer_err", summary={"golden_answer_key": 1})
    )
    assert "golden_answer" not in str(obs["error_code"])
    assert all("golden_answer" not in k for k in obs["summary_keys"])
    fx_orig = ToolReplayFixture(entries=())
    fx_override = ToolReplayFixture(
        entries=(
            ToolReplayEntry(
                tool_name="read_kpi",
                args_digest=ToolReplayFixture.canonical_args_digest("read_kpi", {}),
                result_text="ok",
                ok=True,
            ),
        )
    )
    tgt_p28 = BaseOfflineEvolveTarget(
        runtime_key="rt_p28",
        app_version="1.4.0",
        app_base_commit="abc",
        surface_spec=_surface_spec("rt_p28"),
        base_bundle=HarnessBundle(system_prompts={"system_0": "x"}, tool_refs=("read_kpi",)),
        tool_names=("read_kpi",),
        fixture=fx_orig,
        on_miss="fail_closed",
    )
    override_interceptor = ToolRecordReplayInterceptor(fx_override.clone(), on_miss="shadow_stub")
    pr = await tgt_p28.run_probe(
        tgt_p28.base_bundle,
        (TraceCase(case_id="c1", runtime_key="rt_p28", trajectory=({"tool_name": "read_kpi"},)),),
        proposal_id="p1",
        shadow_interceptor=ShadowWriteInterceptor(order=0, failure_policy="fail_closed"),
        replay_interceptor=override_interceptor,
    )
    assert pr.replay_stats is not None
    assert pr.replay_stats["hits"] == 1
    assert pr.replay_stats["on_miss"] == "shadow_stub"
    _ = OfflineReplayProbeRunner

    # P2-9：review_feedback_syncer.sync() 抛 EvolveStateConflictError 时 state_conflict=True
    class _ConflictSyncer:
        async def sync(self, *, since: str | None = None, limit: int | None = None) -> Any:
            _ = (since, limit)
            raise EvolveStateConflictError("sync 412")

    worker = EvolveWorker(
        EvolveEngine(
            tgt_p28,
            InMemoryEpochWorkspace("rt_p28"),
            StateStoreExperienceLibrary(InMemoryEvolveStateStore(), "rt_p28"),
            _NoopGenForP2(),
        ),
        review_feedback_syncer=_ConflictSyncer(),
    )
    outcome = await worker.run(evolve_run_id="run-p29", checkpoint_id="ckpt-p29", cases=())
    assert outcome.final_stage == "failed"
    assert outcome.state_conflict is True

    # P2-10：build_neutral_case_context 清洗 case.domain；evaluate_set 拒绝重复 case_id
    ctx = build_neutral_case_context(TraceCase(case_id="c1", runtime_key="rt", domain="golden_answer_dom"))
    assert "golden_answer" not in ctx
    ev_p210 = OfflineThreeSetEvaluator(
        llm_router=EvolveLlmRouter(clients={"judge": _DummyJudge()}),
        reply_generator=lambda b, c: "ok",
    )
    dup_case = TraceCase(case_id="dup", runtime_key="rt", user_message="hi")
    with pytest.raises(ValueError, match="重复 case_id"):
        await ev_p210.evaluate_set(HarnessBundle(), "diag", (dup_case, dup_case))


class _NoopGenForP2:
    async def generate(self, *args: Any, **kwargs: Any) -> None:
        return None


class _DummyJudge:
    async def complete(self, *args: Any, **kwargs: Any) -> OpenAiCompatResponse:
        return OpenAiCompatResponse(content='{"results":[]}', usage=TokenUsage())


# ---------------------------------------------------------------------------
# R12 第 2 轮回归测试（2 项 P1 + 2 项 P2）
# ---------------------------------------------------------------------------


def _timing_budget_ms(base_ms: float) -> float:
    """启用覆盖率跟踪或监控时按实测插桩倍率放宽绝对耗时阈值，保留线性比率校验。"""
    if sys.gettrace() is not None:
        return base_ms * 40.0
    monitoring = getattr(sys, "monitoring", None)
    if monitoring is not None and monitoring.get_tool(monitoring.COVERAGE_ID) is not None:
        return base_ms * 40.0
    return base_ms


def test_r12_r2_p1_1_extract_json_object_six_on2_variants_linear() -> None:
    """P1-1：全部 6 种嵌套 `{` 变体在 n=500/1000/2000/4000/5000（含变体 6 n=999）均呈线性毫秒级。"""
    variants: list[tuple[str, Any, dict[str, int] | None]] = [
        ("num1_no_comma", lambda n: '{"a":1 ' * n + '{"x":1}' + "}" * n, {"x": 1}),
        ("num0_no_comma", lambda n: '{"a":0 ' * n + '{"x":1}' + "}" * n, {"x": 1}),
        ("true_no_comma", lambda n: '{"a":true ' * n + '{"x":1}' + "}" * n, {"x": 1}),
        ("k1_no_inner", lambda n: '{"k":1 ' * n + "}" * n, {"k": 1}),
        ("k1_bad_no_inner", lambda n: '{"k":1 ' * n + "bad" + "}" * n, None),
        ("str_no_comma", lambda n: '{"a":"x" ' * n + '{"x":1}' + "}" * n, {"x": 1}),
        ("num1_with_comma", lambda n: '{"a":1,' * n + '{"x":1}' + "}" * n, {"x": 1}),
    ]
    sizes = (500, 1000, 2000, 4000, 5000)

    for name, builder, expected in variants:
        timings: dict[int, float] = {}
        for n in sizes:
            payload = builder(n)
            # 预热一次降低首次分配与 CPU 调频抖动
            if expected is None:
                with pytest.raises(ValueError):
                    extract_json_object(payload)
            else:
                assert extract_json_object(payload) == expected
            samples: list[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                if expected is None:
                    with pytest.raises(ValueError):
                        extract_json_object(payload)
                else:
                    assert extract_json_object(payload) == expected
                samples.append((time.perf_counter() - t0) * 1000.0)
            timings[n] = min(samples)

        assert timings[5000] < _timing_budget_ms(50.0), (
            f"{name} @ n=5000 耗时过高: {timings[5000]:.2f}ms (all={timings})"
        )
        assert timings[5000] <= max(timings[1000] * 7.0, 15.0), (
            f"{name} 疑似超线性退化: {timings}"
        )

    # 变体 6 的 n=999（恰好低于深度阈值 1000）也须毫秒级返回合法内层对象
    p_999 = '{"a":1,' * 999 + '{"x":1}' + "}" * 999
    t0 = time.perf_counter()
    assert extract_json_object(p_999) == {"x": 1}
    assert (time.perf_counter() - t0) * 1000.0 < _timing_budget_ms(50.0)

    # 回归 deep 2000 与 poison 30000 不退化且零 RecursionError
    with pytest.raises(ValueError, match="嵌套层级过深"):
        extract_json_object('{"a": ' * 2000 + "1" + "}" * 2000)
    t_poison = time.perf_counter()
    assert extract_json_object('{"x": ' * 1000 + "bad" + "}" * 1000 + ' {"ok": 1}') == {"ok": 1}
    assert (time.perf_counter() - t_poison) * 1000.0 < _timing_budget_ms(50.0)
    t_poison_30k = time.perf_counter()
    assert extract_json_object('{"a":1 ' * 30000 + "}" * 30000) == {"a": 1}
    assert (time.perf_counter() - t_poison_30k) * 1000.0 < _timing_budget_ms(300.0)
    t_poison_30k_bad = time.perf_counter()
    with pytest.raises(ValueError):
        extract_json_object('{"a":1 ' * 30000 + "bad" + "}" * 30000)
    assert (time.perf_counter() - t_poison_30k_bad) * 1000.0 < _timing_budget_ms(300.0)


def test_r12_r2_p1_new_1_bom_unicode_escape_blocked_everywhere() -> None:
    """P1-NEW-1：UTF-8 BOM + JSON \\u 转义必须在 scan_state_leak_markers、pack_bytes、verify_bytes 全部拦截。"""
    marker_payload = b'\xef\xbb\xbf{"k":"\\u0054EST_SECRET_MARKER"}'
    privkey_payload = (
        b'\xef\xbb\xbf{"k":"\\u002d\\u002d\\u002d\\u002d\\u002dBEGIN RSA PRIVATE KEY'
        b'\\u002d\\u002d\\u002d\\u002d\\u002d"}'
    )
    # 1. scan_state_leak_markers
    with pytest.raises(EvolveStateLeakageError):
        scan_state_leak_markers(marker_payload, ("TEST_SECRET_MARKER",))
    with pytest.raises(EvolveStateLeakageError):
        scan_state_leak_markers(privkey_payload, ("TEST_SECRET_MARKER",))
    # 含前导空格与 BOM 的 NDJSON 行同样拦截
    ndjson_bom = b'{"ok":1}\n \xef\xbb\xbf{"k":"\\u0054EST_SECRET_MARKER"}\n'
    with pytest.raises(EvolveStateLeakageError):
        scan_state_leak_markers(ndjson_bom, ("TEST_SECRET_MARKER",))

    # 2. pack_bytes 与 verify_bytes（绕过 pack_bytes 直接构造 tar.gz 验证 verify_bytes）
    import tarfile

    arch = CheckpointArchiver(verdict_markers=("TEST_SECRET_MARKER",))
    base = _sample_archive_files()
    for name, bad_data in (("surface/bom_marker.json", marker_payload), ("surface/bom_key.json", privkey_payload)):
        with pytest.raises(CheckpointArchiveError, match="防泄密标记词|明文私钥"):
            arch.pack_bytes({**base, name: bad_data})

        # 构造未经过 pack_bytes 扫描的合法格式 tar.gz，确认 verify_bytes 同样拒收
        raw_tar_buf = io.BytesIO()
        all_files = {**base, name: bad_data}
        with tarfile.open(fileobj=raw_tar_buf, mode="w:gz") as tf:
            for d in ("surface", "patches"):
                di = tarfile.TarInfo(d)
                di.type = tarfile.DIRTYPE
                tf.addfile(di)
            import hashlib

            hashes = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(all_files.items())}
            all_files["checksums.sha256"] = "".join(
                f"{h}  {k}\n" for k, h in sorted(hashes.items())
            ).encode("utf-8")
            for path, content in sorted(all_files.items()):
                ti = tarfile.TarInfo(path)
                ti.size = len(content)
                ti.mtime = 0
                tf.addfile(ti, io.BytesIO(content))
        with pytest.raises(CheckpointArchiveError, match="防泄密标记词|明文私钥"):
            arch.verify_bytes(raw_tar_buf.getvalue())


def test_r12_r2_p2_new_1_nested_json_strings_and_prose_unicode_escapes() -> None:
    """P2-NEW-1：递归展开嵌套 JSON 字符串（深度 <= 8）及单行散文内嵌 \\uXXXX 拦截，且零误杀正常文本。"""
    # 双层 JSON 编码转义（含标记词与私钥）
    double_marker = json.dumps({"outer": json.dumps({"k": "\\u0054EST_SECRET_MARKER"})}).replace("\\\\u", "\\u")
    with pytest.raises(EvolveStateLeakageError):
        scan_state_leak_markers(double_marker.encode("utf-8"), ("TEST_SECRET_MARKER",))

    # 三层 JSON 字符串嵌套（无外层明文），逐层展开拦截
    inner_l3 = '{"k":"\\u0054EST_SECRET_MARKER"}'
    triple_nested = json.dumps({"l1": json.dumps({"l2": json.dumps({"l3": inner_l3})})}).encode("utf-8")
    with pytest.raises(EvolveStateLeakageError):
        scan_state_leak_markers(triple_nested, ("TEST_SECRET_MARKER",))

    # 超过 8 层嵌套 JSON 字符串必须触发深度上限拒收
    deep_str: Any = '{"leaf":"\\n"}'
    for _ in range(9):
        deep_str = json.dumps({"n": deep_str})
    with pytest.raises(EvolveStateLeakageError, match="递归深度"):
        scan_state_leak_markers(deep_str.encode("utf-8"), ("TEST_SECRET_MARKER",))

    # 单行散文内嵌 \uXXXX 与双反斜杠 \\uXXXX
    prose_u = r"排查记录：发现字段 \u0054\u0045\u0053\u0054_SECRET_MARKER 异常"
    with pytest.raises(EvolveStateLeakageError):
        scan_state_leak_markers(prose_u.encode("utf-8"), ("TEST_SECRET_MARKER",))
    prose_double_u = r'note: {"k":"\\u0054\\u0045\\u0053\\u0054_SECRET_MARKER"}'
    with pytest.raises(EvolveStateLeakageError):
        scan_state_leak_markers(prose_double_u.encode("utf-8"), ("TEST_SECRET_MARKER",))
    prose_privkey = r"inline \u002d\u002d\u002d\u002d\u002dBEGIN RSA PRIVATE KEY\u002d\u002d\u002d\u002d\u002d end"
    with pytest.raises(EvolveStateLeakageError):
        scan_state_leak_markers(prose_privkey.encode("utf-8"))
    # 双重编码 \u005c\u00750054 -> \u0054 -> T
    prose_nested_u = r"note \u005c\u00750054EST_SECRET_MARKER"
    with pytest.raises(EvolveStateLeakageError):
        scan_state_leak_markers(prose_nested_u.encode("utf-8"), ("TEST_SECRET_MARKER",))

    # 正常文本含 \uXXXX、Windows 路径与合法代理对零误杀
    scan_state_leak_markers(
        r"示例 \u0041\u0042 和 \uD83D\uDE00 与路径 C:\users\demo".encode(),
        ("TEST_SECRET_MARKER",),
    )
    scan_state_leak_markers(
        json.dumps({"outer": json.dumps({"note": "normal \\u0041 text"})}).encode("utf-8"),
        ("TEST_SECRET_MARKER",),
    )


def test_r12_r2_p2_new_2_gzip_trailer_split_byte_by_byte() -> None:
    """P2-NEW-2：合法 1000B gzip 在 max_bytes=1000 且 trailer 逐字节到达时不误报压缩炸弹。"""
    from tidaltolabs.agent_evolve._archive_gzip import StrictSingleGzipStream

    class _ByteByByteStream(io.RawIOBase):
        def __init__(self, data: bytes) -> None:
            self._data = data
            self._pos = 0

        def readable(self) -> bool:
            return True

        def read(self, size: int = -1) -> bytes:
            _ = size
            if self._pos >= len(self._data):
                return b""
            b = self._data[self._pos : self._pos + 1]
            self._pos += 1
            return b

    plain_1000 = b"A" * 1000
    gz_1000 = gzip.compress(plain_1000, mtime=0)
    stream = StrictSingleGzipStream(
        _ByteByByteStream(gz_1000),  # type: ignore[arg-type]
        max_bytes=1000,
        error_factory=CheckpointArchiveError,
    )
    assert stream.read(-1) == plain_1000
    assert stream.total_out == 1000

    # 1001B 仍须立即触发压缩炸弹拦截
    gz_1001 = gzip.compress(b"A" * 1001, mtime=0)
    stream_over = StrictSingleGzipStream(
        _ByteByByteStream(gz_1001),  # type: ignore[arg-type]
        max_bytes=1000,
        error_factory=CheckpointArchiveError,
    )
    with pytest.raises(CheckpointArchiveError, match="压缩炸弹"):
        stream_over.read(-1)

    # 缺少最后 1B trailer 仍报截断
    stream_trunc = StrictSingleGzipStream(
        _ByteByByteStream(gz_1000[:-1]),  # type: ignore[arg-type]
        max_bytes=1000,
        error_factory=CheckpointArchiveError,
    )
    with pytest.raises(CheckpointArchiveError, match="截断"):
        stream_trunc.read(-1)

    # EOF 后多出 1B 尾随字节仍拒绝
    stream_trail = StrictSingleGzipStream(
        _ByteByByteStream(gz_1000 + b"\x00"),  # type: ignore[arg-type]
        max_bytes=1000,
        error_factory=CheckpointArchiveError,
    )
    with pytest.raises(CheckpointArchiveError, match="尾随"):
        stream_trail.read(-1)


# ---------------------------------------------------------------------------
# R12 第 3 轮回归测试（1 项 P1 + 3 项 P2）
# ---------------------------------------------------------------------------


def _build_zero_output_gzip(plain_size: int, pad_size: int) -> bytes:
    """构造输出恰好为 `plain_size` 字节、后接约 `pad_size` 字节零输出 stored deflate 块的合法 gzip。"""
    import struct
    import zlib

    comp = zlib.compressobj(level=0, wbits=-zlib.MAX_WBITS)
    payload = b"A" * plain_size
    parts = [comp.compress(payload), comp.flush(zlib.Z_SYNC_FLUSH)]
    remaining = pad_size
    while remaining > 0:
        chunk = min(remaining, 16384)
        # 插入未压缩空 stored 块（BFINAL=0, BTYPE=00, LEN=0, NLEN=0xFFFF）重复凑足零输出尾随字节
        blocks = max(chunk // 5, 1)
        parts.append(b"\x00\x00\x00\xff\xff" * blocks)
        remaining -= blocks * 5
    parts.append(comp.flush(zlib.Z_FINISH))
    header = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"
    trailer = struct.pack("<II", zlib.crc32(payload) & 0xFFFFFFFF, plain_size & 0xFFFFFFFF)
    return header + b"".join(parts) + trailer


def test_r12_r3_p1_new_2_unicode_escape_redos_strictly_linear() -> None:
    """P1-NEW-2：反斜杠长串 + 非法 u123 及合法 JSON 必须严格线性（< 15ms），且保持防泄密拦截。"""
    sizes = (5000, 10000, 20000, 40000, 80000)
    timings: dict[int, float] = {}
    for n in sizes:
        payload = (b"\\" * n) + b"u123"
        scan_state_leak_markers(payload, ("TEST_SECRET_MARKER",))
        samples: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            scan_state_leak_markers(payload, ("TEST_SECRET_MARKER",))
            samples.append((time.perf_counter() - t0) * 1000.0)
        timings[n] = min(samples)
        assert timings[n] < 15.0, f"n={n} 耗时超标: {timings[n]:.2f}ms (all={timings})"

    assert timings[80000] <= max(timings[10000] * 12.0, 5.0), f"疑似超线性退化: {timings}"

    # 合法 JSON 含 40KB 连续转义反斜杠 + 非法 u123
    def _measure_scan_ms(data: bytes) -> float:
        t0 = time.perf_counter()
        scan_state_leak_markers(data, ("TEST_SECRET_MARKER",))
        return (time.perf_counter() - t0) * 1000.0

    json_payload = ('{"s":"' + ("\\\\" * 20000) + 'u123"}').encode("utf-8")
    scan_state_leak_markers(json_payload, ("TEST_SECRET_MARKER",))
    t_json = min(_measure_scan_ms(json_payload) for _ in range(3))
    assert t_json < 15.0, f"40KB 合法 JSON 扫描耗时超标: {t_json:.2f}ms"

    # 确认原有转义绕过与私钥仍 100% 拦截
    for bad in (
        rb"\\u0054EST_SECRET_MARKER",
        rb"\\u005c\\u00750054EST_SECRET_MARKER",
        rb"\u0054EST_\u0053ECRET_MARKER",
        rb"\uD83D\uDE00_TEST_SECRET_MARKER",
        rb"\u002d\u002d\u002d\u002d\u002dBEGIN RSA PRIVATE KEY\u002d\u002d\u002d\u002d\u002d",
    ):
        with pytest.raises(EvolveStateLeakageError):
            scan_state_leak_markers(bad, ("TEST_SECRET_MARKER", "😀_TEST_SECRET_MARKER"))


def test_r12_r3_p2_new_3_decreasing_unclosed_fences_linear() -> None:
    """P2-NEW-3：递减未闭合 json 围栏（含 200KB 闭合尾与末尾超大闭合行）均线性毫秒级。"""
    # 1. dec_fence_json：500..3 个反引号（约 125KB）与重复扩展（约 508KB）
    dec_core = "".join(("`" * k) + "json\n" for k in range(500, 2, -1))
    dec_508k = "".join(("`" * k) + "json\n" + ("x" * 760) + "\n" for k in range(500, 2, -1)) + '{"ok":1}'
    t0 = time.perf_counter()
    with pytest.raises(ValueError):
        extract_json_object(dec_core)
    ms_core = (time.perf_counter() - t0) * 1000.0
    assert ms_core < _timing_budget_ms(50.0), f"dec_core 耗时过高: {ms_core:.2f}ms"

    t1 = time.perf_counter()
    assert extract_json_object(dec_508k) == {"ok": 1}
    ms_508k = (time.perf_counter() - t1) * 1000.0
    assert ms_508k < _timing_budget_ms(80.0), f"dec_508k 耗时过高: {ms_508k:.2f}ms"

    # 2. dec_fence_plus_tail：k=400 递减围栏 + 200KB 固定 ``` 尾（放宽共享 Runner 绝对耗时并保留严格线性比率校验）
    tail_200k = "```\n" * 50000
    dec_tail = "".join(("`" * k) + "json\n" for k in range(500, 100, -1)) + tail_200k
    dec_tail_small = "".join(("`" * k) + "json\n" for k in range(150, 50, -1)) + ("```\n" * 10000)
    t2_s = time.perf_counter()
    with pytest.raises(ValueError):
        extract_json_object(dec_tail_small)
    ms_tail_small = (time.perf_counter() - t2_s) * 1000.0
    t2 = time.perf_counter()
    with pytest.raises(ValueError):
        extract_json_object(dec_tail)
    ms_tail = (time.perf_counter() - t2) * 1000.0
    assert ms_tail < _timing_budget_ms(250.0), f"dec_fence_plus_tail 耗时过高: {ms_tail:.2f}ms"
    assert ms_tail <= max(ms_tail_small * 12.0, _timing_budget_ms(80.0)), (
        f"dec_fence_plus_tail 疑似超线性退化: small={ms_tail_small:.2f}ms, full={ms_tail:.2f}ms"
    )

    # 3. 退化校验：尾部存在一行 500 反引号时，线段树仍保持 O(log k) 查找
    dec_tail_with_match = dec_tail + ("`" * 500) + '\n{"found":true}\n'
    t3 = time.perf_counter()
    assert extract_json_object(dec_tail_with_match) == {"found": True}
    ms_tail_match = (time.perf_counter() - t3) * 1000.0
    assert ms_tail_match < _timing_budget_ms(250.0), f"dec_tail_with_match 耗时过高: {ms_tail_match:.2f}ms"

    # 4. 非 JSON 递减围栏同样不退化
    dec_py_tail = "".join(("`" * k) + "python\n" for k in range(500, 100, -1)) + tail_200k
    t4 = time.perf_counter()
    with pytest.raises(ValueError):
        extract_json_object(dec_py_tail)
    assert (time.perf_counter() - t4) * 1000.0 < _timing_budget_ms(250.0)


def test_r12_r3_p2_new_4_nested_unicode_rounds_fail_closed() -> None:
    """P2-NEW-4：多轮 \\u005c\\u0075 嵌套 >= 8 轮未收敛时 fail-closed 拒收，正常文本零误杀。"""
    def _wrap_rounds(rounds: int) -> bytes:
        s = r"\u0054EST_SECRET_MARKER"
        for _ in range(rounds):
            s = s.replace(r"\u", r"\u005c\u0075")
        return s.encode("utf-8")

    for r in (6, 7, 8, 9, 10):
        with pytest.raises(EvolveStateLeakageError):
            scan_state_leak_markers(_wrap_rounds(r), ("TEST_SECRET_MARKER",))

    # 正常 Windows 路径、10k \u4e2d、10k \u005c\u0075（不构成继续解码出 \uXXXX）均零误杀
    scan_state_leak_markers(rb"C:\users\demo\unit\uploads\data.json", ("TEST_SECRET_MARKER",))
    scan_state_leak_markers((r"\u4e2d" * 10000).encode("utf-8"), ("TEST_SECRET_MARKER",))
    scan_state_leak_markers((r"\u005c\u0075" * 10000).encode("utf-8"), ("TEST_SECRET_MARKER",))
    # 合法 8 轮编码但最终收敛为无 \uXXXX 字符的 Windows 路径（非恶意未收敛）也不误杀
    scan_state_leak_markers(_wrap_rounds(0).replace(b"TEST_SECRET_MARKER", b"OK").replace(rb"\u0054", b"A"), ())


def test_r12_r3_p2_new_5_bytesio_zero_output_tail_counts_unconsumed_tail() -> None:
    """P2-NEW-5：BytesIO 首次达到 max_bytes 时须计入 unconsumed_tail，准确拦截 75KB 零输出块。"""
    from tidaltolabs.agent_evolve._archive_gzip import StrictSingleGzipStream

    gz_75k = _build_zero_output_gzip(1000, 75000)
    assert len(gz_75k) > 75000
    stream = StrictSingleGzipStream(
        io.BytesIO(gz_75k),
        max_bytes=1000,
        error_factory=CheckpointArchiveError,
    )
    with pytest.raises(CheckpointArchiveError, match="仍未结束|上限"):
        stream.read(-1)

    # 1000B 正常 gzip 在 BytesIO 下仍正常通过
    gz_ok = gzip.compress(b"B" * 1000, mtime=0)
    stream_ok = StrictSingleGzipStream(
        io.BytesIO(gz_ok),
        max_bytes=1000,
        error_factory=CheckpointArchiveError,
    )
    assert stream_ok.read(-1) == b"B" * 1000
