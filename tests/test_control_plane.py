"""ControlPlane 客户端（RestCheckpointPublisher / RestReviewFeedbackSyncer）与 Worker 双向闭环测试。"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from email import policy
from email.parser import BytesParser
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
from tidaltolabs.agent_core.checkpoint import HarnessBundle, canonical_json_dumps
from tidaltolabs.agent_eval import EvalSetSummary, ThreeSetGateConfig
from tidaltolabs.agent_llm import TokenUsage

from tidaltolabs.agent_evolve import (
    ControlPlaneClientConfig,
    EpochGitWorkspace,
    EvolveConfig,
    EvolveEngine,
    EvolveProposal,
    EvolveStageEvent,
    EvolveWorker,
    ExperienceLibrary,
    ProbeResult,
    ProposalDimension,
    RestCheckpointPublisher,
    RestReviewFeedbackSyncer,
    RestStageReporter,
    ThreeSetEvaluation,
    ToolContractSummary,
    TraceCase,
    make_experience_entry,
    run_shadow_probe_tool_call,
)


def _verify_hmac(req: httpx.Request, secret: str, key_id: str, ts: int) -> None:
    path_with_query = req.url.raw_path.decode("ascii")
    body_sha = hashlib.sha256(req.content).hexdigest()
    canonical = f"{req.method.upper()}\n{path_with_query}\n{ts}\n{body_sha}"
    expected = hmac.new(secret.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256).hexdigest()
    assert req.headers.get("X-Evolve-Key-Id") == key_id
    assert req.headers.get("X-Evolve-Timestamp") == str(ts)
    assert req.headers.get("X-Evolve-Signature") == f"sha256={expected}"


def test_control_plane_config_ssrf_and_redaction() -> None:
    """ControlPlaneClientConfig 必须阻断 SSRF/明文 http 并在 repr 中脱敏凭据。"""
    cfg = ControlPlaneClientConfig(
        base_url="https://cp.internal",
        auth_mode="hmac",
        hmac_secret="ultra-secret-hmac",
        hmac_key_id="wk-1",
    )
    assert "ultra-secret-hmac" not in repr(cfg)

    bearer_cfg = ControlPlaneClientConfig(
        base_url="https://cp.internal",
        auth_mode="bearer",
        auth_token="ultra-secret-bearer",
    )
    assert "ultra-secret-bearer" not in repr(bearer_cfg)

    for bad_url in (
        "http://cp.internal",
        "https://169.254.169.254",
        "https://metadata.google.internal",
        "https://u:p@cp.internal",
    ):
        with pytest.raises(ValueError):
            ControlPlaneClientConfig(base_url=bad_url, auth_token="tok")

    with pytest.raises(ValueError):
        ControlPlaneClientConfig(base_url="https://cp.internal", auth_mode="bearer", auth_token="")
    with pytest.raises(ValueError):
        ControlPlaneClientConfig(base_url="https://cp.internal", auth_mode="hmac", hmac_secret="")
    with pytest.raises(ValueError):
        ControlPlaneClientConfig(base_url="https://cp.internal", auth_token="tok", timeout_seconds=0)
    with pytest.raises(ValueError):
        ControlPlaneClientConfig(base_url="https://cp.internal", auth_token="tok", max_response_bytes=0)


async def test_checkpoint_publisher_base64_and_uri_modes(tmp_path: Path) -> None:
    """RestCheckpointPublisher 支持本地归档 base64 上传与外部 archive_uri 注册，并严格校验 HMAC/摘要。"""
    archive_file = tmp_path / "ckpt-1.tar.gz"
    archive_bytes = b"fake-tar-gz-bytes-for-test"
    archive_file.write_bytes(archive_bytes)
    archive_sha = hashlib.sha256(archive_bytes).hexdigest()

    bundle = HarnessBundle(
        system_prompts={"system_0": "hello world"},
        surface_paths=("surface/prompt.md",),
        tool_refs=("read_kpi",),
    )
    expected_bundle_sha = hashlib.sha256(
        canonical_json_dumps(bundle.to_dict()).encode("utf-8")
    ).hexdigest()

    captured: list[dict[str, Any]] = []
    ts = 1_700_000_123

    def _handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST"
        assert req.url.path == "/internal/evolve/checkpoints"
        _verify_hmac(req, "hmac-s3cr3t", "wk-pub", ts)
        payload = json.loads(req.content.decode("utf-8"))
        captured.append(payload)
        return httpx.Response(
            201,
            json={
                "checkpointId": payload["checkpointId"],
                "archiveUri": f"s3://bucket/{payload['checkpointId']}.tar.gz",
                "archiveSha256": payload["archiveSha256"],
            },
        )

    cfg = ControlPlaneClientConfig(
        base_url="https://cp.internal",
        auth_mode="hmac",
        hmac_secret="hmac-s3cr3t",
        hmac_key_id="wk-pub",
    )
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(_handler),
    ) as client:
        pub = RestCheckpointPublisher(cfg, client=client, clock_fn=lambda: float(ts))
        assert "hmac-s3cr3t" not in repr(pub)

        # 1. 本地 archive_path 自动 base64 + sha256
        res1 = await pub.register_checkpoint(
            runtime_key="rt_pub",
            checkpoint_id="ckpt-b64",
            tenant_scope="tenant_a",
            app_version="1.3.0",
            app_base_commit="abc123",
            parent_id="ckpt-base",
            evolve_run_id="run-1",
            bundle=bundle,
            eval_summary={"diag": 1.0},
            archive_path=archive_file,
        )
        assert res1["archiveUri"] == "s3://bucket/ckpt-b64.tar.gz"
        p1 = captured[0]
        assert p1["runtimeKey"] == "rt_pub"
        assert p1["checkpointId"] == "ckpt-b64"
        assert p1["tenantScope"] == "tenant_a"
        assert p1["parentId"] == "ckpt-base"
        assert p1["evolveRunId"] == "run-1"
        assert p1["contentSha256"] == expected_bundle_sha
        assert p1["archiveSha256"] == archive_sha
        assert base64.b64decode(p1["archiveBase64"]) == archive_bytes
        assert p1["status"] == "eval_passed"

        # 2. 仅传外部 archive_uri + archive_sha256
        await pub.register_checkpoint(
            runtime_key="rt_pub",
            checkpoint_id="ckpt-uri",
            bundle=bundle,
            archive_uri="https://storage.internal/ckpt-uri.tar.gz",
            archive_sha256=archive_sha,
            status="draft",
        )
        p2 = captured[1]
        assert p2["archiveUri"] == "https://storage.internal/ckpt-uri.tar.gz"
        assert p2["archiveSha256"] == archive_sha
        assert p2["archiveBase64"] is None
        assert p2["status"] == "draft"

        # 3. 摘要不一致与软链必须拦截
        with pytest.raises(ValueError, match="content_sha256"):
            await pub.register_checkpoint(
                runtime_key="rt_pub",
                checkpoint_id="ckpt-bad-sha",
                bundle=bundle,
                content_sha256="0" * 64,
            )
        with pytest.raises(ValueError, match="archive_sha256"):
            await pub.register_checkpoint(
                runtime_key="rt_pub",
                checkpoint_id="ckpt-bad-arch",
                bundle=bundle,
                archive_path=archive_file,
                archive_sha256="1" * 64,
            )
        sym = tmp_path / "sym.tar.gz"
        os.symlink(archive_file, sym)
        with pytest.raises(ValueError, match="符号链接"):
            await pub.register_checkpoint(
                runtime_key="rt_pub",
                checkpoint_id="ckpt-sym",
                bundle=bundle,
                archive_path=sym,
            )

    # 4. 篡改 endpoint_path 时同源断言拦截
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(lambda req: pytest.fail(f"SSRF leaked: {req.url}")),
    ) as client:
        pub = RestCheckpointPublisher(cfg, client=client)
        pub.endpoint_path = "https://evil.example/steal"
        with pytest.raises(ValueError, match="endpoint_path|同源"):
            await pub.register_checkpoint(
                runtime_key="rt_pub",
                checkpoint_id="ckpt-ssrf",
                bundle=bundle,
            )

    # 5. 错误响应不得泄露 Authorization 头
    bearer_cfg = ControlPlaneClientConfig(base_url="https://cp.internal", auth_token="secret-bearer-tok")
    async with httpx.AsyncClient(
        base_url=bearer_cfg.base_url,
        transport=httpx.MockTransport(lambda _r: httpx.Response(500, text="boom")),
    ) as client:
        pub = RestCheckpointPublisher(bearer_cfg, client=client)
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await pub.register_checkpoint(
                runtime_key="rt_pub",
                checkpoint_id="ckpt-500",
                bundle=bundle,
            )
        assert "authorization" not in {k.lower() for k in exc_info.value.request.headers.keys()}


async def test_review_feedback_syncer_idempotent_dedup_and_isolation(tmp_path: Path) -> None:
    """RestReviewFeedbackSyncer 二次同步零重复写入 JSONL，并重建 INDEX.md 与拦截跨租户回执。"""
    lib = ExperienceLibrary(tmp_path, "rt_sync")
    lib.record_entry(
        make_experience_entry(
            entry_id="e1",
            domain="finance",
            checkpoint_id="ckpt-rej-1",
            epoch_id="1.3.0-aaa",
            attribution="helped",
            summary="初始经验",
            evidence_refs=("eval:1",),
        )
    )
    items = [
        {
            "runtimeKey": "rt_sync",
            "tenantScope": "tenant_a",
            "checkpointId": "ckpt-rej-1",
            "status": "rejected",
            "reviewNote": "缺少汇率异常处理",
            "reviewedByName": "alice",
            "reviewedAt": "2026-12-29T01:00:00+00:00",
        },
        {
            "runtimeKey": "rt_sync",
            "tenantScope": "tenant_a",
            "checkpointId": "ckpt-app-2",
            "status": "approved",
            "reviewNote": "",
            "reviewedBy": "bob",
            "reviewedAt": "2026-12-29T02:00:00+00:00",
        },
    ]
    seen_queries: list[dict[str, str]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_queries.append(dict(req.url.params))
        return httpx.Response(200, json=items)

    cfg = ControlPlaneClientConfig(base_url="https://cp.internal", auth_token="tok-sync")
    async with httpx.AsyncClient(base_url=cfg.base_url, transport=httpx.MockTransport(_handler)) as client:
        syncer = RestReviewFeedbackSyncer(
            cfg,
            lib,
            runtime_key="rt_sync",
            tenant_scope="tenant_a",
            client=client,
        )
        assert "tok-sync" not in repr(syncer)

        r1 = await syncer.sync()
        assert r1.fetched_count == 2
        assert r1.applied_count == 2
        assert r1.skipped_count == 0
        assert r1.last_cursor == "2026-12-29T02:00:00+00:00"
        assert seen_queries[0]["runtimeKey"] == "rt_sync"
        assert seen_queries[0]["tenantScope"] == "tenant_a"

        # 模拟服务端因 since >= 语义重复返回同一批条目：必须零重复写入
        r2 = await syncer.sync()
        assert r2.fetched_count == 2
        assert r2.applied_count == 0
        assert r2.skipped_count == 2
        assert seen_queries[1]["since"] == "2026-12-29T02:00:00+00:00"

    fin_reviews = lib.read_human_reviews("finance")
    gen_reviews = lib.read_human_reviews("general")
    assert len(fin_reviews) == 1
    assert fin_reviews[0]["approved"] is False
    assert fin_reviews[0]["note"] == "缺少汇率异常处理"
    assert len(gen_reviews) == 1
    assert gen_reviews[0]["approved"] is True
    assert gen_reviews[0]["note"] == "状态变更为 approved"

    idx = (lib.library_dir / "INDEX.md").read_text(encoding="utf-8")
    assert "[HUMAN:REJECTED]" in idx
    assert "[HUMAN:APPROVED]" in idx

    # 跨租户回执必须拒收
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "runtimeKey": "rt_sync",
                            "tenantScope": "tenant_b",
                            "checkpointId": "ckpt-leak",
                            "status": "approved",
                            "reviewedAt": "2026-12-29T03:00:00+00:00",
                        }
                    ]
                },
            )
        ),
    ) as client:
        syncer = RestReviewFeedbackSyncer(
            cfg,
            lib,
            runtime_key="rt_sync",
            tenant_scope="tenant_a",
            state_path=tmp_path / "other_state.json",
            client=client,
        )
        with pytest.raises(ValueError, match="tenant_scope 不匹配"):
            await syncer.sync()


class _FullLoopTarget:
    def __init__(self) -> None:
        self.runtime_key = "rt_loop"
        self.app_version = "1.3.0"
        self.app_base_commit = "cafebabe0123"
        self.tool_registry = ToolRegistry()

        async def _r(args: dict[str, Any], ctx: AgentContext) -> ToolResult:
            _ = (args, ctx)
            return ToolResult(ok=True, text="ok")

        self.tool_registry.register(
            ToolSpec(
                name="read_kpi",
                description="读 KPI",
                parameters_schema={"type": "object"},
                handler=_r,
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
            ToolCallRequest(call_id="r1", name="read_kpi", arguments={}),
            self.mode_spec,
            ctx,
        )
        return ProbeResult(proposal_id=proposal_id, passed_cases=1, total_cases=1)

    async def evaluate_three_sets(
        self,
        bundle: HarnessBundle,
        *,
        diag_cases: Sequence[TraceCase],
    ) -> ThreeSetEvaluation:
        _ = diag_cases
        if "improved" in bundle.system_prompts["system_0"]:
            return ThreeSetEvaluation(
                diag=EvalSetSummary(name="diag", pass_rate=1.0, sample_size=4, passed_count=4),
                regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=10, passed_count=10),
                holdout=EvalSetSummary(name="holdout", pass_rate=0.9, sample_size=10, passed_count=9),
                usage=TokenUsage(total_tokens=60),
                cost_usd=0.01,
                tool_error_rate=0.05,
                avg_steps=2.5,
            )
        return ThreeSetEvaluation(
            diag=EvalSetSummary(name="diag", pass_rate=0.5, sample_size=4, passed_count=2),
            regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=10, passed_count=10),
            holdout=EvalSetSummary(name="holdout", pass_rate=0.8, sample_size=10, passed_count=8),
            usage=TokenUsage(total_tokens=50),
            cost_usd=0.005,
            tool_error_rate=0.2,
            avg_steps=3.5,
        )


async def test_worker_full_bidirectional_control_plane_loop(tmp_path: Path) -> None:
    """EvolveWorker 启动前同步批注、晋升后注册 Checkpoint 并在终态完整填充三线得分与归档字段。"""
    target = _FullLoopTarget()
    ws = EpochGitWorkspace(tmp_path, target.runtime_key, tenant_scope="tenant_x")
    lib = ExperienceLibrary(tmp_path, target.runtime_key)
    saw_review_in_evidence = False

    class _Gen:
        async def generate(
            self,
            dimension: ProposalDimension,
            *,
            evidence_dir: Path,
            base_bundle: HarnessBundle,
            validation_feedback: tuple[str, ...] = (),
            attempt: int = 0,
        ) -> EvolveProposal | None:
            nonlocal saw_review_in_evidence
            _ = (base_bundle, validation_feedback, attempt)
            if dimension != "DOM":
                return None
            idx_path = evidence_dir / "EXPERIENCE_INDEX.md"
            saw_review_in_evidence = idx_path.is_file() and "上次驳回原因" in idx_path.read_text(encoding="utf-8")
            cand_text = "improved prompt read_kpi"
            return EvolveProposal(
                proposal_id="dom-win",
                dimension="DOM",
                bundle=HarnessBundle(
                    system_prompts={"system_0": cand_text},
                    surface_paths=("surface/prompt.md",),
                    tool_refs=("read_kpi",),
                ),
                rationale="纳入人工驳回建议",
                usage=TokenUsage(total_tokens=30),
                cost_usd=0.003,
            )

    engine = EvolveEngine(
        target,
        ws,
        lib,
        _Gen(),
        config=EvolveConfig(
            tenant_scope="tenant_x",
            gate_config=ThreeSetGateConfig(min_holdout_samples=10),
        ),
    )
    reported_events: list[dict[str, Any]] = []
    registered_payloads: list[dict[str, Any]] = []
    ts = 1_700_000_555

    def _cp_handler(req: httpx.Request) -> httpx.Response:
        _verify_hmac(req, "worker-hmac", "kid-w", ts)
        if req.method == "GET" and req.url.path == "/internal/evolve/reviews":
            return httpx.Response(
                200,
                json=[
                    {
                        "runtimeKey": "rt_loop",
                        "tenantScope": "tenant_x",
                        "checkpointId": "ckpt-prev",
                        "status": "rejected",
                        "reviewNote": "上次驳回原因：请强调指标口径",
                        "reviewedByName": "lead",
                        "reviewedAt": "2026-12-28T10:00:00+00:00",
                    }
                ],
            )
        if req.method == "POST" and req.url.path == "/internal/evolve/checkpoints":
            body = json.loads(req.content.decode("utf-8"))
            registered_payloads.append(body)
            return httpx.Response(
                201,
                json={
                    "checkpointId": body["checkpointId"],
                    "archiveUri": "s3://cp/rt_loop/ckpt-new.tar.gz",
                    "archiveSha256": body["archiveSha256"],
                },
            )
        if req.method == "POST" and req.url.path == "/internal/evolve/runs":
            reported_events.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    cp_cfg = ControlPlaneClientConfig(
        base_url="https://cp.internal",
        auth_mode="hmac",
        hmac_secret="worker-hmac",
        hmac_key_id="kid-w",
    )
    local_events: list[EvolveStageEvent] = []
    async with httpx.AsyncClient(base_url=cp_cfg.base_url, transport=httpx.MockTransport(_cp_handler)) as client:
        reporter = RestStageReporter(
            base_url=cp_cfg.base_url,
            auth_mode="hmac",
            hmac_secret="worker-hmac",
            hmac_key_id="kid-w",
            client=client,
            clock_fn=lambda: float(ts),
        )
        assert "worker-hmac" not in repr(reporter)

        async def _tee_reporter(ev: EvolveStageEvent) -> None:
            local_events.append(ev)
            await reporter(ev)

        pub = RestCheckpointPublisher(cp_cfg, client=client, clock_fn=lambda: float(ts))
        syncer = RestReviewFeedbackSyncer(
            cp_cfg,
            lib,
            runtime_key=target.runtime_key,
            tenant_scope="tenant_x",
            client=client,
            clock_fn=lambda: float(ts),
        )
        worker = EvolveWorker(
            engine,
            reporter=_tee_reporter,
            base_checkpoint_id="ckpt-prev",
            checkpoint_publisher=pub,
            review_feedback_syncer=syncer,
        )
        cases = [TraceCase(case_id="c1", runtime_key=target.runtime_key, tenant_scope="tenant_x")]
        out = await worker.run(evolve_run_id="run-loop-1", checkpoint_id="ckpt-new", cases=cases)

    assert out.final_stage == "awaiting_review"
    assert saw_review_in_evidence is True
    assert len(registered_payloads) == 1
    assert registered_payloads[0]["tenantScope"] == "tenant_x"
    assert registered_payloads[0]["parentId"] == "ckpt-prev"
    assert registered_payloads[0]["archiveBase64"] is not None
    assert registered_payloads[0]["evalSummary"]["gate_verdict"]["passed"] is True
    assert registered_payloads[0]["evalSummary"]["gatePassed"] is True

    # 校验终态 EvolveStageEvent 所有新增字段完整填充
    final_ev = local_events[-1]
    assert final_ev.stage == "awaiting_review"
    assert final_ev.tenant_scope == "tenant_x"
    assert final_ev.app_version == "1.3.0"
    assert final_ev.app_base_commit == "cafebabe0123"
    assert final_ev.dataset_sha256 is not None and len(final_ev.dataset_sha256) == 64
    assert final_ev.base_checkpoint_id == "ckpt-prev"
    assert final_ev.result_checkpoint_id == "ckpt-new"
    assert final_ev.diag_score == 1.0
    assert final_ev.regression_score == 1.0
    assert final_ev.holdout_score == 0.9
    assert final_ev.tool_error_rate == 0.05
    assert final_ev.avg_steps == 2.5
    assert final_ev.prompt_chars == len("improved prompt read_kpi")
    assert final_ev.overfit_suspected is False
    assert final_ev.archive_uri == "s3://cp/rt_loop/ckpt-new.tar.gz"
    assert final_ev.archive_sha256 is not None and len(final_ev.archive_sha256) == 64
    assert final_ev.eval_summary is not None and "gate_verdict" in final_ev.eval_summary
    assert final_ev.eval_summary["gatePassed"] is True

    # REST 上报载荷应剔除 None 字段，同时保留 timestamp 与 event_timestamp 且终态保留完整得分
    assert "diag_score" not in reported_events[0]
    assert reported_events[-1]["diag_score"] == 1.0
    assert reported_events[-1]["archive_uri"] == "s3://cp/rt_loop/ckpt-new.tar.gz"
    assert reported_events[-1]["timestamp"] == final_ev.timestamp
    assert reported_events[-1]["event_timestamp"] == final_ev.timestamp


async def test_worker_emits_failed_on_sync_and_register_errors(tmp_path: Path) -> None:
    """审阅同步或 Checkpoint 注册失败时，Worker 必须产出可观测 failed 终态。"""
    target = _FullLoopTarget()
    ws = EpochGitWorkspace(tmp_path, target.runtime_key)
    lib = ExperienceLibrary(tmp_path, target.runtime_key)

    class _DomWinGen:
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
                proposal_id="dom-ok",
                dimension="DOM",
                bundle=HarnessBundle(
                    system_prompts={"system_0": "improved read_kpi"},
                    surface_paths=("surface/prompt.md",),
                    tool_refs=("read_kpi",),
                ),
            )

    engine = EvolveEngine(
        target,
        ws,
        lib,
        _DomWinGen(),
        config=EvolveConfig(gate_config=ThreeSetGateConfig(min_holdout_samples=10)),
    )
    cp_cfg = ControlPlaneClientConfig(base_url="https://cp.internal", auth_token="tok")
    cases = [TraceCase(case_id="c1", runtime_key=target.runtime_key)]

    # 1. review sync 失败
    async with httpx.AsyncClient(
        base_url=cp_cfg.base_url,
        transport=httpx.MockTransport(lambda _r: httpx.Response(503)),
    ) as client:
        syncer = RestReviewFeedbackSyncer(cp_cfg, lib, runtime_key=target.runtime_key, client=client)
        worker = EvolveWorker(engine, review_feedback_syncer=syncer)
        out_sync_err = await worker.run(evolve_run_id="r-sync-err", checkpoint_id="ckpt-se", cases=cases)
    assert out_sync_err.final_stage == "failed"
    assert out_sync_err.error_message is not None and "review_feedback_sync failed" in out_sync_err.error_message

    # 2. checkpoint register 失败
    async with httpx.AsyncClient(
        base_url=cp_cfg.base_url,
        transport=httpx.MockTransport(lambda _r: httpx.Response(500)),
    ) as client:
        pub = RestCheckpointPublisher(cp_cfg, client=client)
        worker = EvolveWorker(engine, checkpoint_publisher=pub)
        out_pub_err = await worker.run(evolve_run_id="r-pub-err", checkpoint_id="ckpt-pe", cases=cases)
    assert out_pub_err.final_stage == "failed"
    assert out_pub_err.result is not None and out_pub_err.result.decision == "PROMOTE_CANDIDATE"
    assert out_pub_err.error_message is not None and "checkpoint_register failed" in out_pub_err.error_message


async def test_checkpoint_publisher_unwraps_data_envelope_and_mirrors_gate_passed() -> None:
    """RestCheckpointPublisher 应解包 `data` 信封并双写顶层 `gatePassed`。"""
    bundle = HarnessBundle(
        system_prompts={"system_0": "hello"},
        surface_paths=("surface/prompt.md",),
        tool_refs=("read_kpi",),
    )
    seen_payloads: list[dict[str, Any]] = []

    def _wrapped_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(
            201,
            json={
                "code": 0,
                "message": "ok",
                "data": {
                    "checkpointId": body["checkpointId"],
                    "archiveUri": "s3://wrapped/ckpt-env.tar.gz",
                    "archiveSha256": "a" * 64,
                },
            },
        )

    cfg = ControlPlaneClientConfig(base_url="https://cp.internal", auth_token="tok-env")
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(_wrapped_handler),
    ) as client:
        pub = RestCheckpointPublisher(cfg, client=client)
        resp = await pub.register_checkpoint(
            runtime_key="rt_env",
            checkpoint_id="ckpt-env",
            bundle=bundle,
            eval_summary={"diag": {"pass_rate": 0.2}, "gate_verdict": {"passed": False}},
        )

    assert resp["archiveUri"] == "s3://wrapped/ckpt-env.tar.gz"
    assert resp["archiveSha256"] == "a" * 64
    assert seen_payloads[0]["evalSummary"]["gate_verdict"]["passed"] is False
    assert seen_payloads[0]["evalSummary"]["gatePassed"] is False


async def test_worker_rejected_overfit_preserves_verdict_and_eval_summary(tmp_path: Path) -> None:
    """候选因过拟合被拒时，终态 EvolveStageEvent 仍须完整携带 overfit_suspected 与 gatePassed=False。"""

    class _OverfitTarget(_FullLoopTarget):
        async def evaluate_three_sets(
            self,
            bundle: HarnessBundle,
            *,
            diag_cases: Sequence[TraceCase],
        ) -> ThreeSetEvaluation:
            _ = diag_cases
            if "overfit" in bundle.system_prompts["system_0"]:
                # diag 大幅上涨而 holdout 下滑，触发过拟合判定
                return ThreeSetEvaluation(
                    diag=EvalSetSummary(name="diag", pass_rate=1.0, sample_size=10, passed_count=10),
                    regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=10, passed_count=10),
                    holdout=EvalSetSummary(name="holdout", pass_rate=0.5, sample_size=10, passed_count=5),
                    usage=TokenUsage(total_tokens=40),
                    cost_usd=0.004,
                )
            return ThreeSetEvaluation(
                diag=EvalSetSummary(name="diag", pass_rate=0.5, sample_size=10, passed_count=5),
                regression=EvalSetSummary(name="regression", pass_rate=1.0, sample_size=10, passed_count=10),
                holdout=EvalSetSummary(name="holdout", pass_rate=0.8, sample_size=10, passed_count=8),
                usage=TokenUsage(total_tokens=30),
                cost_usd=0.003,
            )

    class _OverfitGen:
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
                proposal_id="dom-overfit",
                dimension="DOM",
                bundle=HarnessBundle(
                    system_prompts={"system_0": "overfit prompt read_kpi"},
                    surface_paths=("surface/prompt.md",),
                    tool_refs=("read_kpi",),
                ),
            )

    target = _OverfitTarget()
    ws = EpochGitWorkspace(tmp_path, target.runtime_key)
    lib = ExperienceLibrary(tmp_path, target.runtime_key)
    engine = EvolveEngine(
        target,
        ws,
        lib,
        _OverfitGen(),
        config=EvolveConfig(gate_config=ThreeSetGateConfig(min_holdout_samples=10)),
    )
    events: list[EvolveStageEvent] = []
    worker = EvolveWorker(engine, reporter=lambda e: events.append(e))
    out = await worker.run(
        evolve_run_id="run-overfit",
        checkpoint_id="ckpt-overfit",
        cases=[TraceCase(case_id="c1", runtime_key=target.runtime_key)],
    )

    assert out.final_stage == "rejected"
    final_ev = events[-1]
    assert final_ev.stage == "rejected"
    assert final_ev.overfit_suspected is True
    assert final_ev.eval_summary is not None
    assert final_ev.eval_summary["gate_verdict"]["passed"] is False
    assert final_ev.eval_summary["gate_verdict"]["overfit_suspected"] is True
    assert final_ev.eval_summary["gatePassed"] is False


async def test_review_feedback_syncer_utc_cursor_comparison(tmp_path: Path) -> None:
    """RestReviewFeedbackSyncer 应按 UTC aware datetime 比较跨时区游标，不可解析时回退字符串比较。"""
    from tidaltolabs.agent_evolve.control_plane import _parse_utc_timestamp

    assert _parse_utc_timestamp("2026-12-29T10:00:00+08:00") == datetime(2026, 12, 29, 2, 0, 0, tzinfo=timezone.utc)
    assert _parse_utc_timestamp("2026-12-29T02:00:00Z") == datetime(2026, 12, 29, 2, 0, 0, tzinfo=timezone.utc)
    assert _parse_utc_timestamp("2026-12-29T02:00:00z") == datetime(2026, 12, 29, 2, 0, 0, tzinfo=timezone.utc)
    assert _parse_utc_timestamp("2026-12-29T02:00:00") == datetime(2026, 12, 29, 2, 0, 0, tzinfo=timezone.utc)
    assert _parse_utc_timestamp("   ") is None
    assert _parse_utc_timestamp("not-a-timestamp") is None

    lib = ExperienceLibrary(tmp_path, "rt_tz")
    cfg = ControlPlaneClientConfig(base_url="https://cp.internal", auth_token="tok-tz")

    # 1. 10:00+08:00 (02:00Z) 不应误超 03:00Z
    older_batch = [
        {
            "runtimeKey": "rt_tz",
            "tenantScope": "global",
            "checkpointId": "ckpt-tz-old",
            "status": "approved",
            "reviewedAt": "2026-12-29T10:00:00+08:00",
        }
    ]
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=older_batch)),
    ) as client:
        syncer = RestReviewFeedbackSyncer(
            cfg,
            lib,
            runtime_key="rt_tz",
            state_path=tmp_path / "tz_state_1.json",
            client=client,
        )
        r1 = await syncer.sync(since="2026-12-29T03:00:00Z")
        assert r1.applied_count == 1
        assert r1.last_cursor == "2026-12-29T03:00:00Z"

    # 2. 12:00+08:00 (04:00Z) 正确推进超过 03:00Z，且保留原始字符串；后续 03:30Z 不得回退
    newer_batch = [
        {
            "runtimeKey": "rt_tz",
            "tenantScope": "global",
            "checkpointId": "ckpt-tz-new",
            "status": "approved",
            "reviewedAt": "2026-12-29T12:00:00+08:00",
        },
        {
            "runtimeKey": "rt_tz",
            "tenantScope": "global",
            "checkpointId": "ckpt-tz-mid",
            "status": "rejected",
            "reviewedAt": "2026-12-29T03:30:00Z",
        },
    ]
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=newer_batch)),
    ) as client:
        syncer = RestReviewFeedbackSyncer(
            cfg,
            lib,
            runtime_key="rt_tz",
            state_path=tmp_path / "tz_state_2.json",
            client=client,
        )
        r2 = await syncer.sync(since="2026-12-29T03:00:00Z")
        assert r2.applied_count == 2
        assert r2.last_cursor == "2026-12-29T12:00:00+08:00"

    # 3. 不可解析时间格式回退字符串比较
    fallback_batch = [
        {
            "runtimeKey": "rt_tz",
            "tenantScope": "global",
            "checkpointId": "ckpt-raw-low",
            "status": "approved",
            "reviewedAt": "cursor-000",
        },
        {
            "runtimeKey": "rt_tz",
            "tenantScope": "global",
            "checkpointId": "ckpt-raw-high",
            "status": "approved",
            "reviewedAt": "cursor-002",
        },
    ]
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=fallback_batch)),
    ) as client:
        syncer = RestReviewFeedbackSyncer(
            cfg,
            lib,
            runtime_key="rt_tz",
            state_path=tmp_path / "tz_state_3.json",
            client=client,
        )
        r3 = await syncer.sync(since="cursor-001")
        assert r3.applied_count == 2
        assert r3.last_cursor == "cursor-002"

    # 4. 无时区时间字符串默认按 UTC 处理
    naive_batch = [
        {
            "runtimeKey": "rt_tz",
            "tenantScope": "global",
            "checkpointId": "ckpt-naive",
            "status": "approved",
            "reviewedAt": "2026-12-29T05:00:00",
        }
    ]
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=naive_batch)),
    ) as client:
        syncer = RestReviewFeedbackSyncer(
            cfg,
            lib,
            runtime_key="rt_tz",
            state_path=tmp_path / "tz_state_4.json",
            client=client,
        )
        r4 = await syncer.sync(since="2026-12-29T12:00:00+08:00")
        assert r4.applied_count == 1
        assert r4.last_cursor == "2026-12-29T05:00:00"


def _parse_multipart_parts(req: httpx.Request) -> tuple[dict[str, bytes], dict[str, tuple[str | None, str, bytes]]]:
    """解析 multipart/form-data 请求体为普通表单字段与文件字段映射。"""
    content_type = req.headers.get("Content-Type", "")
    assert content_type.startswith("multipart/form-data; boundary=")
    raw_message = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + req.content
    msg = BytesParser(policy=policy.default).parsebytes(raw_message)
    fields: dict[str, bytes] = {}
    files: dict[str, tuple[str | None, str, bytes]] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        assert isinstance(name, str)
        body = part.get_payload(decode=True)
        assert isinstance(body, bytes)
        if filename is not None:
            files[name] = (filename, part.get_content_type(), body)
        else:
            fields[name] = body
    return fields, files


async def test_checkpoint_publisher_multipart_upload_and_validation(tmp_path: Path) -> None:
    """RestCheckpointPublisher 在 multipart 模式下正确编码、保真 boundary、精确 HMAC 签名并兼容 data 信封。"""
    archive_file = tmp_path / "ckpt-mp.tar.gz"
    archive_bytes = b"\x1f\x8b\x08\x00multipart-binary-payload-\xff\x00\xfe"
    archive_file.write_bytes(archive_bytes)
    archive_sha = hashlib.sha256(archive_bytes).hexdigest()

    bundle = HarnessBundle(
        system_prompts={"system_0": "multipart test"},
        surface_paths=("surface/prompt.md",),
        tool_refs=("read_kpi",),
    )
    expected_bundle_sha = hashlib.sha256(
        canonical_json_dumps(bundle.to_dict()).encode("utf-8")
    ).hexdigest()

    ts = 1_700_000_789
    seen_requests: list[tuple[dict[str, bytes], dict[str, tuple[str | None, str, bytes]]]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST"
        assert req.url.path == "/internal/evolve/checkpoints"
        _verify_hmac(req, "mp-secret", "wk-mp", ts)
        fields, files = _parse_multipart_parts(req)
        seen_requests.append((fields, files))
        payload = json.loads(fields["payload"].decode("utf-8"))
        return httpx.Response(
            201,
            json={
                "code": 0,
                "data": {
                    "checkpointId": payload["checkpointId"],
                    "archiveUri": f"s3://mp/{payload['checkpointId']}.tar.gz",
                    "archiveSha256": payload["archiveSha256"],
                },
            },
        )

    cfg = ControlPlaneClientConfig(
        base_url="https://cp.internal",
        auth_mode="hmac",
        hmac_secret="mp-secret",
        hmac_key_id="wk-mp",
    )
    async with httpx.AsyncClient(
        base_url=cfg.base_url,
        transport=httpx.MockTransport(_handler),
    ) as client:
        pub = RestCheckpointPublisher(cfg, client=client, clock_fn=lambda: float(ts))

        # 1. 非法 upload_mode 必须抛 ValueError
        with pytest.raises(ValueError, match="upload_mode"):
            await pub.register_checkpoint(
                runtime_key="rt_mp",
                checkpoint_id="ckpt-bad-mode",
                bundle=bundle,
                upload_mode="raw",  # type: ignore[arg-type]
            )

        # 2. multipart + 本地归档
        res_with_file = await pub.register_checkpoint(
            runtime_key="rt_mp",
            checkpoint_id="ckpt-mp-1",
            bundle=bundle,
            archive_path=archive_file,
            eval_summary={"gate_verdict": {"passed": True}},
            upload_mode="multipart",
        )
        assert res_with_file["archiveUri"] == "s3://mp/ckpt-mp-1.tar.gz"
        assert res_with_file["archiveSha256"] == archive_sha
        fields1, files1 = seen_requests[0]
        payload1 = json.loads(fields1["payload"].decode("utf-8"))
        assert "archiveBase64" not in payload1
        assert payload1["archiveSha256"] == archive_sha
        assert payload1["contentSha256"] == expected_bundle_sha
        assert payload1["evalSummary"]["gatePassed"] is True
        assert "archive" in files1
        filename1, content_type1, raw1 = files1["archive"]
        assert filename1 == "ckpt-mp-1.tar.gz"
        assert content_type1 == "application/gzip"
        assert raw1 == archive_bytes

        # 3. multipart 无本地归档（仅传 archive_uri）仍须保持 multipart/form-data
        res_no_file = await pub.register_checkpoint(
            runtime_key="rt_mp",
            checkpoint_id="ckpt-mp-2",
            bundle=bundle,
            archive_uri="https://storage.internal/ckpt-mp-2.tar.gz",
            archive_sha256=archive_sha,
            upload_mode="multipart",
        )
        assert res_no_file["archiveUri"] == "s3://mp/ckpt-mp-2.tar.gz"
        fields2, files2 = seen_requests[1]
        payload2 = json.loads(fields2["payload"].decode("utf-8"))
        assert "archiveBase64" not in payload2
        assert payload2["archiveUri"] == "https://storage.internal/ckpt-mp-2.tar.gz"
        assert payload2["archiveSha256"] == archive_sha
        assert files2 == {}

    # 4. multipart 下仍执行 max_response_bytes 上限校验
    bounded_cfg = ControlPlaneClientConfig(
        base_url="https://cp.internal",
        auth_token="tok-bounded",
        max_response_bytes=32,
    )
    async with httpx.AsyncClient(
        base_url=bounded_cfg.base_url,
        transport=httpx.MockTransport(lambda _r: httpx.Response(201, json={"archiveUri": "x" * 128})),
    ) as client:
        pub = RestCheckpointPublisher(bounded_cfg, client=client)
        with pytest.raises(ValueError, match="max_response_bytes"):
            await pub.register_checkpoint(
                runtime_key="rt_mp",
                checkpoint_id="ckpt-mp-big",
                bundle=bundle,
                archive_path=archive_file,
                upload_mode="multipart",
            )

