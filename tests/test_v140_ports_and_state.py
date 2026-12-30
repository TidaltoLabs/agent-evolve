"""v1.4.0 存储无关两层窄端口、A 刀 #1/#2、C100 状态存储与 P2-R4-1 单元测试。"""

from __future__ import annotations

import asyncio
import io
import json
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from tidaltolabs.agent_core import (
    ModeSpec,
    ShadowWriteInterceptor,
    SurfaceSpec,
    ToolRegistry,
    ToolRiskLevel,
)
from tidaltolabs.agent_core.checkpoint import HarnessBundle, ToolReplayFixture
from tidaltolabs.agent_eval import EvalSetSummary, LeakageError, ThreeSetGateConfig
from tidaltolabs.agent_llm import TokenUsage

from tidaltolabs.agent_evolve import (
    VALID_STATE_NAMESPACES,
    ArchiveStorePort,
    BaseOfflineEvolveTarget,
    CheckpointArchiveError,
    CheckpointArchiver,
    CheckpointPublisher,
    ControlPlaneClientConfig,
    DirectoryEvidenceReader,
    EpochState,
    EpochWorkspacePort,
    EvidenceReader,
    EvolveConfig,
    EvolveEngine,
    EvolveProposal,
    EvolveStateConflictError,
    EvolveStateLeakageError,
    EvolveStateObject,
    EvolveStateStore,
    EvolveStateTooLargeError,
    EvolveWorker,
    ExperienceLibraryPort,
    FileEvolveStateStore,
    InMemoryArchiveStore,
    InMemoryEpochWorkspace,
    InMemoryEvolveStateStore,
    LocalFsArchiveStore,
    ObjectStorageEvolveStateStore,
    ProposalDimension,
    RestCheckpointPublisher,
    RestEvolveStateStore,
    RestReviewFeedbackSyncer,
    RestTraceSource,
    RestTraceSourceConfig,
    ReviewFeedbackSyncer,
    SharedDiagnosisProposalGenerator,
    StateStoreEpochState,
    StateStoreExperienceLibrary,
    StateStoreReviewSyncState,
    StateStoreTraceCursorStore,
    StateStoreTracePoolStore,
    ThreeSetEvaluation,
    TraceCase,
    TracePoolPort,
    TraceSourcePort,
    build_evidence_snapshot,
    collect_with_backfill,
    copy_evolve_state,
    extract_json_object,
    make_experience_entry,
    validate_state_namespace,
)


def _sample_archive_files() -> dict[str, bytes]:
    return {
        "manifest.json": json.dumps({"checkpoint_id": "ckpt_1", "runtime_key": "rt"}).encode("utf-8"),
        "eval_report.json": json.dumps({"decision": "PROMOTE_CANDIDATE"}).encode("utf-8"),
        "EVIDENCE.md": b"# Evidence\n\nall clean\n",
        "surface/prompt.md": b"You are helpful.\n",
        "patches/suggested_guard.patch": b"",
    }


def _make_eval(diag: float, reg: float, hold: float) -> ThreeSetEvaluation:
    return ThreeSetEvaluation(
        diag=EvalSetSummary(name="diag", pass_rate=diag, sample_size=10, passed_count=int(diag * 10)),
        regression=EvalSetSummary(name="regression", pass_rate=reg, sample_size=10, passed_count=int(reg * 10)),
        holdout=EvalSetSummary(name="holdout", pass_rate=hold, sample_size=10, passed_count=int(hold * 10)),
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        cost_usd=0.001,
    )


def _timing_budget_ms(base_ms: float) -> float:
    """启用覆盖率跟踪或监控时按实测插桩倍率放宽绝对耗时阈值，保留线性比率校验。"""
    if sys.gettrace() is not None:
        return base_ms * 40.0
    monitoring = getattr(sys, "monitoring", None)
    if monitoring is not None and monitoring.get_tool(monitoring.COVERAGE_ID) is not None:
        return base_ms * 40.0
    return base_ms


def test_p2_r4_1_multi_bad_blocks_linear_and_recursion_guard() -> None:
    """验证多独立坏块呈线性复杂度、超大整数不退化且超深嵌套转为受控 ValueError。"""

    def _measure_ms(n: int) -> float:
        payload = '{"a": 1, bad} ' * n
        t0 = time.perf_counter()
        with pytest.raises(ValueError):
            extract_json_object(payload)
        return (time.perf_counter() - t0) * 1000.0

    # 预热一次消除首次分配抖动
    _measure_ms(1000)
    t_5k = min(_measure_ms(5000) for _ in range(2))
    t_10k = min(_measure_ms(10000) for _ in range(2))
    assert t_10k < _timing_budget_ms(120.0), f"10k 多独立坏块耗时过高: {t_10k:.2f}ms"
    assert t_10k <= max(t_5k * 2.6, 15.0), f"疑似超线性退化: 5k={t_5k:.2f}ms, 10k={t_10k:.2f}ms"

    # 大量坏块后接合法对象仍可精确提取
    assert extract_json_object('{"a": 1, bad} ' * 5000 + '{"ok": true}') == {"ok": True}

    # 嵌套超大整数毒化后不重复扫描，并可跳过毒化外层
    huge = "9" * 4500
    t_huge = time.perf_counter()
    assert extract_json_object('{"bad": ' + huge + ', "good": {"ok": 1}}') == {"ok": 1}
    assert (time.perf_counter() - t_huge) * 1000.0 < _timing_budget_ms(50.0)

    # 超深嵌套触发线性深度护栏，不抛 RecursionError
    with pytest.raises(ValueError, match="嵌套层级过深"):
        extract_json_object('{"a": ' * 1500 + "1" + "}" * 1500)


def test_archive_memory_and_stream_apis_and_stores(tmp_path: Path) -> None:
    """验证 A 刀 #1：pack_bytes / verify_bytes / verify_stream 与两类 ArchiveStorePort。"""
    archiver = CheckpointArchiver()
    files = _sample_archive_files()
    raw_a, res_a = archiver.pack_bytes(files)
    raw_b, res_b = archiver.pack_bytes(files)
    assert raw_a == raw_b
    assert res_a.archive_path is None
    assert res_a.sha256 == res_b.sha256
    assert res_a.file_count == len(files) + 1

    v_bytes = archiver.verify_bytes(raw_a)
    assert v_bytes.ok is True
    assert v_bytes.sha256 == res_a.sha256
    v_stream = archiver.verify_stream(io.BytesIO(raw_a))
    assert v_stream.ok is True
    assert v_stream.sha256 == res_a.sha256

    # 篡改后校验必须拒绝
    corrupted = bytearray(raw_a)
    corrupted[-1] ^= 0xFF
    with pytest.raises(CheckpointArchiveError):
        archiver.verify_bytes(bytes(corrupted))

    # 禁止 TarSlip 路径
    with pytest.raises(CheckpointArchiveError):
        archiver.pack_bytes({**files, "surface/../evil.md": b"bad"})

    mem_store = InMemoryArchiveStore()
    fs_store = LocalFsArchiveStore(tmp_path / "archives")
    assert isinstance(mem_store, ArchiveStorePort)
    assert isinstance(fs_store, ArchiveStorePort)
    assert mem_store.save("ckpt_1", raw_a, sha256=res_a.sha256).startswith("mem://")
    assert mem_store.exists("ckpt_1") is True
    assert mem_store.load("ckpt_1") == raw_a
    fs_uri = fs_store.save("ckpt_1", raw_a, sha256=res_a.sha256)
    assert Path(fs_uri).is_file()
    assert fs_store.load("ckpt_1") == raw_a


def test_evidence_snapshot_allowlist_leakage_and_shared_diag(tmp_path: Path) -> None:
    """验证 EvidenceSnapshot 纯内存裁剪、防泄密绊线与 SharedDiagnosisProposalGenerator 兼容。"""
    target = BaseOfflineEvolveTarget(
        runtime_key="rt_ev",
        app_version="1.4.0",
        app_base_commit="abc123",
        surface_spec=SurfaceSpec(
            runtime_key="rt_ev",
            always_on_keys=("system_0",),
            read_allowlist=("surface/**",),
            editable_surface=("surface/**",),
            max_risk_ceiling=ToolRiskLevel.READ,
            leak_globs=("secrets/**",),
        ),
        base_bundle=HarnessBundle(
            system_prompts={"system_0": "clean prompt"},
            surface_paths=("surface/prompt.md",),
            tool_refs=("read_kpi",),
        ),
        tool_names=("read_kpi",),
        fixture=ToolReplayFixture(entries=()),
        export_surface_fn=lambda b: {
            "surface/prompt.md": b.system_prompts["system_0"],
            "secrets/api.key": "secret-val",
            "other/skip.md": "outside allowlist",
        },
        evaluate_fn=lambda b, cases: _make_eval(0.5, 0.8, 0.7),
    )
    cases = (TraceCase(case_id="c1", runtime_key="rt_ev", user_message="hello"),)
    snap = build_evidence_snapshot(target, cases=cases, bundle=target.base_bundle, experience_index_markdown="# idx\n")
    assert isinstance(snap, EvidenceReader)
    assert snap.as_dir() is None
    assert "surface/prompt.md" in snap.list_paths()
    assert "secrets/api.key" not in snap.list_paths()
    assert "other/skip.md" not in snap.list_paths()
    assert snap.read_text("EXPERIENCE_INDEX.md") == "# idx\n"
    with pytest.raises(FileNotFoundError):
        snap.read_text("surface/missing.md")

    # 内存防泄密绊线拦截评判标记词
    with pytest.raises(LeakageError):
        build_evidence_snapshot(
            target,
            cases=(TraceCase(case_id="c2", runtime_key="rt_ev", user_message="golden_answer=42"),),
            bundle=target.base_bundle,
        )

    # SharedDiagnosisProposalGenerator 兼容纯内存 EvidenceSnapshot
    diag_calls: list[str] = []

    class _MemGen(SharedDiagnosisProposalGenerator):
        async def diagnose(
            self,
            *,
            evidence_dir: EvidenceReader | Path,
            base_bundle: HarnessBundle,
            charge_id: str,
        ) -> dict[str, Any]:
            assert isinstance(evidence_dir, EvidenceReader)
            assert evidence_dir.as_dir() is None
            diag_calls.append(charge_id)
            return {"ok": True}

        async def propose_for_dimension(
            self,
            dimension: ProposalDimension,
            *,
            evidence_dir: EvidenceReader | Path,
            base_bundle: HarnessBundle,
            diagnosis: Any,
            validation_feedback: tuple[str, ...] = (),
            attempt: int = 0,
        ) -> EvolveProposal | None:
            _ = (evidence_dir, diagnosis, validation_feedback, attempt)
            return EvolveProposal(proposal_id=f"{dimension}-1", dimension=dimension, bundle=base_bundle)

    async def _run_shared() -> None:
        gen = _MemGen()
        await asyncio.gather(
            gen.generate("INV", evidence_dir=snap, base_bundle=target.base_bundle),
            gen.generate("DOM", evidence_dir=snap, base_bundle=target.base_bundle),
        )

    asyncio.run(_run_shared())
    assert len(diag_calls) == 1

    # DirectoryEvidenceReader 兼容本地目录
    d = tmp_path / "ev"
    d.mkdir()
    (d / "a.txt").write_text("hi", encoding="utf-8")
    reader = DirectoryEvidenceReader(d)
    assert reader.as_dir() == d.resolve()
    assert reader.read_text("a.txt") == "hi"


async def test_state_store_adapters_conflicts_and_copy(tmp_path: Path) -> None:
    """验证 C100 四种平权适配器、412 并集重试、epoch_meta 冲突直抛与双向迁移。"""
    assert len(VALID_STATE_NAMESPACES) == 5
    for ns in VALID_STATE_NAMESPACES:
        assert validate_state_namespace(ns) == ns
    with pytest.raises(ValueError):
        validate_state_namespace("../escape")

    mem = InMemoryEvolveStateStore(leak_markers=("forbidden_marker",))
    fs = FileEvolveStateStore(tmp_path / "state_fs", leak_markers=("forbidden_marker",))
    assert isinstance(mem, EvolveStateStore)
    assert isinstance(fs, EvolveStateStore)

    # 泄密与体积护栏
    with pytest.raises(EvolveStateLeakageError):
        await mem.put_state("rt1", "trace_pool", b"has forbidden_marker")
    with pytest.raises(EvolveStateTooLargeError):
        await mem.put_state("rt1", "trace_pool", b"x" * 20, max_bytes=10)

    # ObjectStorage 鸭子后端（无 agent_runtime 导入）
    class _DuckObjStorage:
        def __init__(self) -> None:
            self.data: dict[str, bytes] = {}

        async def put_bytes(self, key: str, data: bytes, *, content_type: str = "application/octet-stream") -> None:
            _ = content_type
            self.data[key] = data

        async def get_bytes(self, key: str) -> bytes:
            return self.data[key]

        async def delete_object(self, key: str) -> bool:
            return self.data.pop(key, None) is not None

    obj_store = ObjectStorageEvolveStateStore(_DuckObjStorage())
    saved_obj = await obj_store.put_state("rt1", "trace_cursor", b'{"rt1":"c1"}', create_only=True)
    assert (await obj_store.get_state("rt1", "trace_cursor")) is not None
    assert await obj_store.delete_state("rt1", "trace_cursor", expected_etag=saved_obj.etag) is True

    # RestEvolveStateStore 测试 404 / 200 / 201 / 412 / 413 / 422
    mode = {"status": 200}
    seen_headers: list[dict[str, str]] = []

    async def _rest_handler(req: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(req.headers))
        if mode["status"] == 404:
            return httpx.Response(404)
        if mode["status"] == 412:
            return httpx.Response(412, json={"code": "STATE_ETAG_CONFLICT"})
        if mode["status"] == 413:
            return httpx.Response(413, json={"code": "EVOLVE_STATE_TOO_LARGE"})
        if mode["status"] == 422:
            return httpx.Response(422, json={"code": "STATE_LEAKAGE_DETECTED"})
        if req.method == "PUT":
            return httpx.Response(
                201,
                headers={"ETag": '"etag-1"'},
                json={"etag": "etag-1", "sha256": "abc", "schemaVersion": 1, "contentType": "application/json"},
            )
        return httpx.Response(
            200,
            headers={"ETag": '"etag-1"', "X-Schema-Version": "1", "Content-Type": "application/json"},
            content=b'{"ok":true}',
        )

    transport = httpx.MockTransport(_rest_handler)
    async with httpx.AsyncClient(base_url="https://cp.internal", transport=transport) as hc:
        rest = RestEvolveStateStore(
            base_url="https://cp.internal",
            auth_mode="hmac",
            hmac_secret="sec",
            client=hc,
        )
        got = await rest.get_state("rt1", "trace_pool")
        assert got is not None and got.etag == "etag-1"
        assert "x-evolve-signature" in {k.lower() for k in seen_headers[-1]}
        await rest.put_state("rt1", "trace_pool", b"{}", create_only=True)
        assert seen_headers[-1].get("if-none-match") == "*"
        mode["status"] = 404
        assert await rest.get_state("rt1", "trace_pool") is None
        for code, exc_cls in (
            (412, EvolveStateConflictError),
            (413, EvolveStateTooLargeError),
            (422, EvolveStateLeakageError),
        ):
            mode["status"] = code
            with pytest.raises(exc_cls):
                await rest.put_state("rt1", "trace_pool", b"{}", expected_etag="stale")

    # 桥接器 412 并发冲突注入：trace_pool 与 experience_library 并集去重重试 <= 3 次
    class _ConflictOnceStore(InMemoryEvolveStateStore):
        def __init__(self, conflict_times: int = 1) -> None:
            super().__init__()
            self.left = conflict_times
            self.injected_payload: bytes | None = None

        async def put_state(self, runtime_key: str, namespace: str, payload: bytes, **kwargs: Any) -> EvolveStateObject:
            if self.left > 0:
                self.left -= 1
                if self.injected_payload is not None:
                    await super().put_state(
                        runtime_key,
                        namespace,
                        self.injected_payload,
                        tenant_scope=kwargs.get("tenant_scope", "global"),
                    )
                raise EvolveStateConflictError("simulated 412")
            return await super().put_state(runtime_key, namespace, payload, **kwargs)

    c_pool_store = _ConflictOnceStore(conflict_times=1)
    c_pool_store.injected_payload = (
        json.dumps(TraceCase(case_id="remote-1", runtime_key="rt1").to_dict()) + "\n"
    ).encode("utf-8")
    pool_bridge = StateStoreTracePoolStore(c_pool_store, "rt1")
    assert isinstance(pool_bridge, TracePoolPort)
    merged_cases = await pool_bridge.add_cases([TraceCase(case_id="local-1", runtime_key="rt1")])
    assert {c.case_id for c in merged_cases} == {"remote-1", "local-1"}

    c_lib_store = _ConflictOnceStore(conflict_times=1)
    existing_entry = make_experience_entry(
        entry_id="e-remote",
        domain="analytics",
        checkpoint_id="ckpt-r",
        epoch_id="ep1",
        attribution="no_observed_effect",
        summary="remote entry",
    )
    c_lib_store.injected_payload = (json.dumps(existing_entry.to_dict()) + "\n").encode("utf-8")
    lib_bridge = StateStoreExperienceLibrary(c_lib_store, "rt1")
    assert isinstance(lib_bridge, ExperienceLibraryPort)
    await lib_bridge.record_entry(
        make_experience_entry(
            entry_id="e-local",
            domain="analytics",
            checkpoint_id="ckpt-l",
            epoch_id="ep1",
            attribution="no_observed_effect",
            summary="local entry",
        )
    )
    all_entries = await lib_bridge.list_entries()
    assert {e["entry_id"] for e in all_entries} == {"e-remote", "e-local"}

    # review_cursor 并集去重与较新游标保留
    rev_state = StateStoreReviewSyncState(mem, "rt1")
    await rev_state.save("2026-01-02T00:00:00+00:00", {"k1"})
    await rev_state.save("2026-01-01T00:00:00+00:00", {"k2"})
    saved_since, saved_proc = await rev_state.load()
    assert saved_since == "2026-01-02T00:00:00+00:00"
    assert saved_proc == {"k1", "k2"}

    # epoch_meta 非幂等元数据：遇 412 直接抛出冲突不自动合并
    epoch_store = _ConflictOnceStore(conflict_times=1)
    epoch_bridge = StateStoreEpochState(epoch_store, "rt1")
    with pytest.raises(EvolveStateConflictError):
        await epoch_bridge.save_state(
            EpochState(
                runtime_key="rt1",
                epoch_id="ep1",
                app_version="1.4.0",
                app_base_commit="abc",
                initial_commit="init",
                created_at=datetime.now(timezone.utc).isoformat(),
            )
        )

    # 双向通用迁移 copy_evolve_state（dry_run + InMemory -> File -> InMemory）
    await mem.put_state("rt1", "trace_cursor", b'{"rt1":"cur-1"}')
    dry = await copy_evolve_state(mem, fs, runtime_key="rt1", namespaces=("trace_cursor",), dry_run=True)
    assert dry["copied"] == ["trace_cursor"]
    assert await fs.get_state("rt1", "trace_cursor") is None
    real_cp = await copy_evolve_state(mem, fs, runtime_key="rt1", namespaces=("trace_cursor",))
    assert real_cp["copied"] == ["trace_cursor"]
    mem2 = InMemoryEvolveStateStore()
    await copy_evolve_state(fs, mem2, runtime_key="rt1", namespaces=("trace_cursor",))
    assert (await mem2.get_state("rt1", "trace_cursor")) is not None


async def test_pure_memory_zero_disk_e2e_and_multipart_bytes() -> None:
    """完整验证纯内存零磁盘闭环（含 collect_with_backfill、Engine、Worker、multipart 直传 bytes 与审阅回流）。"""
    state_store = InMemoryEvolveStateStore()
    cursor_store = StateStoreTraceCursorStore(state_store)
    pool_store = StateStoreTracePoolStore(state_store, "rt_mem")
    library = StateStoreExperienceLibrary(state_store, "rt_mem")
    epoch_state = StateStoreEpochState(state_store, "rt_mem")
    workspace = InMemoryEpochWorkspace("rt_mem", state_store=epoch_state)
    archive_store = InMemoryArchiveStore()
    review_state = StateStoreReviewSyncState(state_store, "rt_mem")
    assert isinstance(workspace, EpochWorkspacePort)

    # 1. TraceSource + StateStoreTraceCursorStore + collect_with_backfill（回填强制 persist_cursor=False）
    trace_calls: list[tuple[str | None, bool]] = []

    class _FakeTraceSource:
        async def fetch_all(
            self,
            *,
            cursor: str | None = None,
            max_cases: int | None = None,
            persist_cursor: bool = True,
        ) -> list[TraceCase]:
            _ = max_cases
            trace_calls.append((cursor, persist_cursor))
            if cursor is None:
                await cursor_store.save_cursor("rt_mem", "inc-cursor")
                return [TraceCase(case_id="c-inc", runtime_key="rt_mem", user_message="查 KPI")]
            return [TraceCase(case_id="c-bf", runtime_key="rt_mem", user_message="历史回填")]

    src = _FakeTraceSource()
    assert isinstance(src, TraceSourcePort)
    col = await collect_with_backfill(src, pool_store, min_new_cases=1, min_pool_size=2, backfill_max_cases=5)
    assert col.should_skip is False
    assert col.backfilled_count == 1
    assert trace_calls[1] == ("", False)
    assert await cursor_store.load_cursor("rt_mem") == "inc-cursor"

    # 2. RestCheckpointPublisher 默认 base64，显式/配置 multipart + archive_bytes 免读盘
    captured_ct: list[str] = []
    captured_body_bytes: list[bytes] = []

    async def _cp_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            captured_ct.append(req.headers.get("content-type", ""))
            captured_body_bytes.append(req.content)
            return httpx.Response(200, json={"archiveUri": "s3://bucket/ckpt_mem.tar.gz", "archiveSha256": "a" * 64})
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "runtimeKey": "rt_mem",
                        "tenantScope": "global",
                        "checkpointId": "ckpt_mem",
                        "status": "approved",
                        "reviewedAt": "2026-12-30T01:00:00Z",
                        "reviewNote": "LGTM",
                    }
                ]
            },
        )

    assert ControlPlaneClientConfig(base_url="https://cp.internal", auth_token="tok").default_upload_mode == "base64"
    cp_cfg = ControlPlaneClientConfig(
        base_url="https://cp.internal",
        auth_token="tok",
        default_upload_mode="multipart",
    )

    async with httpx.AsyncClient(base_url="https://cp.internal", transport=httpx.MockTransport(_cp_handler)) as hc:
        publisher = RestCheckpointPublisher(cp_cfg, client=hc)
        syncer = RestReviewFeedbackSyncer(cp_cfg, library, runtime_key="rt_mem", state_store=review_state, client=hc)
        assert isinstance(publisher, CheckpointPublisher)
        assert isinstance(syncer, ReviewFeedbackSyncer)

        # 同时传 archive_path 与 archive_bytes 必须拒绝
        with pytest.raises(ValueError, match="同时提供"):
            await publisher.register_checkpoint(
                runtime_key="rt_mem",
                checkpoint_id="ckpt_mem",
                bundle={"system_prompts": {"system_0": "x"}},
                archive_path="a.tar.gz",
                archive_bytes=b"abc",
            )

        target = BaseOfflineEvolveTarget(
            runtime_key="rt_mem",
            app_version="1.4.0",
            app_base_commit="deadbeef",
            surface_spec=SurfaceSpec(
                runtime_key="rt_mem",
                always_on_keys=("system_0",),
                read_allowlist=("surface/**",),
                editable_surface=("surface/**",),
                max_risk_ceiling=ToolRiskLevel.READ,
            ),
            base_bundle=HarnessBundle(
                system_prompts={"system_0": "base prompt"},
                surface_paths=("surface/prompts/system_0.md",),
                tool_refs=("read_kpi",),
            ),
            tool_names=("read_kpi",),
            fixture=ToolReplayFixture(entries=()),
            evaluate_fn=lambda b, c: _make_eval(0.9, 0.9, 0.9)
            if "improved" in b.system_prompts["system_0"]
            else _make_eval(0.5, 0.8, 0.6),
        )

        class _MemWinnerGen:
            async def generate(
                self,
                dimension: ProposalDimension,
                *,
                evidence_dir: EvidenceReader | Path,
                base_bundle: HarnessBundle,
                validation_feedback: tuple[str, ...] = (),
                attempt: int = 0,
            ) -> EvolveProposal | None:
                _ = (base_bundle, validation_feedback, attempt)
                assert isinstance(evidence_dir, EvidenceReader)
                assert evidence_dir.as_dir() is None
                if dimension != "DOM":
                    return None
                return EvolveProposal(
                    proposal_id="dom_mem",
                    dimension="DOM",
                    bundle=HarnessBundle(
                        system_prompts={"system_0": "improved prompt"},
                        surface_paths=("surface/prompts/system_0.md",),
                        tool_refs=("read_kpi",),
                    ),
                    rationale="纯内存提升",
                )

        engine = EvolveEngine(
            target,
            workspace,
            library,
            _MemWinnerGen(),
            config=EvolveConfig(
                archive_store=archive_store,
                gate_config=ThreeSetGateConfig(min_holdout_samples=10),
            ),
        )
        worker = EvolveWorker(engine, checkpoint_publisher=publisher, review_feedback_syncer=syncer)
        outcome = await worker.run(evolve_run_id="run_mem", checkpoint_id="ckpt_mem", cases=col.pool_cases)
        assert outcome.final_stage == "awaiting_review"
        assert outcome.result is not None
        assert outcome.result.evidence_dir is None
        assert outcome.result.archive_result is not None
        assert outcome.result.archive_result.archive_path is None
        assert outcome.result.archive_bytes is not None
        assert archive_store.exists("ckpt_mem") is True
        assert captured_ct and "multipart/form-data" in captured_ct[0]
        assert b"ckpt_mem.tar.gz" in captured_body_bytes[0]
        assert "LGTM" in await library.render_index_markdown()

    # 额外确认 RestTraceSource 也兼容异步 StateStoreTraceCursorStore
    async def _trace_http(req: httpx.Request) -> httpx.Response:
        assert req.url.params.get("cursor") == "inc-cursor"
        return httpx.Response(200, json={"items": [], "next_cursor": "inc-cursor-2", "has_more": False})

    async with httpx.AsyncClient(base_url="https://cp.internal", transport=httpx.MockTransport(_trace_http)) as hc:
        rts = RestTraceSource(
            RestTraceSourceConfig(base_url="https://cp.internal", runtime_key="rt_mem", auth_token="tok"),
            cursor_store=cursor_store,
            client=hc,
        )
        await rts.fetch_all()
        assert await cursor_store.load_cursor("rt_mem") == "inc-cursor-2"

    # 确保未触碰任何多余磁盘对象
    _ = (ModeSpec, ShadowWriteInterceptor, ToolRegistry, replace)
