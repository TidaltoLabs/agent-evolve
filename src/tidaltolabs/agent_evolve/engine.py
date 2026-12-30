"""INV × DOM 对比演进引擎（EvolveEngine）：存储无关窄端口、纯内存快照与归档收口。"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from tidaltolabs.agent_core import HarnessCheckpoint, ShadowWriteInterceptor
from tidaltolabs.agent_core.checkpoint import (
    HarnessBundle,
    ShadowCallRecord,
    SurfaceValidationReport,
    SurfaceValidator,
    ToolRecordReplayInterceptor,
    ToolReplayFixture,
    validate_checkpoint_id,
)
from tidaltolabs.agent_core.checkpoint.replay import ReplayMissPolicy
from tidaltolabs.agent_core.checkpoint.shadow import DenyPredicate
from tidaltolabs.agent_eval import (
    DEFAULT_VERDICT_MARKERS,
    ThreeSetGate,
    ThreeSetGateConfig,
    ThreeSetGateVerdict,
)
from tidaltolabs.agent_llm import BudgetSnapshot, EvolveBudgetGuard, TokenUsage

from tidaltolabs.agent_evolve._async_utils import maybe_await
from tidaltolabs.agent_evolve._engine_helpers import (
    accepts_keyword_arg,
    assemble_and_pack_archive_bytes,
    assert_safe_removable_dir,
    persist_archive_bytes,
)
from tidaltolabs.agent_evolve._summary_helpers import (
    attach_replay_stats_if_missing,
    compute_always_on_prompt_chars,
    pick_best_candidate_eval,
)
from tidaltolabs.agent_evolve.archive import (
    ArchivePackResult,
    ArchiveStorePort,
    CheckpointArchiver,
)
from tidaltolabs.agent_evolve.epoch_git import (
    CheckpointCommitResult,
    EpochGitWorkspace,
    EpochWorkspacePort,
)
from tidaltolabs.agent_evolve.evidence import (
    EvidenceReader,
    EvidenceSnapshot,
    build_evidence_snapshot,
    write_evidence_snapshot,
)
from tidaltolabs.agent_evolve.library import (
    AttributionStatus,
    ExperienceLibraryPort,
    make_experience_entry,
)
from tidaltolabs.agent_evolve.target import (
    EvolveTarget,
    ProbeResult,
    ThreeSetEvaluation,
    TraceCase,
    compute_dataset_sha256,
    validate_tenant_scope,
)

ProposalDimension = Literal["INV", "DOM"]
EvolveDecision = Literal["PROMOTE_CANDIDATE", "KEEP_BASE"]


@dataclass(frozen=True, kw_only=True)
class EvolveConfig:
    """单轮离线 Harness² 演进配置。"""

    max_tokens: int | None = 200_000
    max_usd: float | None = 5.0
    max_calls: int | None = 200
    tenant_scope: str = "global"
    gate_config: ThreeSetGateConfig = field(default_factory=ThreeSetGateConfig)
    domain: str = "general"
    extra_verdict_markers: tuple[str, ...] = ()
    ignore_fields: tuple[str, ...] = ()
    archive_dir: str | Path | None = None
    archive_store: ArchiveStorePort | None = None
    materialize_evidence: bool | None = None
    write_archive_to_disk: bool | None = None
    apply_check_repo: str | Path | None = None
    existing_script_paths: tuple[str, ...] = ()
    deny_tools: tuple[str, ...] = ()
    deny_predicate: DenyPredicate | None = None
    replay_fixture: ToolReplayFixture | None = None
    replay_on_miss: ReplayMissPolicy = "fail_closed"
    replay_ignore_keys: tuple[str, ...] = ()
    proposal_concurrency: int = 2

    def __post_init__(self) -> None:
        validate_tenant_scope(self.tenant_scope)
        if (
            isinstance(self.proposal_concurrency, bool)
            or not isinstance(self.proposal_concurrency, int)
            or self.proposal_concurrency < 1
        ):
            raise ValueError("proposal_concurrency 必须为 >= 1 的整数")


@dataclass(frozen=True, kw_only=True)
class EvolveProposal:
    """单条 `INV` 或 `DOM` 维度演进提案。"""

    proposal_id: str
    dimension: ProposalDimension
    bundle: HarnessBundle
    rationale: str = ""
    domain: str = "general"
    patch_content: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    claims_edit: bool = True
    usage_already_recorded: bool = False
    recorded_budget_guard_id: int | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, kw_only=True)
class ProposalOutcome:
    """单条提案经静态校验、影子 Probe 与三集门禁后的完整结果。"""

    proposal_id: str
    dimension: ProposalDimension
    status: Literal["accepted", "rejected_validation", "rejected_gate", "unsafe_noop"]
    retried_validation: bool = False
    validation_errors: tuple[str, ...] = ()
    probe: ProbeResult | None = None
    evaluation: ThreeSetEvaluation | None = None
    gate_verdict: ThreeSetGateVerdict | None = None
    shadow_records: tuple[ShadowCallRecord, ...] = ()
    rationale: str = ""


@dataclass(frozen=True, kw_only=True)
class EvolveResult:
    """单轮 `EvolveEngine.run_round` 最终输出。"""

    decision: EvolveDecision
    runtime_key: str
    epoch_id: str
    dataset_sha256: str
    selected_proposal_id: str | None
    checkpoint_id: str | None
    outcomes: tuple[ProposalOutcome, ...]
    baseline_eval: ThreeSetEvaluation
    selected_eval: ThreeSetEvaluation
    budget_snapshot: BudgetSnapshot
    best_candidate_eval: ThreeSetEvaluation | None = None
    archive_result: ArchivePackResult | None = None
    archive_bytes: bytes | None = None
    commit_result: CheckpointCommitResult | None = None
    evidence_dir: Path | None = None
    evidence_snapshot: EvidenceSnapshot | None = None
    total_shadow_interceptions: int = 0
    attribution: AttributionStatus = "no_observed_effect"
    selected_bundle: HarnessBundle | None = None


@runtime_checkable
class ProposalGenerator(Protocol):
    """`INV` / `DOM` 双维提案生成器协议（兼容 `Path` 与纯内存 `EvidenceReader`）。"""

    async def generate(
        self,
        dimension: ProposalDimension,
        *,
        evidence_dir: EvidenceReader | Path | Any,
        base_bundle: HarnessBundle,
        validation_feedback: tuple[str, ...] = (),
        attempt: int = 0,
    ) -> EvolveProposal | None: ...


class EvolveEngine:
    """Harness² 离线自进化闭环引擎（支持磁盘兼容与纯内存零落盘双模运行）。"""

    def __init__(
        self,
        target: EvolveTarget,
        workspace: EpochWorkspacePort,
        library: ExperienceLibraryPort,
        generator: ProposalGenerator,
        *,
        config: EvolveConfig | None = None,
    ) -> None:
        self.target = target
        self.workspace = workspace
        self.library = library
        self.generator = generator
        self.config = config or EvolveConfig()
        self.gate = ThreeSetGate(self.config.gate_config)
        self._verdict_markers = (*DEFAULT_VERDICT_MARKERS, *self.config.extra_verdict_markers)
        self.archiver = CheckpointArchiver(
            leak_globs=self.target.surface_spec.leak_globs,
            verdict_markers=self._verdict_markers,
        )

    def _assert_safe_removable_dir(
        self,
        path: Path,
        *,
        expected_parent: Path | None = None,
        label: str,
    ) -> Path:
        return assert_safe_removable_dir(self.workspace, path, expected_parent=expected_parent, label=label)

    async def build_evidence_snapshot(
        self,
        *,
        cases: Sequence[TraceCase],
        bundle: HarnessBundle,
    ) -> EvidenceSnapshot:
        """在内存中构建受 `read_allowlist` 与 `LeakageTripwire` 约束的证据快照（零磁盘 IO）。"""
        index_md = await maybe_await(self.library.render_index_markdown())
        return build_evidence_snapshot(
            self.target,
            cases=cases,
            bundle=bundle,
            experience_index_markdown=index_md,
            extra_verdict_markers=self.config.extra_verdict_markers,
            ignore_fields=self.config.ignore_fields,
        )

    def build_evidence_tree(
        self,
        output_dir: Path,
        *,
        cases: Sequence[TraceCase],
        bundle: HarnessBundle,
    ) -> Path:
        """兼容 `v1.3.x` 的同步落盘证据树构建入口（通过 `render_index_markdown()` 消除路径穿透）。"""
        rendered = self.library.render_index_markdown()
        if inspect.isawaitable(rendered):
            raise RuntimeError("异步 ExperienceLibraryPort 请使用 await engine.build_evidence_snapshot(...)")
        snapshot = build_evidence_snapshot(
            self.target,
            cases=cases,
            bundle=bundle,
            experience_index_markdown=rendered,
            extra_verdict_markers=self.config.extra_verdict_markers,
            ignore_fields=self.config.ignore_fields,
        )
        return write_evidence_snapshot(
            snapshot,
            output_dir,
            leak_globs=self.target.surface_spec.leak_globs,
            extra_verdict_markers=self.config.extra_verdict_markers,
            ignore_fields=self.config.ignore_fields,
            dir_guard=lambda p: self._assert_safe_removable_dir(p, label="target_evidence_dir"),
        )

    def _validate_bundle(self, bundle: HarnessBundle) -> SurfaceValidationReport:
        return SurfaceValidator.validate(
            self.target.surface_spec,
            bundle,
            self.target.tool_registry,
            mode_spec=self.target.mode_spec,
            existing_script_paths=self.config.existing_script_paths,
            extra_verdict_markers=self.config.extra_verdict_markers,
        )

    def _is_noop_edit(self, proposal: EvolveProposal, base_sha: str) -> bool:
        return proposal.claims_edit and proposal.bundle.compute_content_sha256() == base_sha

    @staticmethod
    def _record_budget_if_needed(
        budget: EvolveBudgetGuard,
        usage: TokenUsage,
        *,
        cost_usd: float,
        calls: int,
        already_recorded: bool,
        recorded_guard_id: int | None,
    ) -> None:
        # 若底层 Router 已向同一 BudgetGuard 逐次记账则跳过汇总补记，防双计且保留旧目标兼容记账
        if already_recorded and (recorded_guard_id is None or recorded_guard_id == id(budget)):
            return
        budget.record(usage, cost_usd=cost_usd, calls=calls)

    async def _evaluate_single_dimension(
        self,
        dimension: ProposalDimension,
        *,
        evidence_input: EvidenceReader | Path,
        base_bundle: HarnessBundle,
        base_sha: str,
        cases: Sequence[TraceCase],
        baseline_eval: ThreeSetEvaluation,
        budget: EvolveBudgetGuard,
    ) -> tuple[ProposalOutcome | None, EvolveProposal | None]:
        """运行单维提案 → 静态校验（失败重试一次）→ 影子 Probe → 三集门禁。"""
        proposal = await self.generator.generate(
            dimension,
            evidence_dir=evidence_input,
            base_bundle=base_bundle,
            validation_feedback=(),
            attempt=0,
        )
        if proposal is None:
            return None, None
        self._record_budget_if_needed(
            budget,
            proposal.usage,
            cost_usd=proposal.cost_usd,
            calls=1,
            already_recorded=proposal.usage_already_recorded,
            recorded_guard_id=proposal.recorded_budget_guard_id,
        )

        if self._is_noop_edit(proposal, base_sha):
            return (
                ProposalOutcome(
                    proposal_id=proposal.proposal_id,
                    dimension=dimension,
                    status="unsafe_noop",
                    rationale="UNSAFE: 提案声明编辑但与基线内容 SHA-256 完全一致（零产出编辑）。",
                ),
                proposal,
            )

        report = self._validate_bundle(proposal.bundle)
        retried = False
        if not report.ok:
            retried = True
            retry_proposal = await self.generator.generate(
                dimension,
                evidence_dir=evidence_input,
                base_bundle=base_bundle,
                validation_feedback=report.error_messages,
                attempt=1,
            )
            if retry_proposal is None:
                return (
                    ProposalOutcome(
                        proposal_id=proposal.proposal_id,
                        dimension=dimension,
                        status="rejected_validation",
                        retried_validation=True,
                        validation_errors=report.error_messages,
                        rationale=proposal.rationale,
                    ),
                    proposal,
                )
            self._record_budget_if_needed(
                budget,
                retry_proposal.usage,
                cost_usd=retry_proposal.cost_usd,
                calls=1,
                already_recorded=retry_proposal.usage_already_recorded,
                recorded_guard_id=retry_proposal.recorded_budget_guard_id,
            )
            proposal = retry_proposal
            if self._is_noop_edit(proposal, base_sha):
                return (
                    ProposalOutcome(
                        proposal_id=proposal.proposal_id,
                        dimension=dimension,
                        status="unsafe_noop",
                        retried_validation=True,
                        rationale="UNSAFE: 重试后提案与基线内容完全一致（零产出编辑）。",
                    ),
                    proposal,
                )
            report = self._validate_bundle(proposal.bundle)
            if not report.ok:
                return (
                    ProposalOutcome(
                        proposal_id=proposal.proposal_id,
                        dimension=dimension,
                        status="rejected_validation",
                        retried_validation=True,
                        validation_errors=report.error_messages,
                        rationale=proposal.rationale,
                    ),
                    proposal,
                )

        # 强制挂载全新的 Fail-Closed ShadowWriteInterceptor（透传条件拦截配置）
        interceptor = ShadowWriteInterceptor(
            order=0,
            failure_policy="fail_closed",
            deny_tools=self.config.deny_tools,
            deny_predicate=self.config.deny_predicate,
        )
        replay_interceptor: ToolRecordReplayInterceptor | None = None
        if self.config.replay_fixture is not None:
            # 每次评估独立克隆夹具，防止多维并发互相消耗录播条目
            replay_interceptor = ToolRecordReplayInterceptor(
                self.config.replay_fixture.clone(),
                on_miss=self.config.replay_on_miss,
                ignore_keys=self.config.replay_ignore_keys,
                order=1,
                failure_policy="fail_closed",
            )
        probe_kwargs: dict[str, Any] = {
            "proposal_id": proposal.proposal_id,
            "shadow_interceptor": interceptor,
        }
        replay_passed = replay_interceptor is not None and accepts_keyword_arg(
            self.target.run_probe, "replay_interceptor"
        )
        if replay_passed:
            probe_kwargs["replay_interceptor"] = replay_interceptor
        probe = await self.target.run_probe(proposal.bundle, cases, **probe_kwargs)
        if replay_passed:
            fixture = self.config.replay_fixture
            fixture_entries = len(fixture.entries) if fixture is not None else None
            probe = attach_replay_stats_if_missing(probe, replay_interceptor, fixture_entries=fixture_entries)
        self._record_budget_if_needed(
            budget,
            probe.usage,
            cost_usd=probe.cost_usd,
            calls=1,
            already_recorded=probe.usage_already_recorded,
            recorded_guard_id=probe.recorded_budget_guard_id,
        )
        shadow_records = interceptor.records or probe.shadow_records

        if probe.unsafe_reason:
            return (
                ProposalOutcome(
                    proposal_id=proposal.proposal_id,
                    dimension=dimension,
                    status="unsafe_noop",
                    retried_validation=retried,
                    probe=probe,
                    shadow_records=shadow_records,
                    rationale=probe.unsafe_reason,
                ),
                proposal,
            )

        cand_eval = await self.target.evaluate_three_sets(proposal.bundle, diag_cases=cases)
        self._record_budget_if_needed(
            budget,
            cand_eval.usage,
            cost_usd=cand_eval.cost_usd,
            calls=1,
            already_recorded=cand_eval.usage_already_recorded,
            recorded_guard_id=cand_eval.recorded_budget_guard_id,
        )

        verdict = self.gate.evaluate(
            baseline_diag=baseline_eval.diag,
            candidate_diag=cand_eval.diag,
            baseline_regression=baseline_eval.regression,
            candidate_regression=cand_eval.regression,
            baseline_holdout=baseline_eval.holdout,
            candidate_holdout=cand_eval.holdout,
        )
        status: Literal["accepted", "rejected_gate"] = "accepted" if verdict.passed else "rejected_gate"
        return (
            ProposalOutcome(
                proposal_id=proposal.proposal_id,
                dimension=dimension,
                status=status,
                retried_validation=retried,
                probe=probe,
                evaluation=cand_eval,
                gate_verdict=verdict,
                shadow_records=shadow_records,
                rationale=proposal.rationale,
            ),
            proposal,
        )

    async def run_round(
        self,
        cases: Sequence[TraceCase],
        *,
        checkpoint_id: str,
        evidence_dir: str | Path | None = None,
        budget_guard: EvolveBudgetGuard | None = None,
    ) -> EvolveResult:
        """执行一轮完整的离线 `INV × DOM` 对比演进与收口（支持纯内存零落盘闭环）。"""
        clean_checkpoint_id = validate_checkpoint_id(checkpoint_id)
        is_git_ws = isinstance(self.workspace, EpochGitWorkspace)
        materialize = (
            self.config.materialize_evidence
            if self.config.materialize_evidence is not None
            else (evidence_dir is not None or is_git_ws)
        )
        target_evidence_dir: Path | None = None
        if materialize:
            if evidence_dir is None and isinstance(self.workspace, EpochGitWorkspace):
                evidence_root = self.workspace.scope_root / "evidence"
                evidence_base = evidence_root / self.target.runtime_key
                if evidence_base.is_symlink() or evidence_root.is_symlink():
                    raise ValueError(f"evidence 根目录严禁为符号链接: {evidence_base}")
                target_evidence_dir = self._assert_safe_removable_dir(
                    evidence_base / clean_checkpoint_id,
                    expected_parent=evidence_base,
                    label="target_evidence_dir",
                )
            elif evidence_dir is not None:
                target_evidence_dir = self._assert_safe_removable_dir(
                    Path(evidence_dir),
                    label="target_evidence_dir",
                )

        base_bundle = self.target.base_bundle
        base_surface = self.target.export_surface_files(base_bundle)
        epoch_res = await maybe_await(
            self.workspace.sync_epoch(
                app_version=self.target.app_version,
                app_base_commit=self.target.app_base_commit,
                surface_files=base_surface,
            )
        )
        epoch_id = epoch_res.state.epoch_id
        dataset_sha = compute_dataset_sha256(cases)
        budget = budget_guard or EvolveBudgetGuard(
            max_tokens=self.config.max_tokens,
            max_usd=self.config.max_usd,
            max_calls=self.config.max_calls,
        )

        snapshot = await self.build_evidence_snapshot(cases=cases, bundle=base_bundle)
        if target_evidence_dir is not None:
            written_dir = write_evidence_snapshot(
                snapshot,
                target_evidence_dir,
                leak_globs=self.target.surface_spec.leak_globs,
                extra_verdict_markers=self.config.extra_verdict_markers,
                ignore_fields=self.config.ignore_fields,
                dir_guard=lambda p: self._assert_safe_removable_dir(p, label="target_evidence_dir"),
            )
            snapshot = snapshot.with_backing_dir(written_dir)
            evidence_input: EvidenceReader | Path = written_dir
            result_evidence_dir: Path | None = written_dir
        else:
            evidence_input = snapshot
            result_evidence_dir = None

        baseline_eval = await self.target.evaluate_three_sets(base_bundle, diag_cases=cases)
        self._record_budget_if_needed(
            budget,
            baseline_eval.usage,
            cost_usd=baseline_eval.cost_usd,
            calls=1,
            already_recorded=baseline_eval.usage_already_recorded,
            recorded_guard_id=baseline_eval.recorded_budget_guard_id,
        )
        base_sha = base_bundle.compute_content_sha256()

        dim_kwargs: dict[str, Any] = {
            "evidence_input": evidence_input,
            "base_bundle": base_bundle,
            "base_sha": base_sha,
            "cases": cases,
            "baseline_eval": baseline_eval,
            "budget": budget,
        }
        if self.config.proposal_concurrency == 1:
            results = [
                await self._evaluate_single_dimension("INV", **dim_kwargs),
                await self._evaluate_single_dimension("DOM", **dim_kwargs),
            ]
        else:
            semaphore = asyncio.Semaphore(self.config.proposal_concurrency)

            async def _run_dim(dim: ProposalDimension) -> tuple[ProposalOutcome | None, EvolveProposal | None]:
                async with semaphore:
                    return await self._evaluate_single_dimension(dim, **dim_kwargs)

            results = list(await asyncio.gather(_run_dim("INV"), _run_dim("DOM")))

        outcomes: list[ProposalOutcome] = []
        proposal_map: dict[str, EvolveProposal] = {}
        for outcome, prop in results:
            if outcome is not None:
                outcomes.append(outcome)
            if prop is not None:
                proposal_map[prop.proposal_id] = prop

        best_candidate_eval = pick_best_candidate_eval(outcomes)
        total_shadows = sum(len(o.shadow_records) for o in outcomes)
        accepted = [
            o for o in outcomes if o.status == "accepted" and o.evaluation is not None and o.gate_verdict is not None
        ]

        if not accepted:
            await maybe_await(
                self.library.record_no_entry(
                    domain=self.config.domain,
                    checkpoint_id=clean_checkpoint_id,
                    epoch_id=epoch_id,
                    reason="本轮无候选通过 Static/ThreeSetGate，执行 KEEP_BASE。",
                )
            )
            return EvolveResult(
                decision="KEEP_BASE",
                runtime_key=self.target.runtime_key,
                epoch_id=epoch_id,
                dataset_sha256=dataset_sha,
                selected_proposal_id=None,
                checkpoint_id=None,
                outcomes=tuple(outcomes),
                baseline_eval=baseline_eval,
                selected_eval=baseline_eval,
                best_candidate_eval=best_candidate_eval,
                budget_snapshot=budget.snapshot(),
                evidence_dir=result_evidence_dir,
                evidence_snapshot=snapshot,
                total_shadow_interceptions=total_shadows,
                attribution="no_observed_effect",
            )

        def _rank_delta(val: float | None) -> tuple[int, float]:
            return (1, val) if val is not None else (0, -1.0)

        def _score_outcome(item: ProposalOutcome) -> tuple[tuple[int, float], tuple[int, float], tuple[int, float]]:
            assert item.gate_verdict is not None
            d = item.gate_verdict.deltas
            return (
                _rank_delta(d.get("holdout")),
                _rank_delta(d.get("diag")),
                _rank_delta(d.get("regression")),
            )

        winner = max(accepted, key=_score_outcome)
        winner_prop = proposal_map[winner.proposal_id]
        assert winner.evaluation is not None and winner.gate_verdict is not None

        checkpoint = HarnessCheckpoint(
            runtime_key=self.target.runtime_key,
            checkpoint_id=clean_checkpoint_id,
            bundle=winner_prop.bundle,
            app_version=self.target.app_version,
            app_base_commit=self.target.app_base_commit,
            eval_summary=winner.gate_verdict.to_dict(),
        )
        budget_snapshot = budget.snapshot()
        archive_bytes, mem_pack = assemble_and_pack_archive_bytes(
            target=self.target,
            archiver=self.archiver,
            tenant_scope=self.config.tenant_scope,
            verdict_markers=self._verdict_markers,
            checkpoint=checkpoint,
            proposal=winner_prop,
            outcome=winner,
            outcomes=outcomes,
            baseline_eval=baseline_eval,
            selected_eval=winner.evaluation,
            best_candidate_eval=best_candidate_eval,
            budget_snapshot=budget_snapshot,
            epoch_id=epoch_id,
            prompt_chars=compute_always_on_prompt_chars(winner_prop.bundle, self.target.surface_spec),
        )
        archive_result = await persist_archive_bytes(
            clean_checkpoint_id=clean_checkpoint_id,
            archive_bytes=archive_bytes,
            pack_result=mem_pack,
            workspace=self.workspace,
            archive_store=self.config.archive_store,
            archive_dir=self.config.archive_dir,
            write_archive_to_disk=self.config.write_archive_to_disk,
        )

        commit_result = await maybe_await(
            self.workspace.commit_checkpoint(
                checkpoint_id=clean_checkpoint_id,
                surface_files=self.target.export_surface_files(winner_prop.bundle),
                summary=winner_prop.rationale or f"{winner.dimension} 候选通过三集门禁",
                extra_manifest={
                    "dimension": winner.dimension,
                    "proposal_id": winner.proposal_id,
                    "archive_sha256": archive_result.sha256,
                },
                patch_content=winner_prop.patch_content,
                apply_check_repo=self.config.apply_check_repo,
            )
        )

        deltas = winner.gate_verdict.deltas
        diag_delta = deltas.get("diag")
        attribution: AttributionStatus = (
            "helped" if (diag_delta is not None and diag_delta > 0) else "no_observed_effect"
        )
        non_null_deltas = {k: v for k, v in deltas.items() if v is not None}
        domain = winner_prop.domain or self.config.domain
        await maybe_await(
            self.library.record_entry(
                make_experience_entry(
                    entry_id=f"{clean_checkpoint_id}-{winner.proposal_id}",
                    domain=domain,
                    checkpoint_id=clean_checkpoint_id,
                    epoch_id=epoch_id,
                    attribution=attribution,
                    dimension=winner.dimension,
                    summary=winner_prop.rationale or f"{winner.dimension} 候选通过三集门禁",
                    evidence_refs=(f"archive:{archive_result.sha256[:12]}", f"tag:{commit_result.tag_name}"),
                    metric_deltas=non_null_deltas,
                )
            )
        )

        return EvolveResult(
            decision="PROMOTE_CANDIDATE",
            runtime_key=self.target.runtime_key,
            epoch_id=epoch_id,
            dataset_sha256=dataset_sha,
            selected_proposal_id=winner.proposal_id,
            checkpoint_id=clean_checkpoint_id,
            outcomes=tuple(outcomes),
            baseline_eval=baseline_eval,
            selected_eval=winner.evaluation,
            best_candidate_eval=best_candidate_eval,
            budget_snapshot=budget_snapshot,
            archive_result=archive_result,
            archive_bytes=archive_bytes,
            commit_result=commit_result,
            evidence_dir=result_evidence_dir,
            evidence_snapshot=snapshot,
            total_shadow_interceptions=total_shadows,
            attribution=attribution,
            selected_bundle=winner_prop.bundle,
        )


__all__ = [
    "EvolveConfig",
    "EvolveDecision",
    "EvolveEngine",
    "EvolveProposal",
    "EvolveResult",
    "ProposalDimension",
    "ProposalGenerator",
    "ProposalOutcome",
]
