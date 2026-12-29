"""INV × DOM 对比演进引擎（EvolveEngine）：证据树构建、并发提案、三重防护与归档收口。"""

from __future__ import annotations

import asyncio
import inspect
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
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
    LeakageTripwire,
    ThreeSetGate,
    ThreeSetGateConfig,
    ThreeSetGateVerdict,
)
from tidaltolabs.agent_llm import BudgetSnapshot, EvolveBudgetGuard, TokenUsage

from tidaltolabs.agent_evolve._summary_helpers import (
    attach_replay_stats_if_missing,
    build_archive_payloads,
    pick_best_candidate_eval,
)
from tidaltolabs.agent_evolve.archive import ArchivePackResult, CheckpointArchiver
from tidaltolabs.agent_evolve.epoch_git import CheckpointCommitResult, EpochGitWorkspace
from tidaltolabs.agent_evolve.library import (
    AttributionStatus,
    ExperienceLibrary,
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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    commit_result: CheckpointCommitResult | None = None
    evidence_dir: Path | None = None
    total_shadow_interceptions: int = 0
    attribution: AttributionStatus = "no_observed_effect"
    selected_bundle: HarnessBundle | None = None


@runtime_checkable
class ProposalGenerator(Protocol):
    """`INV` / `DOM` 双维提案生成器协议（便于接入真实 LLM 或零凭据 Mock）。"""

    async def generate(
        self,
        dimension: ProposalDimension,
        *,
        evidence_dir: Path,
        base_bundle: HarnessBundle,
        validation_feedback: tuple[str, ...] = (),
        attempt: int = 0,
    ) -> EvolveProposal | None: ...


class EvolveEngine:
    """Harness² 离线自进化闭环引擎。

    核心流程：
    1. 构建受 `SurfaceSpec.read_allowlist` 与 `LeakageTripwire` 约束的 Filesystem-as-Context 证据树；
    2. 并发执行 `INV`（流程/工具容错/预算）与 `DOM`（口径/结构契约/Skill）双维提案；
    3. 每个候选执行 `SurfaceValidator`（失败带可操作错误重试一次）与零产出 `UNSAFE` 识别；
    4. 本地 Probe 强制挂载 `ShadowWriteInterceptor` + `EvolveBudgetGuard`；
    5. 通过 `ThreeSetGate` 硬过滤；若无达标候选，`KEEP_BASE` 作为一等合法决策直接返回；
    6. 达标后打包固定 6 项 `.tar.gz`、提交 `EpochGitWorkspace` Checkpoint Commit/Tag 并沉淀跨代经验。
    """

    def __init__(
        self,
        target: EvolveTarget,
        workspace: EpochGitWorkspace,
        library: ExperienceLibrary,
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

    def _assert_safe_removable_dir(self, path: Path, *, expected_parent: Path | None = None, label: str) -> Path:
        """强制校验待删除/重建目录非符号链接且严格位于受控边界内，防止误删 `persistent/`。"""
        if path.is_symlink():
            raise ValueError(f"{label} 严禁为符号链接: {path}")
        resolved = path.resolve()
        persistent_resolved = self.workspace.persistent_dir.resolve()
        persistent_root = (self.workspace.root_dir / "persistent").resolve()
        for protected in (persistent_resolved, persistent_root, self.workspace.root_dir.resolve()):
            if resolved == protected:
                raise ValueError(f"{label} 不得指向受保护根目录: {resolved}")
            if protected in (persistent_resolved, persistent_root):
                try:
                    resolved.relative_to(protected)
                except ValueError:
                    pass
                else:
                    raise ValueError(f"{label} 不得位于 persistent/ 持久区: {resolved}")
        try:
            persistent_root.relative_to(resolved)
        except ValueError:
            pass
        else:
            raise ValueError(f"{label} 不得为 persistent/ 持久区的祖先目录: {resolved}")
        if expected_parent is not None:
            parent_resolved = expected_parent.resolve()
            try:
                resolved.relative_to(parent_resolved)
            except ValueError as exc:
                raise ValueError(f"{label} 逃逸受控父目录 {parent_resolved}: {resolved}") from exc
            if resolved == parent_resolved:
                raise ValueError(f"{label} 不能等同于受控父目录: {parent_resolved}")
        return resolved

    def build_evidence_tree(
        self,
        output_dir: Path,
        *,
        cases: Sequence[TraceCase],
        bundle: HarnessBundle,
    ) -> Path:
        """构建受 `read_allowlist` 与 `LeakageTripwire` 严格约束的只读证据树。"""
        resolved_out = self._assert_safe_removable_dir(output_dir, label="target_evidence_dir")
        if resolved_out.exists():
            shutil.rmtree(resolved_out)
        resolved_out.mkdir(parents=True, exist_ok=True)
        output_dir = resolved_out

        spec = self.target.surface_spec
        surface_files = self.target.export_surface_files(bundle)
        surface_dir = output_dir / "surface"
        surface_dir.mkdir(parents=True, exist_ok=True)
        for rel_path, content in sorted(surface_files.items()):
            norm = rel_path.lstrip("/")
            if spec.leak_globs and spec.is_leak_path(norm):
                continue
            if spec.read_allowlist and not spec.is_read_allowed(norm):
                continue
            dest = (output_dir / norm).resolve()
            dest.relative_to(output_dir.resolve())
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        # 导出脱敏工具契约摘要
        contracts_dir = output_dir / "contracts"
        contracts_dir.mkdir(parents=True, exist_ok=True)
        contracts = [c.to_dict() for c in self.target.list_tool_contracts()]
        (contracts_dir / "tools.json").write_text(
            json.dumps(contracts, ensure_ascii=False, sort_keys=True, indent=2),
            encoding="utf-8",
        )

        # 导出脱敏 Trace 样本
        traces_dir = output_dir / "traces"
        traces_dir.mkdir(parents=True, exist_ok=True)
        for case in cases:
            safe_name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in case.case_id)
            (traces_dir / f"{safe_name}.json").write_text(
                json.dumps(case.to_dict(), ensure_ascii=False, sort_keys=True, indent=2),
                encoding="utf-8",
            )

        # 导出轻量经验库索引摘要（不倾倒全部正文）
        index_src = self.library.library_dir / "INDEX.md"
        if index_src.is_file():
            (output_dir / "EXPERIENCE_INDEX.md").write_text(
                index_src.read_text(encoding="utf-8"),
                encoding="utf-8",
            )

        # 双重防泄密绊线复核：路径 + 评判标记词
        if spec.leak_globs:
            LeakageTripwire.assert_no_leak_paths(output_dir, spec.leak_globs)
        LeakageTripwire.assert_no_verdict_markers(
            output_dir,
            extra_markers=self.config.extra_verdict_markers,
            ignore_fields=self.config.ignore_fields,
        )
        return output_dir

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

    async def _evaluate_single_dimension(
        self,
        dimension: ProposalDimension,
        *,
        evidence_dir: Path,
        base_bundle: HarnessBundle,
        base_sha: str,
        cases: Sequence[TraceCase],
        baseline_eval: ThreeSetEvaluation,
        budget: EvolveBudgetGuard,
    ) -> tuple[ProposalOutcome | None, EvolveProposal | None]:
        """运行单维提案 → 静态校验（失败重试一次）→ 影子 Probe → 三集门禁。"""
        proposal = await self.generator.generate(
            dimension,
            evidence_dir=evidence_dir,
            base_bundle=base_bundle,
            validation_feedback=(),
            attempt=0,
        )
        if proposal is None:
            return None, None
        budget.record(proposal.usage, cost_usd=proposal.cost_usd, calls=1)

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
                evidence_dir=evidence_dir,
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
            budget.record(retry_proposal.usage, cost_usd=retry_proposal.cost_usd, calls=1)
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
            replay_interceptor = ToolRecordReplayInterceptor(
                self.config.replay_fixture,
                on_miss=self.config.replay_on_miss,
                ignore_keys=self.config.replay_ignore_keys,
                order=1,
                failure_policy="fail_closed",
            )
        probe_kwargs: dict[str, Any] = {
            "proposal_id": proposal.proposal_id,
            "shadow_interceptor": interceptor,
        }
        replay_passed = replay_interceptor is not None and _accepts_keyword_arg(
            self.target.run_probe, "replay_interceptor"
        )
        if replay_passed:
            probe_kwargs["replay_interceptor"] = replay_interceptor
        probe = await self.target.run_probe(proposal.bundle, cases, **probe_kwargs)
        if replay_passed:
            fixture = self.config.replay_fixture
            fixture_entries = len(fixture.entries) if fixture is not None else None
            probe = attach_replay_stats_if_missing(probe, replay_interceptor, fixture_entries=fixture_entries)
        budget.record(probe.usage, cost_usd=probe.cost_usd, calls=1)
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

        cand_eval = await self.target.evaluate_three_sets(
            proposal.bundle,
            diag_cases=cases,
        )
        budget.record(cand_eval.usage, cost_usd=cand_eval.cost_usd, calls=1)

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

    def _build_and_pack_archive(
        self,
        *,
        checkpoint: HarnessCheckpoint,
        proposal: EvolveProposal,
        outcome: ProposalOutcome,
        outcomes: Sequence[ProposalOutcome],
        baseline_eval: ThreeSetEvaluation,
        selected_eval: ThreeSetEvaluation,
        best_candidate_eval: ThreeSetEvaluation | None,
        budget_snapshot: BudgetSnapshot,
        output_path: Path,
        epoch_id: str,
    ) -> ArchivePackResult:
        """构建固定 6 项规范目录并打包为确定性 `.tar.gz`。"""
        clean_ckpt_id = validate_checkpoint_id(checkpoint.checkpoint_id)
        if output_path.is_symlink():
            raise ValueError(f"archive_path 严禁为符号链接: {output_path}")
        resolved_output = output_path.resolve()
        staging_raw = resolved_output.parent / f".staging_{clean_ckpt_id}"
        staging_root = self._assert_safe_removable_dir(
            staging_raw,
            expected_parent=resolved_output.parent,
            label="staging_root",
        )
        if staging_root.exists():
            shutil.rmtree(staging_root)
        try:
            staging_root.mkdir(parents=True, exist_ok=True)
            surface_dir = staging_root / "surface"
            patches_dir = staging_root / "patches"
            surface_dir.mkdir(parents=True, exist_ok=True)
            patches_dir.mkdir(parents=True, exist_ok=True)

            surface_files = self.target.export_surface_files(proposal.bundle)
            for rel_path, content in sorted(surface_files.items()):
                rel_inside = rel_path[len("surface/") :] if rel_path.startswith("surface/") else rel_path
                dest = (surface_dir / rel_inside).resolve()
                dest.relative_to(surface_dir.resolve())
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            if proposal.patch_content:
                (patches_dir / "suggested_guard.patch").write_text(proposal.patch_content, encoding="utf-8")

            manifest_payload: dict[str, Any] = {
                "runtime_key": self.target.runtime_key,
                "tenant_scope": self.config.tenant_scope,
                "checkpoint_id": checkpoint.checkpoint_id,
                "epoch_id": epoch_id,
                "app_version": self.target.app_version,
                "app_base_commit": self.target.app_base_commit,
                "content_sha256": checkpoint.content_sha256,
                "dimension": proposal.dimension,
                "proposal_id": proposal.proposal_id,
                "created_at": _utc_now_iso(),
            }
            (staging_root / "manifest.json").write_text(
                json.dumps(manifest_payload, ensure_ascii=False, sort_keys=True, indent=2),
                encoding="utf-8",
            )

            eval_report, evidence_text = build_archive_payloads(
                checkpoint_id=checkpoint.checkpoint_id,
                runtime_key=self.target.runtime_key,
                epoch_id=epoch_id,
                dimension=proposal.dimension,
                proposal_id=proposal.proposal_id,
                rationale=proposal.rationale,
                outcome=outcome,
                outcomes=outcomes,
                baseline_eval=baseline_eval,
                selected_eval=selected_eval,
                best_candidate_eval=best_candidate_eval,
                budget_snapshot=budget_snapshot,
                markers=self._verdict_markers,
            )
            (staging_root / "eval_report.json").write_text(
                json.dumps(eval_report, ensure_ascii=False, sort_keys=True, indent=2),
                encoding="utf-8",
            )
            (staging_root / "EVIDENCE.md").write_text(evidence_text, encoding="utf-8")

            return self.archiver.pack(staging_root, resolved_output)
        finally:
            if staging_root.exists():
                shutil.rmtree(staging_root, ignore_errors=True)

    async def run_round(
        self,
        cases: Sequence[TraceCase],
        *,
        checkpoint_id: str,
        evidence_dir: str | Path | None = None,
        budget_guard: EvolveBudgetGuard | None = None,
    ) -> EvolveResult:
        """执行一轮完整的离线 `INV × DOM` 对比演进与收口。"""
        clean_checkpoint_id = validate_checkpoint_id(checkpoint_id)
        if evidence_dir is None:
            evidence_root = self.workspace.scope_root / "evidence"
            evidence_base = evidence_root / self.target.runtime_key
            if evidence_base.is_symlink() or evidence_root.is_symlink():
                raise ValueError(f"evidence 根目录严禁为符号链接: {evidence_base}")
            raw_evidence_dir = evidence_base / clean_checkpoint_id
            target_evidence_dir = self._assert_safe_removable_dir(
                raw_evidence_dir,
                expected_parent=evidence_base,
                label="target_evidence_dir",
            )
        else:
            raw_evidence_dir = Path(evidence_dir)
            target_evidence_dir = self._assert_safe_removable_dir(
                raw_evidence_dir,
                label="target_evidence_dir",
            )

        base_bundle = self.target.base_bundle
        base_surface = self.target.export_surface_files(base_bundle)
        epoch_res = self.workspace.sync_epoch(
            app_version=self.target.app_version,
            app_base_commit=self.target.app_base_commit,
            surface_files=base_surface,
        )
        epoch_id = epoch_res.state.epoch_id
        dataset_sha = compute_dataset_sha256(cases)
        budget = budget_guard or EvolveBudgetGuard(
            max_tokens=self.config.max_tokens,
            max_usd=self.config.max_usd,
            max_calls=self.config.max_calls,
        )

        self.build_evidence_tree(target_evidence_dir, cases=cases, bundle=base_bundle)

        baseline_eval = await self.target.evaluate_three_sets(base_bundle, diag_cases=cases)
        budget.record(baseline_eval.usage, cost_usd=baseline_eval.cost_usd, calls=1)
        base_sha = base_bundle.compute_content_sha256()

        # 双维提案与验证：proposal_concurrency == 1 时严格按 INV -> DOM 串行，>= 2 时并发执行
        dim_kwargs: dict[str, Any] = {
            "evidence_dir": target_evidence_dir,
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

        # 无达标候选：KEEP_BASE 是一等合法收敛决策（selected_eval 仍维持 baseline_eval）
        if not accepted:
            self.library.record_no_entry(
                domain=self.config.domain,
                checkpoint_id=clean_checkpoint_id,
                epoch_id=epoch_id,
                reason="本轮无候选通过 Static/ThreeSetGate，执行 KEEP_BASE。",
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
                evidence_dir=target_evidence_dir,
                total_shadow_interceptions=total_shadows,
                attribution="no_observed_effect",
            )

        # 选择综合收益最高（diag 增量 + holdout 增量 + regression 增量）的候选
        def _score_outcome(item: ProposalOutcome) -> tuple[float, float, float]:
            assert item.gate_verdict is not None
            d = item.gate_verdict.deltas
            return (d["holdout"], d["diag"], d["regression"])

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

        archive_base_raw = (
            Path(self.config.archive_dir)
            if self.config.archive_dir is not None
            else (self.workspace.archives_dir / "bundles")
        )
        if archive_base_raw.is_symlink():
            raise ValueError(f"archive_dir 严禁为符号链接: {archive_base_raw}")
        archive_base = archive_base_raw.resolve()
        archive_path_raw = archive_base / f"{clean_checkpoint_id}.tar.gz"
        if archive_path_raw.is_symlink():
            raise ValueError(f"archive_path 严禁为符号链接: {archive_path_raw}")
        archive_path = archive_path_raw.resolve()
        try:
            archive_path.relative_to(archive_base)
        except ValueError as exc:
            raise ValueError(f"archive_path 逃逸 archive_dir 边界: {archive_path}") from exc
        budget_snapshot = budget.snapshot()
        archive_result = self._build_and_pack_archive(
            checkpoint=checkpoint,
            proposal=winner_prop,
            outcome=winner,
            outcomes=outcomes,
            baseline_eval=baseline_eval,
            selected_eval=winner.evaluation,
            best_candidate_eval=best_candidate_eval,
            budget_snapshot=budget_snapshot,
            output_path=archive_path,
            epoch_id=epoch_id,
        )

        commit_result = self.workspace.commit_checkpoint(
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

        deltas = winner.gate_verdict.deltas
        attribution: AttributionStatus = "helped" if deltas["diag"] > 0 else "no_observed_effect"
        domain = winner_prop.domain or self.config.domain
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
                metric_deltas=deltas,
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
            commit_result=commit_result,
            evidence_dir=target_evidence_dir,
            total_shadow_interceptions=total_shadows,
            attribution=attribution,
            selected_bundle=winner_prop.bundle,
        )


def _accepts_keyword_arg(func: Any, param_name: str) -> bool:
    """检查目标可调用对象是否接受指定关键字参数（保持既有 `EvolveTarget` 协议向后兼容）。"""
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if name == param_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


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
