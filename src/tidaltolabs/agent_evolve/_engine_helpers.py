"""EvolveEngine 内部辅助：目录安全边界校验、纯内存归档组装与持久化。"""

from __future__ import annotations

import inspect
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tidaltolabs.agent_core import HarnessCheckpoint

from tidaltolabs.agent_evolve._async_utils import maybe_await
from tidaltolabs.agent_evolve._summary_helpers import (
    build_archive_payloads,
    compute_always_on_prompt_chars,
)
from tidaltolabs.agent_evolve.archive import (
    ArchivePackResult,
    ArchiveStorePort,
    CheckpointArchiver,
    LocalFsArchiveStore,
)
from tidaltolabs.agent_evolve.epoch_git import EpochGitWorkspace, EpochWorkspacePort
from tidaltolabs.agent_evolve.target import EvolveTarget, ThreeSetEvaluation

if TYPE_CHECKING:
    from tidaltolabs.agent_llm import BudgetSnapshot

    from tidaltolabs.agent_evolve.engine import EvolveProposal, ProposalOutcome


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def assert_safe_removable_dir(
    workspace: EpochWorkspacePort,
    path: Path,
    *,
    expected_parent: Path | None = None,
    label: str,
) -> Path:
    """强制校验待重建目录非符号链接且严格位于受控边界内，防止误删 `persistent/`。"""
    if path.is_symlink():
        raise ValueError(f"{label} 严禁为符号链接: {path}")
    resolved = path.resolve()
    if isinstance(workspace, EpochGitWorkspace):
        persistent_resolved = workspace.persistent_dir.resolve()
        persistent_root = (workspace.root_dir / "persistent").resolve()
        for protected in (persistent_resolved, persistent_root, workspace.root_dir.resolve()):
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


def assemble_and_pack_archive_bytes(
    *,
    target: EvolveTarget,
    archiver: CheckpointArchiver,
    tenant_scope: str,
    verdict_markers: Sequence[str],
    checkpoint: HarnessCheckpoint,
    proposal: EvolveProposal,
    outcome: ProposalOutcome,
    outcomes: Sequence[ProposalOutcome],
    baseline_eval: ThreeSetEvaluation,
    selected_eval: ThreeSetEvaluation,
    best_candidate_eval: ThreeSetEvaluation | None,
    budget_snapshot: BudgetSnapshot,
    epoch_id: str,
    prompt_chars: int | None = None,
) -> tuple[bytes, ArchivePackResult]:
    """在内存中组装固定 6 项归档载荷并打包为确定性 `.tar.gz` 字节串（零 `.staging` 落盘）。"""
    files: dict[str, bytes] = {}
    surface_files = target.export_surface_files(proposal.bundle)
    for rel_path, content in sorted(surface_files.items()):
        rel_inside = rel_path[len("surface/") :] if rel_path.startswith("surface/") else rel_path
        files[f"surface/{rel_inside.lstrip('/')}"] = content.encode("utf-8")

    if proposal.patch_content:
        files["patches/suggested_guard.patch"] = proposal.patch_content.encode("utf-8")

    manifest_payload: dict[str, Any] = {
        "runtime_key": target.runtime_key,
        "tenant_scope": tenant_scope,
        "checkpoint_id": checkpoint.checkpoint_id,
        "epoch_id": epoch_id,
        "app_version": target.app_version,
        "app_base_commit": target.app_base_commit,
        "content_sha256": checkpoint.content_sha256,
        "dimension": proposal.dimension,
        "proposal_id": proposal.proposal_id,
        "created_at": _utc_now_iso(),
    }
    files["manifest.json"] = json.dumps(
        manifest_payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    ).encode("utf-8")

    eff_prompt_chars = (
        prompt_chars
        if prompt_chars is not None
        else compute_always_on_prompt_chars(proposal.bundle, target.surface_spec)
    )
    eval_report, evidence_text = build_archive_payloads(
        checkpoint_id=checkpoint.checkpoint_id,
        runtime_key=target.runtime_key,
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
        markers=verdict_markers,
        prompt_chars=eff_prompt_chars,
    )
    files["eval_report.json"] = json.dumps(
        eval_report,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    ).encode("utf-8")
    files["EVIDENCE.md"] = evidence_text.encode("utf-8")
    return archiver.pack_bytes(files)


async def persist_archive_bytes(
    *,
    clean_checkpoint_id: str,
    archive_bytes: bytes,
    pack_result: ArchivePackResult,
    workspace: EpochWorkspacePort,
    archive_store: ArchiveStorePort | None,
    archive_dir: str | Path | None,
    write_archive_to_disk: bool | None,
) -> ArchivePackResult:
    """按配置将归档字节保存至 `archive_store` 或本地目录（均不创建 `.staging` 临时树）。"""
    if archive_store is not None:
        saved_uri = await maybe_await(
            archive_store.save(clean_checkpoint_id, archive_bytes, sha256=pack_result.sha256)
        )
        saved_path = Path(saved_uri) if isinstance(archive_store, LocalFsArchiveStore) else None
        return ArchivePackResult(
            archive_path=saved_path,
            sha256=pack_result.sha256,
            size_bytes=pack_result.size_bytes,
            file_count=pack_result.file_count,
            checksums=pack_result.checksums,
        )

    should_write_disk = write_archive_to_disk
    if should_write_disk is None:
        should_write_disk = archive_dir is not None or isinstance(workspace, EpochGitWorkspace)
    if not should_write_disk:
        return pack_result

    if archive_dir is not None:
        archive_base_raw = Path(archive_dir)
    elif isinstance(workspace, EpochGitWorkspace):
        archive_base_raw = workspace.archives_dir / "bundles"
    else:
        return pack_result
    store = LocalFsArchiveStore(archive_base_raw)
    saved_path = Path(store.save(clean_checkpoint_id, archive_bytes, sha256=pack_result.sha256))
    return ArchivePackResult(
        archive_path=saved_path,
        sha256=pack_result.sha256,
        size_bytes=pack_result.size_bytes,
        file_count=pack_result.file_count,
        checksums=pack_result.checksums,
    )


def accepts_keyword_arg(func: Any, param_name: str) -> bool:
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
    "accepts_keyword_arg",
    "assert_safe_removable_dir",
    "assemble_and_pack_archive_bytes",
    "persist_archive_bytes",
]
