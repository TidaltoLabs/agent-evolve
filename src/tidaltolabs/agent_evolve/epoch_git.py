"""双 Git 物理隔离与按代归零工作空间（EpochGitWorkspace，严守 D48 / C91）。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from tidaltolabs.agent_core.checkpoint import validate_relative_path, validate_runtime_key

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_DEFAULT_GIT_USER_NAME = "TidaltoLabs Evolve Bot"
_DEFAULT_GIT_USER_EMAIL = "evolve-bot@tidaltolabs.local"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_epoch_label(app_version: str, app_base_commit: str) -> str:
    raw_ver = re.sub(r"[^A-Za-z0-9._-]+", "_", app_version.strip() or "0.0.0").strip("._-") or "0.0.0"
    short_sha = re.sub(r"[^A-Za-z0-9]+", "", app_base_commit.strip())[:12] or "nogit"
    return f"{raw_ver}-{short_sha}"


def _run_git(
    args: list[str],
    *,
    cwd: Path,
    check: bool = True,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} 执行失败（exit={proc.returncode}）: "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc


@dataclass(frozen=True, kw_only=True)
class EpochState:
    """当前工作 Git 所锚定的发版世代元数据。"""

    runtime_key: str
    epoch_id: str
    app_version: str
    app_base_commit: str
    initial_commit: str
    created_at: str

    def to_dict(self) -> dict[str, str]:
        """导出为可 JSON 序列化的字典。"""
        return {
            "runtime_key": self.runtime_key,
            "epoch_id": self.epoch_id,
            "app_version": self.app_version,
            "app_base_commit": self.app_base_commit,
            "initial_commit": self.initial_commit,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpochState:
        """从字典反序列化世代状态。"""
        return cls(
            runtime_key=str(data["runtime_key"]),
            epoch_id=str(data["epoch_id"]),
            app_version=str(data["app_version"]),
            app_base_commit=str(data["app_base_commit"]),
            initial_commit=str(data["initial_commit"]),
            created_at=str(data["created_at"]),
        )


@dataclass(frozen=True, kw_only=True)
class EpochResetResult:
    """`sync_epoch` 执行结果。"""

    state: EpochState
    reset_performed: bool
    archived_path: Path | None = None
    previous_epoch_id: str | None = None
    commit_count: int = 1


@dataclass(frozen=True, kw_only=True)
class CheckpointCommitResult:
    """`commit_checkpoint` 执行结果。"""

    checkpoint_id: str
    commit_sha: str
    tag_name: str
    diff_text: str
    patch_path: Path | None = None
    patch_check_ok: bool | None = None


class EpochGitWorkspace:
    """独立进化工作 Git：锚定发版版本与基线提交，换代自动归档旧代并归零为 0 历史初始提交。

    目录拓扑（严格隔离 `epoch_git/`、`archives/` 与独立持久的 `persistent/`）：
    - `<root>/epoch_git/<runtime_key>/`：当前世代工作 Git（仅含 `surface/`、`manifest.yaml` 与可选 `patches/`）
    - `<root>/archives/<runtime_key>/<old_epoch>/workspace.tar.gz`：换代归档的旧代完整工作 Git
    - `<root>/persistent/<runtime_key>/`：跨代持久化区域（由 `ExperienceLibrary` 等独占管理，永不清理）
    """

    def __init__(
        self,
        root_dir: str | Path,
        runtime_key: str,
        *,
        git_user_name: str = _DEFAULT_GIT_USER_NAME,
        git_user_email: str = _DEFAULT_GIT_USER_EMAIL,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.runtime_key = validate_runtime_key(runtime_key)
        self.git_user_name = git_user_name.strip() or _DEFAULT_GIT_USER_NAME
        self.git_user_email = git_user_email.strip() or _DEFAULT_GIT_USER_EMAIL
        self.repo_dir = self.root_dir / "epoch_git" / self.runtime_key
        self.archives_dir = self.root_dir / "archives" / self.runtime_key
        self.persistent_dir = self.root_dir / "persistent" / self.runtime_key
        self._state_file = self.repo_dir / ".epoch_state.json"

    def preflight(self) -> str:
        """检查宿主机/容器内 `git` 可执行文件是否就绪，并返回版本信息。"""
        git_bin = shutil.which("git")
        if not git_bin:
            raise RuntimeError("未检测到 git 可执行文件；差分镜像中必须安装 git。")
        proc = subprocess.run(
            [git_bin, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git --version 执行失败: {proc.stderr.strip()}")
        return proc.stdout.strip()

    def load_state(self) -> EpochState | None:
        """读取当前工作 Git 的世代状态；未初始化时返回 None。"""
        if not self._state_file.is_file():
            return None
        try:
            raw = json.loads(self._state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, Mapping):
            return None
        return EpochState.from_dict(raw)

    def commit_count(self) -> int:
        """返回当前工作 Git `HEAD` 可达提交数量。"""
        if not (self.repo_dir / ".git").exists():
            return 0
        proc = _run_git(["rev-list", "--count", "HEAD"], cwd=self.repo_dir)
        return int(proc.stdout.strip())

    def _archive_current_repo(self, state: EpochState) -> Path:
        """将旧世代完整工作 Git 打包归档至 `archives/<runtime_key>/<old_epoch>/workspace.tar.gz`。"""
        self.archives_dir.mkdir(parents=True, exist_ok=True)
        epoch_archive_dir = self.archives_dir / state.epoch_id
        # 若同 epoch_id 已归档，追加短哈希后缀避免静默覆盖历史归档
        if epoch_archive_dir.exists():
            suffix = hashlib.sha256(_utc_now_iso().encode("utf-8")).hexdigest()[:8]
            epoch_archive_dir = self.archives_dir / f"{state.epoch_id}-{suffix}"
        epoch_archive_dir.mkdir(parents=True, exist_ok=True)

        archive_path = epoch_archive_dir / "workspace.tar.gz"
        with tarfile.open(archive_path, mode="w:gz") as tf:
            tf.add(self.repo_dir, arcname=state.epoch_id)
        (epoch_archive_dir / "epoch_state.json").write_text(
            json.dumps(state.to_dict(), ensure_ascii=False, sort_keys=True, indent=2),
            encoding="utf-8",
        )
        return archive_path

    def _write_surface_files(self, surface_files: Mapping[str, str]) -> list[str]:
        """受控写入 `surface/` 目录，严格拒绝路径穿越与绝对路径。"""
        surface_root = self.repo_dir / "surface"
        if surface_root.exists():
            shutil.rmtree(surface_root)
        surface_root.mkdir(parents=True, exist_ok=True)

        written: list[str] = []
        for raw_rel, content in sorted(surface_files.items()):
            norm_rel = validate_relative_path(raw_rel, field_name="surface_file")
            rel_inside = norm_rel[len("surface/") :] if norm_rel.startswith("surface/") else norm_rel
            target = (surface_root / rel_inside).resolve()
            target.relative_to(surface_root.resolve())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            written.append(f"surface/{rel_inside}")
        return written

    def _write_manifest(
        self,
        *,
        app_version: str,
        app_base_commit: str,
        epoch_id: str,
        checkpoint_id: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        manifest: dict[str, Any] = {
            "runtime_key": self.runtime_key,
            "epoch_id": epoch_id,
            "app_version": app_version,
            "app_base_commit": app_base_commit,
            "updated_at": _utc_now_iso(),
        }
        if checkpoint_id is not None:
            manifest["checkpoint_id"] = checkpoint_id
        if extra:
            manifest["meta"] = dict(extra)
        (self.repo_dir / "manifest.yaml").write_text(
            yaml.safe_dump(manifest, allow_unicode=True, sort_keys=True),
            encoding="utf-8",
        )

    def _configure_local_identity(self) -> None:
        _run_git(["config", "user.name", self.git_user_name], cwd=self.repo_dir)
        _run_git(["config", "user.email", self.git_user_email], cwd=self.repo_dir)
        _run_git(["config", "commit.gpgsign", "false"], cwd=self.repo_dir)

    def sync_epoch(
        self,
        *,
        app_version: str,
        app_base_commit: str,
        surface_files: Mapping[str, str],
        extra_manifest: Mapping[str, Any] | None = None,
    ) -> EpochResetResult:
        """同步并锚定当前世代；若版本或基线提交变化，先归档旧代再重置为 0 历史初始提交。"""
        self.preflight()
        clean_version = app_version.strip()
        clean_commit = app_base_commit.strip()
        if not clean_version:
            raise ValueError("app_version 不能为空")
        if not clean_commit:
            raise ValueError("app_base_commit 不能为空")

        existing = self.load_state()
        if (
            existing is not None
            and (self.repo_dir / ".git").exists()
            and existing.app_version == clean_version
            and existing.app_base_commit == clean_commit
        ):
            return EpochResetResult(
                state=existing,
                reset_performed=False,
                archived_path=None,
                previous_epoch_id=existing.epoch_id,
                commit_count=self.commit_count(),
            )

        archived_path: Path | None = None
        previous_epoch_id: str | None = None
        if self.repo_dir.exists() and (self.repo_dir / ".git").exists():
            if existing is not None:
                previous_epoch_id = existing.epoch_id
                archived_path = self._archive_current_repo(existing)
            else:
                legacy_state = EpochState(
                    runtime_key=self.runtime_key,
                    epoch_id="unknown-legacy",
                    app_version="unknown",
                    app_base_commit="unknown",
                    initial_commit="unknown",
                    created_at=_utc_now_iso(),
                )
                previous_epoch_id = legacy_state.epoch_id
                archived_path = self._archive_current_repo(legacy_state)

        # 仅清空 epoch_git/<runtime_key>/；persistent/<runtime_key>/ 永不触碰
        if self.repo_dir.exists():
            shutil.rmtree(self.repo_dir)
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        self.persistent_dir.mkdir(parents=True, exist_ok=True)

        epoch_id = _sanitize_epoch_label(clean_version, clean_commit)
        _run_git(["init", "-b", "main"], cwd=self.repo_dir)
        self._configure_local_identity()
        self._write_surface_files(surface_files)
        self._write_manifest(
            app_version=clean_version,
            app_base_commit=clean_commit,
            epoch_id=epoch_id,
            extra=extra_manifest,
        )
        # 将 .epoch_state.json 写入 .gitignore 避免污染业务 surface diff
        (self.repo_dir / ".gitignore").write_text(".epoch_state.json\n", encoding="utf-8")
        _run_git(["add", "surface", "manifest.yaml", ".gitignore"], cwd=self.repo_dir)
        _run_git(
            ["commit", "-m", f"chore(epoch): 初始化世代 {epoch_id} 基线表面"],
            cwd=self.repo_dir,
        )
        initial_commit = _run_git(["rev-parse", "HEAD"], cwd=self.repo_dir).stdout.strip()
        state = EpochState(
            runtime_key=self.runtime_key,
            epoch_id=epoch_id,
            app_version=clean_version,
            app_base_commit=clean_commit,
            initial_commit=initial_commit,
            created_at=_utc_now_iso(),
        )
        self._state_file.write_text(
            json.dumps(state.to_dict(), ensure_ascii=False, sort_keys=True, indent=2),
            encoding="utf-8",
        )
        return EpochResetResult(
            state=state,
            reset_performed=True,
            archived_path=archived_path,
            previous_epoch_id=previous_epoch_id,
            commit_count=self.commit_count(),
        )

    @staticmethod
    def verify_patch_applies(patch_content: str, repo_path: str | Path) -> bool:
        """在指定只读基线仓库上执行 `git apply --check` 验证 `.patch` 可干净应用。"""
        target = Path(repo_path).resolve()
        if not (target / ".git").exists():
            raise ValueError(f"apply_check_repo 不是有效 Git 仓库: {target}")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".patch", encoding="utf-8", delete=False) as tf:
            tf.write(patch_content)
            tmp_patch = Path(tf.name)
        try:
            proc = _run_git(["apply", "--check", str(tmp_patch)], cwd=target, check=False)
            return proc.returncode == 0
        finally:
            tmp_patch.unlink(missing_ok=True)

    def commit_checkpoint(
        self,
        *,
        checkpoint_id: str,
        surface_files: Mapping[str, str],
        summary: str = "",
        extra_manifest: Mapping[str, Any] | None = None,
        patch_content: str | None = None,
        patch_filename: str = "suggested_guard.patch",
        apply_check_repo: str | Path | None = None,
    ) -> CheckpointCommitResult:
        """收敛通过后原子提交 Checkpoint Commit + Tag `ckpt/<id>` 并生成规范化 diff。"""
        clean_id = checkpoint_id.strip()
        if not _SAFE_ID_RE.fullmatch(clean_id) or ".." in clean_id or "/" in clean_id:
            raise ValueError(f"checkpoint_id 非法: {checkpoint_id!r}")
        state = self.load_state()
        if state is None:
            raise RuntimeError("工作 Git 尚未初始化世代，请先调用 sync_epoch()")

        patch_check_ok: bool | None = None
        if patch_content is not None and apply_check_repo is not None:
            patch_check_ok = self.verify_patch_applies(patch_content, apply_check_repo)
            if not patch_check_ok:
                raise ValueError("提供的 .patch 无法通过基线仓库 git apply --check 校验")

        self._write_surface_files(surface_files)
        self._write_manifest(
            app_version=state.app_version,
            app_base_commit=state.app_base_commit,
            epoch_id=state.epoch_id,
            checkpoint_id=clean_id,
            extra=extra_manifest,
        )

        patch_path: Path | None = None
        if patch_content is not None:
            norm_patch = validate_relative_path(patch_filename, field_name="patch_filename")
            patches_dir = self.repo_dir / "patches"
            patches_dir.mkdir(parents=True, exist_ok=True)
            patch_path = (patches_dir / Path(norm_patch).name).resolve()
            patch_path.relative_to(patches_dir.resolve())
            patch_path.write_text(patch_content, encoding="utf-8")

        stage_paths = ["surface", "manifest.yaml"]
        if patch_path is not None:
            stage_paths.append("patches")
        _run_git(["add", *stage_paths], cwd=self.repo_dir)

        msg_body = summary.strip() or f"收敛通过候选 Checkpoint {clean_id}"
        commit_msg = f"feat(ckpt): {clean_id}\n\n{msg_body}"
        _run_git(["commit", "--allow-empty", "-m", commit_msg], cwd=self.repo_dir)
        commit_sha = _run_git(["rev-parse", "HEAD"], cwd=self.repo_dir).stdout.strip()
        tag_name = f"ckpt/{clean_id}"
        _run_git(["tag", "-f", tag_name, commit_sha], cwd=self.repo_dir)
        diff_text = _run_git(["diff", state.initial_commit, commit_sha, "--", "surface"], cwd=self.repo_dir).stdout
        return CheckpointCommitResult(
            checkpoint_id=clean_id,
            commit_sha=commit_sha,
            tag_name=tag_name,
            diff_text=diff_text,
            patch_path=patch_path,
            patch_check_ok=patch_check_ok,
        )


__all__ = [
    "CheckpointCommitResult",
    "EpochGitWorkspace",
    "EpochResetResult",
    "EpochState",
]
