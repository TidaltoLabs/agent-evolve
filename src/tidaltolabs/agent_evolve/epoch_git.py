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
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import yaml
from tidaltolabs.agent_core.checkpoint import (
    validate_checkpoint_id,
    validate_relative_path,
    validate_runtime_key,
)

from tidaltolabs.agent_evolve.target import validate_tenant_scope

# 严格对齐 agent-core / agent-runtime 安全标识符规范（移除 ':'，禁控制字符、末尾 '.' 与 '.lock'）
_SAFE_EPOCH_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_FORBIDDEN_PATCH_LINE_RE = re.compile(
    r"^(?:new file mode 120000|deleted file mode 120000|old mode 120000"
    r"|new mode 120000|GIT binary patch|Binary files )",
    re.MULTILINE,
)
_DEFAULT_GIT_USER_NAME = "TidaltoLabs Evolve Bot"
_DEFAULT_GIT_USER_EMAIL = "evolve-bot@tidaltolabs.local"


def _has_control_char(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def _validate_epoch_id(epoch_id: str) -> str:
    """严格校验 epoch_id（禁路径分隔符、冒号、盘符、'..'、控制字符、末尾 '.' 与 '.lock'）。"""
    if not isinstance(epoch_id, str):
        raise ValueError("epoch_id 必须为字符串")
    if _has_control_char(epoch_id):
        raise ValueError(f"epoch_id 包含控制字符: {epoch_id!r}")
    if not epoch_id or epoch_id != epoch_id.strip():
        raise ValueError(f"epoch_id 不能为空或包含首尾空白: {epoch_id!r}")
    if ".." in epoch_id or "/" in epoch_id or "\\" in epoch_id or ":" in epoch_id:
        raise ValueError(f"epoch_id 包含非法路径或盘符字符: {epoch_id!r}")
    if epoch_id.endswith(".") or epoch_id.lower().endswith(".lock"):
        raise ValueError(f"epoch_id 不能以 '.' 或 '.lock' 结尾: {epoch_id!r}")
    if not _SAFE_EPOCH_ID_RE.fullmatch(epoch_id):
        raise ValueError(f"epoch_id 格式非法: {epoch_id!r}")
    return epoch_id


def _reject_symlink_or_hardlink(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
    """归档旧工作 Git 时过滤符号链接与硬链接，避免带入越界链接。"""
    if tarinfo.issym() or tarinfo.islnk():
        return None
    return tarinfo


def _is_patch_safe(patch_content: str) -> bool:
    """预检补丁文本：拒绝符号链接模式（120000）与二进制补丁。"""
    if "\x00" in patch_content:
        return False
    return _FORBIDDEN_PATCH_LINE_RE.search(patch_content) is None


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
    tenant_scope: str = "global"

    def to_dict(self) -> dict[str, str]:
        """导出为可 JSON 序列化的字典。"""
        return {
            "runtime_key": self.runtime_key,
            "tenant_scope": self.tenant_scope,
            "epoch_id": self.epoch_id,
            "app_version": self.app_version,
            "app_base_commit": self.app_base_commit,
            "initial_commit": self.initial_commit,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpochState:
        """从字典反序列化世代状态并严格校验 runtime_key、tenant_scope 与 epoch_id。"""
        return cls(
            runtime_key=validate_runtime_key(str(data["runtime_key"])),
            tenant_scope=validate_tenant_scope(str(data.get("tenant_scope", "global"))),
            epoch_id=_validate_epoch_id(str(data["epoch_id"])),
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


@runtime_checkable
class EpochStatePort(Protocol):
    """世代元数据持久化窄端口（剥离 `.epoch_state.json` 硬绑定，兼容同步/异步）。"""

    def load_state(self) -> EpochState | None | Awaitable[EpochState | None]: ...

    def save_state(self, state: EpochState) -> None | Awaitable[None]: ...


@runtime_checkable
class EpochWorkspacePort(Protocol):
    """存储无关的世代工作空间窄端口（兼容 Git 沙箱与纯内存工作空间）。"""

    def load_state(self) -> EpochState | None | Awaitable[EpochState | None]: ...

    def sync_epoch(
        self,
        *,
        app_version: str,
        app_base_commit: str,
        surface_files: Mapping[str, str],
        extra_manifest: Mapping[str, Any] | None = None,
    ) -> EpochResetResult | Awaitable[EpochResetResult]: ...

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
    ) -> CheckpointCommitResult | Awaitable[CheckpointCommitResult]: ...


class InMemoryEpochWorkspace:
    """纯内存零磁盘世代工作空间（支持注入同步/异步 `EpochStatePort`）。"""

    def __init__(
        self,
        runtime_key: str,
        *,
        tenant_scope: str = "global",
        state_store: EpochStatePort | None = None,
    ) -> None:
        self.runtime_key = validate_runtime_key(runtime_key)
        self.tenant_scope = validate_tenant_scope(tenant_scope)
        self._state_store = state_store
        self._state: EpochState | None = None
        self._surface_files: dict[str, str] = {}
        self._commits: list[tuple[str, dict[str, str], str]] = []
        self._tags: dict[str, str] = {}

    async def load_state(self) -> EpochState | None:
        """读取世代状态（优先读取外部 `state_store`，无则返回内存状态）。"""
        if self._state_store is not None:
            from tidaltolabs.agent_evolve._async_utils import maybe_await

            loaded = await maybe_await(self._state_store.load_state())
            if loaded is not None:
                self._state = loaded
            return loaded
        return self._state

    async def sync_epoch(
        self,
        *,
        app_version: str,
        app_base_commit: str,
        surface_files: Mapping[str, str],
        extra_manifest: Mapping[str, Any] | None = None,
    ) -> EpochResetResult:
        """同步并锚定内存世代（版本或提交变化时重置内存提交历史）。"""
        _ = extra_manifest
        clean_version = app_version.strip()
        clean_commit = app_base_commit.strip()
        if not clean_version:
            raise ValueError("app_version 不能为空")
        if not clean_commit:
            raise ValueError("app_base_commit 不能为空")
        existing = await self.load_state()
        if (
            existing is not None
            and existing.app_version == clean_version
            and existing.app_base_commit == clean_commit
        ):
            return EpochResetResult(
                state=existing,
                reset_performed=False,
                archived_path=None,
                previous_epoch_id=existing.epoch_id,
                commit_count=max(1, len(self._commits)),
            )
        previous_epoch_id = existing.epoch_id if existing is not None else None
        epoch_id = _sanitize_epoch_label(clean_version, clean_commit)
        self._surface_files = dict(sorted(surface_files.items()))
        initial_commit = hashlib.sha256(
            json.dumps(
                {
                    "runtime_key": self.runtime_key,
                    "epoch_id": epoch_id,
                    "surface": self._surface_files,
                },
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        self._commits = [(initial_commit, dict(self._surface_files), f"init:{epoch_id}")]
        self._tags = {}
        state = EpochState(
            runtime_key=self.runtime_key,
            tenant_scope=self.tenant_scope,
            epoch_id=epoch_id,
            app_version=clean_version,
            app_base_commit=clean_commit,
            initial_commit=initial_commit,
            created_at=_utc_now_iso(),
        )
        self._state = state
        if self._state_store is not None:
            from tidaltolabs.agent_evolve._async_utils import maybe_await

            await maybe_await(self._state_store.save_state(state))
        return EpochResetResult(
            state=state,
            reset_performed=True,
            archived_path=None,
            previous_epoch_id=previous_epoch_id,
            commit_count=1,
        )

    async def commit_checkpoint(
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
        """在内存中记录候选 Checkpoint 提交、Tag 与简化 diff。"""
        _ = (extra_manifest, patch_filename, apply_check_repo)
        clean_id = validate_checkpoint_id(checkpoint_id)
        state = await self.load_state()
        if state is None:
            raise RuntimeError("工作空间尚未初始化世代，请先调用 sync_epoch()")
        if patch_content is not None and not _is_patch_safe(patch_content):
            raise ValueError("提供的 .patch 包含禁止的符号链接或二进制内容")
        base_surface = self._commits[0][1] if self._commits else {}
        next_surface = dict(sorted(surface_files.items()))
        commit_sha = hashlib.sha256(
            json.dumps(
                {"ckpt": clean_id, "surface": next_surface, "summary": summary},
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        self._surface_files = next_surface
        self._commits.append((commit_sha, dict(next_surface), summary))
        tag_name = f"ckpt/{clean_id}"
        self._tags[tag_name] = commit_sha
        diff_lines: list[str] = []
        for path_key in sorted(set(base_surface) | set(next_surface)):
            old_val = base_surface.get(path_key, "")
            new_val = next_surface.get(path_key, "")
            if old_val != new_val:
                diff_lines.append(f"--- a/{path_key}\n+++ b/{path_key}")
        return CheckpointCommitResult(
            checkpoint_id=clean_id,
            commit_sha=commit_sha,
            tag_name=tag_name,
            diff_text="\n".join(diff_lines),
            patch_path=None,
            patch_check_ok=None,
        )


class EpochGitWorkspace:
    """独立进化工作 Git：锚定发版版本与基线提交，换代自动归档旧代并归零为 0 历史初始提交。

    定位说明：当注入外部 `state_store`（`EpochStatePort`）时，本类退化为单轮临时 Git 沙箱，
    不再将 `.epoch_state.json` 作为持久事实来源；跨代元数据由 `state_store` 独占托管。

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
        tenant_scope: str = "global",
        git_user_name: str = _DEFAULT_GIT_USER_NAME,
        git_user_email: str = _DEFAULT_GIT_USER_EMAIL,
        state_store: EpochStatePort | None = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.runtime_key = validate_runtime_key(runtime_key)
        self.tenant_scope = validate_tenant_scope(tenant_scope)
        self.git_user_name = git_user_name.strip() or _DEFAULT_GIT_USER_NAME
        self.git_user_email = git_user_email.strip() or _DEFAULT_GIT_USER_EMAIL
        self._state_store = state_store
        # global 保持既有路径布局兼容；非 global 隔离于 tenants/<tenant_scope>/ 子树防碰撞
        self.scope_root = (
            self.root_dir
            if self.tenant_scope == "global"
            else (self.root_dir / "tenants" / self.tenant_scope)
        )
        self.repo_dir = self.scope_root / "epoch_git" / self.runtime_key
        self.archives_dir = self.scope_root / "archives" / self.runtime_key
        self.persistent_dir = self.scope_root / "persistent" / self.runtime_key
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
        if self._state_store is not None:
            import inspect

            res = self._state_store.load_state()
            if inspect.isawaitable(res):
                raise RuntimeError(
                    "EpochGitWorkspace 为同步沙箱，仅支持同步 EpochStatePort；异步状态存储请使用 InMemoryEpochWorkspace"
                )
            return res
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

    def _ensure_repo_dir_confined(self) -> Path:
        """断言工作 Git 目录未通过软链逃逸 `scope_root/epoch_git` 边界。"""
        if self.tenant_scope != "global":
            tenants_dir = self.root_dir / "tenants"
            if tenants_dir.is_symlink() or self.scope_root.is_symlink():
                raise ValueError(f"tenants 目录严禁为符号链接: {self.scope_root}")
        epoch_git_parent = self.scope_root / "epoch_git"
        if epoch_git_parent.is_symlink():
            raise ValueError(f"epoch_git 目录严禁为符号链接: {epoch_git_parent}")
        if self.repo_dir.is_symlink():
            raise ValueError(f"repo_dir 严禁为符号链接: {self.repo_dir}")
        parent_resolved = epoch_git_parent.resolve()
        repo_resolved = self.repo_dir.resolve()
        try:
            repo_resolved.relative_to(parent_resolved)
        except ValueError as exc:
            raise ValueError(f"repo_dir 逃逸 epoch_git 边界: {repo_resolved}") from exc
        if repo_resolved == parent_resolved:
            raise ValueError("repo_dir 不能等同于 epoch_git 根目录")
        return repo_resolved

    def _archive_current_repo(self, state: EpochState) -> Path:
        """将旧世代完整工作 Git 原子打包归档至 `archives/<runtime_key>/<old_epoch>/workspace.tar.gz`。"""
        clean_epoch_id = _validate_epoch_id(state.epoch_id)
        if self.tenant_scope != "global":
            if (self.root_dir / "tenants").is_symlink() or self.scope_root.is_symlink():
                raise ValueError(f"tenants 目录严禁为符号链接: {self.scope_root}")
        if self.archives_dir.is_symlink() or (self.scope_root / "archives").is_symlink():
            raise ValueError(f"archives_dir 严禁为符号链接: {self.archives_dir}")
        self.archives_dir.mkdir(parents=True, exist_ok=True)
        archives_root = self.archives_dir.resolve()
        epoch_archive_dir = self.archives_dir / clean_epoch_id
        # 若同 epoch_id 已归档，追加短哈希后缀避免静默覆盖历史归档
        if epoch_archive_dir.exists():
            suffix = hashlib.sha256(_utc_now_iso().encode("utf-8")).hexdigest()[:8]
            epoch_archive_dir = self.archives_dir / f"{clean_epoch_id}-{suffix}"
        if epoch_archive_dir.is_symlink():
            raise ValueError(f"epoch_archive_dir 严禁为符号链接: {epoch_archive_dir}")
        resolved_archive_dir = epoch_archive_dir.resolve()
        try:
            resolved_archive_dir.relative_to(archives_root)
        except ValueError as exc:
            raise ValueError(f"epoch_archive_dir 逃逸 archives_dir 边界: {resolved_archive_dir}") from exc
        if resolved_archive_dir == archives_root:
            raise ValueError("epoch_archive_dir 不能等同于 archives_dir 根目录")
        resolved_archive_dir.mkdir(parents=True, exist_ok=True)

        archive_path = resolved_archive_dir / "workspace.tar.gz"
        fd, tmp_tar_name = tempfile.mkstemp(prefix=".epoch_arch_", suffix=".tmp", dir=str(resolved_archive_dir))
        os.close(fd)
        tmp_tar_path = Path(tmp_tar_name)
        try:
            with tarfile.open(tmp_tar_path, mode="w:gz") as tf:
                tf.add(self.repo_dir, arcname=clean_epoch_id, filter=_reject_symlink_or_hardlink)
            os.replace(tmp_tar_path, archive_path)
        except BaseException:
            tmp_tar_path.unlink(missing_ok=True)
            raise

        state_payload = json.dumps(state.to_dict(), ensure_ascii=False, sort_keys=True, indent=2)
        state_path = resolved_archive_dir / "epoch_state.json"
        fd_s, tmp_state_name = tempfile.mkstemp(prefix=".epoch_state_", suffix=".tmp", dir=str(resolved_archive_dir))
        tmp_state_path = Path(tmp_state_name)
        try:
            with os.fdopen(fd_s, "w", encoding="utf-8") as fh:
                fh.write(state_payload)
            os.replace(tmp_state_path, state_path)
        except BaseException:
            tmp_state_path.unlink(missing_ok=True)
            raise
        return archive_path

    def _write_surface_files(self, surface_files: Mapping[str, str]) -> list[str]:
        """受控写入 `surface/` 目录，严格拒绝路径穿越与绝对路径。"""
        repo_resolved = self._ensure_repo_dir_confined()
        surface_root = self.repo_dir / "surface"
        if surface_root.is_symlink():
            raise ValueError(f"surface 目录严禁为符号链接: {surface_root}")
        surface_resolved = surface_root.resolve()
        surface_resolved.relative_to(repo_resolved)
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
            "tenant_scope": self.tenant_scope,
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
        self._ensure_repo_dir_confined()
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
        if self.repo_dir.exists() and (
            (self.repo_dir / ".git").exists() or any(self.repo_dir.iterdir())
        ):
            if existing is not None:
                previous_epoch_id = existing.epoch_id
                archived_path = self._archive_current_repo(existing)
            else:
                legacy_state = EpochState(
                    runtime_key=self.runtime_key,
                    tenant_scope=self.tenant_scope,
                    epoch_id="unknown-legacy",
                    app_version="unknown",
                    app_base_commit="unknown",
                    initial_commit="unknown",
                    created_at=_utc_now_iso(),
                )
                previous_epoch_id = legacy_state.epoch_id
                archived_path = self._archive_current_repo(legacy_state)

        # 仅清空已确认边界内的 epoch_git/<runtime_key>/；persistent/<runtime_key>/ 永不触碰
        self._ensure_repo_dir_confined()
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
            tenant_scope=self.tenant_scope,
            epoch_id=epoch_id,
            app_version=clean_version,
            app_base_commit=clean_commit,
            initial_commit=initial_commit,
            created_at=_utc_now_iso(),
        )
        if self._state_store is not None:
            import inspect

            save_res = self._state_store.save_state(state)
            if inspect.isawaitable(save_res):
                raise RuntimeError(
                    "EpochGitWorkspace 为同步沙箱，仅支持同步 EpochStatePort；异步状态存储请使用 InMemoryEpochWorkspace"
                )
        else:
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
        """在指定只读基线仓库上执行安全预检与 `git apply --check --` 验证 `.patch` 可干净应用。"""
        if not _is_patch_safe(patch_content):
            return False
        target = Path(repo_path).resolve()
        if not (target / ".git").exists():
            raise ValueError(f"apply_check_repo 不是有效 Git 仓库: {target}")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".patch", encoding="utf-8", delete=False) as tf:
            tf.write(patch_content)
            tmp_patch = Path(tf.name)
        try:
            proc = _run_git(["apply", "--check", "--", str(tmp_patch)], cwd=target, check=False)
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
        self._ensure_repo_dir_confined()
        clean_id = validate_checkpoint_id(checkpoint_id)
        tag_name = f"ckpt/{clean_id}"
        ref_check = _run_git(
            ["check-ref-format", "--allow-onelevel", f"refs/tags/{tag_name}"],
            cwd=self.repo_dir if self.repo_dir.exists() else self.root_dir,
            check=False,
        )
        if ref_check.returncode != 0:
            raise ValueError(f"checkpoint_id 不是合法 Git tag 名称: {checkpoint_id!r}")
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
    "EpochStatePort",
    "EpochWorkspacePort",
    "InMemoryEpochWorkspace",
]
