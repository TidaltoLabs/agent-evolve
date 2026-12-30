"""纯内存证据快照与只读证据访问协议（A 刀 #2，零强制磁盘 IO）。"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from tidaltolabs.agent_core.checkpoint import HarnessBundle, validate_relative_path
from tidaltolabs.agent_eval import LeakageError, LeakageFinding, LeakageTripwire

from tidaltolabs.agent_evolve.target import TraceCase

if TYPE_CHECKING:
    from tidaltolabs.agent_evolve.target import EvolveTarget


def _normalize_evidence_path(rel_path: str) -> str:
    """规范化证据树相对路径，严格拒绝绝对路径、`..` 穿越与反斜杠。"""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("证据文件路径不能为空")
    raw = rel_path.strip().replace("\\", "/")
    if raw.startswith("/"):
        raise ValueError(f"证据文件路径严禁为绝对路径: {rel_path!r}")
    norm = validate_relative_path(raw, field_name="evidence_path")
    parts = PurePosixPath(norm).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"证据文件路径包含非法段: {rel_path!r}")
    return "/".join(parts)


@runtime_checkable
class EvidenceReader(Protocol):
    """证据树只读访问协议（同时兼容纯内存快照与本地目录）。"""

    def list_paths(self) -> tuple[str, ...]:
        """返回按字典序排列的全部相对路径列表。"""
        ...

    def read_text(self, rel_path: str) -> str:
        """读取指定相对路径的 UTF-8 文本内容；缺失时抛 `FileNotFoundError`。"""
        ...

    def content_sha256(self) -> str:
        """计算证据内容集合的确定性 SHA-256 摘要。"""
        ...

    def as_dir(self) -> Path | None:
        """若底层已落盘为本地目录则返回 `Path`，纯内存模式返回 `None`。"""
        ...


class EvidenceSnapshot:
    """不可变纯内存证据快照（满足 `EvidenceReader`，零磁盘读写）。"""

    def __init__(
        self,
        files: Mapping[str, str],
        *,
        backing_dir: Path | None = None,
    ) -> None:
        normalized: dict[str, str] = {}
        for raw_path, content in files.items():
            norm_path = _normalize_evidence_path(raw_path)
            if not isinstance(content, str):
                raise TypeError(f"证据文件 {norm_path!r} 内容必须为字符串")
            normalized[norm_path] = content
        self._files: Mapping[str, str] = MappingProxyType(dict(sorted(normalized.items())))
        self._paths: tuple[str, ...] = tuple(self._files.keys())
        self._backing_dir: Path | None = backing_dir.resolve() if backing_dir is not None else None
        self._sha256: str = self._compute_sha256(self._files)

    @staticmethod
    def _compute_sha256(files: Mapping[str, str]) -> str:
        digest = hashlib.sha256()
        for rel_path in sorted(files):
            path_bytes = rel_path.encode("utf-8")
            content_bytes = files[rel_path].encode("utf-8")
            digest.update(len(path_bytes).to_bytes(8, "big"))
            digest.update(path_bytes)
            digest.update(len(content_bytes).to_bytes(8, "big"))
            digest.update(content_bytes)
        return digest.hexdigest()

    def list_paths(self) -> tuple[str, ...]:
        """返回按字典序排列的全部证据文件相对路径。"""
        return self._paths

    def read_text(self, rel_path: str) -> str:
        """读取指定相对路径文本；不存在时抛出 `FileNotFoundError`。"""
        norm = _normalize_evidence_path(rel_path)
        if norm not in self._files:
            raise FileNotFoundError(f"证据文件不存在: {norm}")
        return self._files[norm]

    def content_sha256(self) -> str:
        """返回全部证据文件（路径与文本）的确定性 SHA-256 摘要。"""
        return self._sha256

    def as_dir(self) -> Path | None:
        """若已绑定落盘目录则返回对应 `Path`，否则返回 `None`。"""
        return self._backing_dir

    def exists(self, rel_path: str) -> bool:
        """检查指定相对路径是否存在于当前快照中。"""
        try:
            norm = _normalize_evidence_path(rel_path)
        except ValueError:
            return False
        return norm in self._files

    def to_dict(self) -> dict[str, str]:
        """导出浅拷贝字典（供兼容序列化或落盘使用）。"""
        return dict(self._files)

    def with_backing_dir(self, backing_dir: Path) -> EvidenceSnapshot:
        """返回绑定落盘目录后的快照副本（不改变原始内容与摘要）。"""
        return EvidenceSnapshot(self._files, backing_dir=backing_dir)

    @classmethod
    def from_directory(cls, directory: str | Path) -> EvidenceSnapshot:
        """从现有本地目录加载证据快照（过滤符号链接防越界）。"""
        root = Path(directory).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"证据目录不存在: {directory}")
        files: dict[str, str] = {}
        for fp in sorted(root.rglob("*")):
            if fp.is_symlink() or not fp.is_file():
                continue
            rel = fp.relative_to(root).as_posix()
            files[rel] = fp.read_text(encoding="utf-8")
        return cls(files, backing_dir=root)


class DirectoryEvidenceReader:
    """将本地目录包装为 `EvidenceReader`（保留磁盘读路径向后兼容）。"""

    def __init__(self, directory: str | Path) -> None:
        self._dir = Path(directory).resolve()

    def list_paths(self) -> tuple[str, ...]:
        """扫描并返回目录内全部非符号链接常规文件的相对路径。"""
        if not self._dir.is_dir():
            return ()
        paths: list[str] = []
        for fp in sorted(self._dir.rglob("*")):
            if fp.is_symlink() or not fp.is_file():
                continue
            paths.append(fp.relative_to(self._dir).as_posix())
        return tuple(paths)

    def read_text(self, rel_path: str) -> str:
        """按受控相对路径读取本地证据文件文本。"""
        norm = _normalize_evidence_path(rel_path)
        target = (self._dir / norm).resolve()
        try:
            target.relative_to(self._dir)
        except ValueError as exc:
            raise ValueError(f"证据文件路径逃逸目录边界: {rel_path!r}") from exc
        if target.is_symlink() or not target.is_file():
            raise FileNotFoundError(f"证据文件不存在: {norm}")
        return target.read_text(encoding="utf-8")

    def content_sha256(self) -> str:
        """按当前目录内容实时计算确定性 SHA-256 摘要。"""
        files = {rel: self.read_text(rel) for rel in self.list_paths()}
        return EvidenceSnapshot._compute_sha256(files)

    def as_dir(self) -> Path | None:
        """返回所包装的本地目录 `Path`。"""
        return self._dir


def as_evidence_reader(evidence: EvidenceReader | Path) -> EvidenceReader:
    """将 `EvidenceReader | Path` 统一规约为 `EvidenceReader` 实例。"""
    if isinstance(evidence, Path):
        return DirectoryEvidenceReader(evidence)
    return evidence


def _assert_no_leak_paths_in_memory(
    paths: Sequence[str],
    leak_globs: Sequence[str],
    is_leak_path: Callable[[str], bool],
) -> None:
    """对纯内存路径集合执行敏感 glob 防泄密绊线校验。"""
    if not leak_globs:
        return
    findings: list[LeakageFinding] = []
    for rel_path in paths:
        if is_leak_path(rel_path):
            findings.append(
                LeakageFinding(
                    kind="path",
                    location=rel_path,
                    marker="leak_glob",
                    field_path=rel_path,
                    value_len=0,
                )
            )
    if findings:
        raise LeakageError(
            findings,
            message=f"证据快照检测到 {len(findings)} 个命中 leak_globs 的敏感路径：",
        )


def build_evidence_snapshot(
    target: EvolveTarget,
    *,
    cases: Sequence[TraceCase],
    bundle: HarnessBundle,
    experience_index_markdown: str | None = None,
    extra_verdict_markers: Sequence[str] = (),
    ignore_fields: Sequence[str] = (),
) -> EvidenceSnapshot:
    """在内存中按 `read_allowlist` 裁剪、脱敏组装并执行 `LeakageTripwire` 校验。"""
    spec = target.surface_spec
    files: dict[str, str] = {}

    surface_files = target.export_surface_files(bundle)
    for rel_path, content in sorted(surface_files.items()):
        norm = _normalize_evidence_path(rel_path.lstrip("/"))
        if spec.leak_globs and spec.is_leak_path(norm):
            continue
        if spec.read_allowlist and not spec.is_read_allowed(norm):
            continue
        files[norm] = content

    # 导出脱敏工具契约摘要（不含可执行 handler）
    contracts = [c.to_dict() for c in target.list_tool_contracts()]
    files["contracts/tools.json"] = json.dumps(
        contracts,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    )

    # 导出脱敏 Trace 样本
    for case in cases:
        safe_name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in case.case_id)
        files[f"traces/{safe_name}.json"] = json.dumps(
            case.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )

    # 导出轻量经验库索引摘要（避免倾倒全量正文挤占上下文）
    if experience_index_markdown is not None and experience_index_markdown != "":
        files["EXPERIENCE_INDEX.md"] = experience_index_markdown

    # 双重防泄密绊线内存校验：敏感路径 + 评判标记词
    _assert_no_leak_paths_in_memory(tuple(sorted(files)), spec.leak_globs, spec.is_leak_path)
    LeakageTripwire.assert_no_verdict_markers(
        files,
        extra_markers=extra_verdict_markers,
        ignore_fields=ignore_fields,
    )
    return EvidenceSnapshot(files)


def write_evidence_snapshot(
    snapshot: EvidenceSnapshot,
    output_dir: Path,
    *,
    leak_globs: Sequence[str] = (),
    extra_verdict_markers: Sequence[str] = (),
    ignore_fields: Sequence[str] = (),
    dir_guard: Callable[[Path], Path] | None = None,
) -> Path:
    """将纯内存证据快照安全落盘至受控目录，并复核磁盘版 `LeakageTripwire`。"""
    resolved_out = dir_guard(output_dir) if dir_guard is not None else output_dir.resolve()
    if resolved_out.exists():
        shutil.rmtree(resolved_out)
    resolved_out.mkdir(parents=True, exist_ok=True)
    # 保证基础子目录存在，兼容既有调用方断言
    for sub in ("surface", "contracts", "traces"):
        (resolved_out / sub).mkdir(parents=True, exist_ok=True)

    for rel_path, content in snapshot.to_dict().items():
        norm = _normalize_evidence_path(rel_path)
        dest = (resolved_out / norm).resolve()
        try:
            dest.relative_to(resolved_out)
        except ValueError as exc:
            raise ValueError(f"证据文件写入逃逸目标目录: {rel_path!r}") from exc
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")

    if leak_globs:
        LeakageTripwire.assert_no_leak_paths(resolved_out, leak_globs)
    LeakageTripwire.assert_no_verdict_markers(
        resolved_out,
        extra_markers=extra_verdict_markers,
        ignore_fields=ignore_fields,
    )
    return resolved_out


def build_evidence_tree(
    target: EvolveTarget,
    *,
    cases: Sequence[TraceCase],
    bundle: HarnessBundle,
    output_dir: Path | None = None,
    experience_index_markdown: str | None = None,
    extra_verdict_markers: Sequence[str] = (),
    ignore_fields: Sequence[str] = (),
    dir_guard: Callable[[Path], Path] | None = None,
) -> EvidenceSnapshot:
    """构建受限脱敏证据快照；若提供 `output_dir` 则同步落盘并返回带目录绑定的快照。"""
    snapshot = build_evidence_snapshot(
        target,
        cases=cases,
        bundle=bundle,
        experience_index_markdown=experience_index_markdown,
        extra_verdict_markers=extra_verdict_markers,
        ignore_fields=ignore_fields,
    )
    if output_dir is None:
        return snapshot
    written_dir = write_evidence_snapshot(
        snapshot,
        output_dir,
        leak_globs=target.surface_spec.leak_globs,
        extra_verdict_markers=extra_verdict_markers,
        ignore_fields=ignore_fields,
        dir_guard=dir_guard,
    )
    return snapshot.with_backing_dir(written_dir)


def serialize_evidence_snapshot_json(snapshot: EvidenceSnapshot) -> dict[str, Any]:
    """返回证据快照的轻量摘要字典（供调试或报告记录，不含敏感正文）。"""
    return {
        "sha256": snapshot.content_sha256(),
        "file_count": len(snapshot.list_paths()),
        "paths": list(snapshot.list_paths()),
        "materialized": snapshot.as_dir() is not None,
    }


__all__ = [
    "DirectoryEvidenceReader",
    "EvidenceReader",
    "EvidenceSnapshot",
    "as_evidence_reader",
    "build_evidence_snapshot",
    "build_evidence_tree",
    "serialize_evidence_snapshot_json",
    "write_evidence_snapshot",
]
