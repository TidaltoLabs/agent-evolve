"""存储无关的 Checkpoint 归档字节保存/读取窄端口与默认实现。"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Awaitable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from tidaltolabs.agent_core.checkpoint import validate_checkpoint_id


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _SuppressUnlink:
    """清理失败产生的临时文件。"""

    def __init__(self, path: Path) -> None:
        self._path = path

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: Any) -> None:
        try:
            self._path.unlink(missing_ok=True)
        except OSError:
            pass


@runtime_checkable
class ArchiveStorePort(Protocol):
    """存储无关的 Checkpoint 归档字节保存/读取窄端口（同时兼容同步与异步实现）。"""

    def save(
        self,
        checkpoint_id: str,
        data: bytes,
        *,
        sha256: str | None = None,
    ) -> str | Awaitable[str]: ...

    def load(self, checkpoint_id: str) -> bytes | None | Awaitable[bytes | None]: ...

    def exists(self, checkpoint_id: str) -> bool | Awaitable[bool]: ...


class LocalFsArchiveStore:
    """基于本地目录的原子防软链 Checkpoint 归档存储实现。"""

    def __init__(self, base_dir: str | Path) -> None:
        raw = Path(base_dir)
        if raw.is_symlink():
            raise ValueError(f"archive_dir 严禁为符号链接: {raw}")
        self.base_dir = raw.resolve()

    def _target_path(self, checkpoint_id: str) -> Path:
        clean_id = validate_checkpoint_id(checkpoint_id)
        if self.base_dir.is_symlink():
            raise ValueError(f"archive_dir 严禁为符号链接: {self.base_dir}")
        raw = self.base_dir / f"{clean_id}.tar.gz"
        if raw.is_symlink():
            raise ValueError(f"archive_path 严禁为符号链接: {raw}")
        resolved = raw.resolve()
        try:
            resolved.relative_to(self.base_dir)
        except ValueError as exc:
            raise ValueError(f"archive_path 逃逸 archive_dir 边界: {resolved}") from exc
        return resolved

    def save(self, checkpoint_id: str, data: bytes, *, sha256: str | None = None) -> str:
        """校验可选 SHA-256 后原子落盘为 `<base_dir>/<checkpoint_id>.tar.gz`。"""
        if sha256 is not None and _sha256_bytes(data) != sha256.strip().lower():
            raise ValueError("归档字节 SHA-256 与声明值不一致。")
        out_path = self._target_path(checkpoint_id)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".ckpt_store_", suffix=".tmp", dir=str(out_path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp_path, out_path)
        except BaseException:
            with _SuppressUnlink(tmp_path):
                pass
            raise
        return str(out_path)

    def load(self, checkpoint_id: str) -> bytes | None:
        """读取指定 Checkpoint 归档字节；不存在返回 `None`。"""
        path = self._target_path(checkpoint_id)
        if not path.is_file():
            return None
        return path.read_bytes()

    def exists(self, checkpoint_id: str) -> bool:
        """检查指定 Checkpoint 归档是否存在。"""
        return self._target_path(checkpoint_id).is_file()


class InMemoryArchiveStore:
    """纯内存 Checkpoint 归档存储实现（零磁盘 IO，适合单元测试与无盘 Worker）。"""

    def __init__(self) -> None:
        self._items: dict[str, bytes] = {}

    def save(self, checkpoint_id: str, data: bytes, *, sha256: str | None = None) -> str:
        """校验可选 SHA-256 后保存归档字节副本至内存映射。"""
        clean_id = validate_checkpoint_id(checkpoint_id)
        payload = bytes(data)
        if sha256 is not None and _sha256_bytes(payload) != sha256.strip().lower():
            raise ValueError("归档字节 SHA-256 与声明值不一致。")
        self._items[clean_id] = payload
        return f"mem://archives/{clean_id}.tar.gz"

    def load(self, checkpoint_id: str) -> bytes | None:
        """按 `checkpoint_id` 读取内存归档字节；缺失返回 `None`。"""
        clean_id = validate_checkpoint_id(checkpoint_id)
        return self._items.get(clean_id)

    def exists(self, checkpoint_id: str) -> bool:
        """检查内存中是否已保存指定 Checkpoint 归档。"""
        clean_id = validate_checkpoint_id(checkpoint_id)
        return clean_id in self._items


__all__ = [
    "ArchiveStorePort",
    "InMemoryArchiveStore",
    "LocalFsArchiveStore",
]
