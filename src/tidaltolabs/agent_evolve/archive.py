"""确定性 Checkpoint 归档打包与安全校验器（零 agent-runtime 依赖，与 C92 规范完全互通）。

固定归档 6 项顶层内容：
1. `manifest.json`
2. `surface/`
3. `patches/`
4. `eval_report.json`
5. `EVIDENCE.md`
6. `checksums.sha256`
"""

from __future__ import annotations

import fnmatch
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from tidaltolabs.agent_evolve._archive_gzip import StrictSingleGzipStream
from tidaltolabs.agent_evolve._archive_stores import (
    ArchiveStorePort,
    InMemoryArchiveStore,
    LocalFsArchiveStore,
)
from tidaltolabs.agent_evolve._scan_helpers import scan_bytes_and_json_markers

REQUIRED_ARCHIVE_FILES: frozenset[str] = frozenset(
    {"manifest.json", "eval_report.json", "EVIDENCE.md", "checksums.sha256"}
)
REQUIRED_ARCHIVE_DIRS: frozenset[str] = frozenset({"surface", "patches"})
REQUIRED_ARCHIVE_TOP_LEVEL: frozenset[str] = REQUIRED_ARCHIVE_FILES | REQUIRED_ARCHIVE_DIRS
PAYLOAD_TOP_LEVEL: frozenset[str] = REQUIRED_ARCHIVE_TOP_LEVEL - {"checksums.sha256"}

_FORBIDDEN_SURFACE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyc",
        ".pyo",
        ".sh",
        ".bash",
        ".zsh",
        ".bat",
        ".cmd",
        ".ps1",
        ".js",
        ".mjs",
        ".cjs",
        ".exe",
        ".so",
        ".dylib",
    }
)
_FORBIDDEN_MANIFEST_KEYS: frozenset[str] = frozenset(
    {
        "script",
        "scripts",
        "python",
        "python_code",
        "hook_code",
        "source_code",
        "exec",
        "eval",
        "shell",
        "command",
        "subprocess",
    }
)
_DEFAULT_LEAK_GLOBS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "id_rsa",
    "id_ed25519",
    "*credentials*.json",
    "*secret*.json",
)
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_CHECKSUM_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
_MAX_PAX_HEADER_ENTRIES = 64
_MAX_PAX_HEADER_BYTES = 16_384
_BINARY_ARCHIVE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".woff", ".woff2", ".ttf", ".otf"}
)


def _validate_pax_headers(pax_headers: Mapping[str, Any] | None, *, label: str) -> None:
    """校验单成员或全局 PAX 扩展头的条目数与总 UTF-8 字节数，防止超大 PAX 头绕过上限。"""
    if not pax_headers:
        return
    if len(pax_headers) > _MAX_PAX_HEADER_ENTRIES:
        raise CheckpointArchiveError(f"归档 PAX 扩展头条目数超过上限 ({_MAX_PAX_HEADER_ENTRIES}): {label!r}")
    total_bytes = sum(len(str(k).encode("utf-8")) + len(str(v).encode("utf-8")) for k, v in pax_headers.items())
    if total_bytes > _MAX_PAX_HEADER_BYTES:
        raise CheckpointArchiveError(f"归档 PAX 扩展头总字节数超过上限 ({_MAX_PAX_HEADER_BYTES}): {label!r}")


def _ancestor_prefixes(norm_path: str) -> list[str]:
    parts = norm_path.split("/")
    return ["/".join(parts[:i]) for i in range(1, len(parts))]


class _HashingReader(io.RawIOBase):
    """单遍透传读取器：在解压校验同时增量计算原始归档字节流 SHA-256。"""

    def __init__(self, inner: BinaryIO) -> None:
        self._inner = inner
        self._hasher = hashlib.sha256()
        self.total_bytes = 0

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        chunk = self._inner.read(size)
        if not chunk:
            return b""
        data = chunk if isinstance(chunk, bytes) else bytes(chunk)
        self._hasher.update(data)
        self.total_bytes += len(data)
        return data

    def readinto(self, b: Any) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def drain_remaining(self) -> None:
        """读取并哈希流尾部剩余字节（例如 gzip 尾校验后的填充）。"""
        while True:
            chunk = self._inner.read(65536)
            if not chunk:
                break
            data = chunk if isinstance(chunk, bytes) else bytes(chunk)
            self._hasher.update(data)
            self.total_bytes += len(data)

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()


class CheckpointArchiveError(ValueError):
    """Checkpoint 归档打包、完整性或安全校验失败异常。"""


@dataclass(frozen=True, slots=True)
class ArchivePackResult:
    """确定性归档打包结果摘要（纯内存 `pack_bytes` 时 `archive_path=None`）。"""

    archive_path: Path | None
    sha256: str
    size_bytes: int
    file_count: int
    checksums: dict[str, str]


@dataclass(frozen=True, slots=True)
class ArchiveVerifyResult:
    """归档包安全校验结果摘要。"""

    ok: bool
    sha256: str
    manifest: dict[str, Any]
    file_count: int
    entries: tuple[str, ...]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_member_path(raw_name: str, *, allow_dir: bool) -> str:
    """严格规范化并校验归档成员相对路径，彻底拦截 TarSlip / 绝对路径 / 盘符 / NUL。"""
    if not isinstance(raw_name, str) or not raw_name:
        raise CheckpointArchiveError("归档成员路径为空。")
    if "\x00" in raw_name:
        raise CheckpointArchiveError(f"归档成员路径包含 NUL 字节: {raw_name!r}")
    if "\\" in raw_name:
        raise CheckpointArchiveError(f"归档成员路径包含非法反斜杠: {raw_name!r}")
    stripped = raw_name.rstrip("/") if allow_dir else raw_name
    if not stripped or stripped == ".":
        raise CheckpointArchiveError(f"归档成员路径非法: {raw_name!r}")
    if stripped.startswith("/") or _WINDOWS_DRIVE_RE.match(stripped):
        raise CheckpointArchiveError(f"禁止绝对路径或盘符路径（TarSlip）: {raw_name!r}")
    parts = PurePosixPath(stripped).parts
    for part in parts:
        if part in ("..", "", "."):
            raise CheckpointArchiveError(f"禁止路径穿越或冗余段（TarSlip）: {raw_name!r}")
    return "/".join(parts)


def _matches_any_glob(rel_path: str, patterns: Sequence[str]) -> str | None:
    rel_low = rel_path.lower()
    name_low = PurePosixPath(rel_path).name.lower()
    for pat in patterns:
        pat_low = pat.lower()
        if fnmatch.fnmatchcase(rel_low, pat_low) or fnmatch.fnmatchcase(name_low, pat_low):
            return pat
    return None


def _scan_manifest_forbidden_keys(obj: Any, path: str = "$") -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            norm_k = str(key).strip().lower().replace("-", "_")
            if norm_k in _FORBIDDEN_MANIFEST_KEYS:
                raise CheckpointArchiveError(f"manifest.json 包含禁止的可执行字段 {path}.{key}。")
            _scan_manifest_forbidden_keys(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_manifest_forbidden_keys(item, f"{path}[{idx}]")


class _SuppressUnlink:
    """清理打包失败产生的临时文件。"""

    def __init__(self, path: Path) -> None:
        self._path = path

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: Any) -> None:
        try:
            self._path.unlink(missing_ok=True)
        except OSError:
            pass


class CheckpointArchiver:
    """自包含确定性 `.tar.gz` Checkpoint 归档打包、完整性与防 TarSlip 校验器。"""

    def __init__(
        self,
        *,
        leak_globs: Sequence[str] = (),
        verdict_markers: Sequence[str] = (),
        max_total_bytes: int = 50 * 1024 * 1024,
        max_member_bytes: int = 10 * 1024 * 1024,
        max_members: int = 2000,
    ) -> None:
        self._leak_globs: tuple[str, ...] = (*_DEFAULT_LEAK_GLOBS, *leak_globs)
        self._verdict_markers: tuple[str, ...] = tuple(m for m in verdict_markers if m)
        self._max_total_bytes = max(1024, int(max_total_bytes))
        self._max_member_bytes = max(1024, int(max_member_bytes))
        self._max_members = max(6, int(max_members))

    def _sanitize_entry(self, rel_path: str, data: bytes) -> None:
        matched_glob = _matches_any_glob(rel_path, self._leak_globs)
        if matched_glob is not None:
            raise CheckpointArchiveError(f"归档成员 {rel_path!r} 命中敏感泄密规则 {matched_glob!r}。")
        top = rel_path.split("/", 1)[0]
        if top == "surface":
            ext = PurePosixPath(rel_path).suffix.lower()
            if ext in _FORBIDDEN_SURFACE_EXTENSIONS:
                raise CheckpointArchiveError(f"surface/ 严禁包含可执行文件类型: {rel_path!r}")
        if rel_path == "manifest.json":
            try:
                manifest = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise CheckpointArchiveError(f"manifest.json 非合法 UTF-8 JSON: {exc}") from exc
            if not isinstance(manifest, dict):
                raise CheckpointArchiveError("manifest.json 顶层必须为 JSON 对象。")
            _scan_manifest_forbidden_keys(manifest)
        if rel_path == "eval_report.json":
            try:
                report = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise CheckpointArchiveError(f"eval_report.json 非合法 UTF-8 JSON: {exc}") from exc
            if not isinstance(report, dict):
                raise CheckpointArchiveError("eval_report.json 顶层必须为 JSON 对象。")
        ext_low = PurePosixPath(rel_path).suffix.lower()
        reject_bad_utf8 = ext_low not in _BINARY_ARCHIVE_EXTENSIONS
        scan_bytes_and_json_markers(
            data,
            markers=self._verdict_markers,
            reject_invalid_utf8=reject_bad_utf8,
            check_markers=(top == "surface"),
            error_factory=CheckpointArchiveError,
            label=f"归档成员 {rel_path!r}",
        )

    def _collect_source_files(self, source_dir: Path) -> tuple[list[str], dict[str, bytes]]:
        root = source_dir.resolve()
        if not root.exists() or not root.is_dir():
            raise CheckpointArchiveError(f"归档源目录不存在或非目录: {source_dir}")

        present_top = {entry.name for entry in root.iterdir()}
        missing = sorted(PAYLOAD_TOP_LEVEL - present_top)
        if missing:
            raise CheckpointArchiveError(f"归档源目录缺少必需顶层项: {missing}")

        dirs: set[str] = {"surface", "patches"}
        files: dict[str, bytes] = {}
        total_bytes = 0
        for top_name in sorted(PAYLOAD_TOP_LEVEL):
            top_path = root / top_name
            if top_path.is_symlink():
                raise CheckpointArchiveError(f"禁止归档符号链接: {top_name}")
            if top_name in REQUIRED_ARCHIVE_DIRS:
                if not top_path.is_dir():
                    raise CheckpointArchiveError(f"归档项 {top_name!r} 必须为目录。")
                for cur_root, cur_dirs, cur_files in os.walk(top_path, followlinks=False):
                    cur_path = Path(cur_root)
                    cur_dirs.sort()
                    cur_files.sort()
                    for d_name in cur_dirs:
                        d_full = cur_path / d_name
                        if d_full.is_symlink():
                            raise CheckpointArchiveError(f"禁止归档符号链接目录: {d_full.relative_to(root)}")
                        rel_d = _normalize_member_path(d_full.relative_to(root).as_posix(), allow_dir=True)
                        dirs.add(rel_d)
                    for f_name in cur_files:
                        f_full = cur_path / f_name
                        if f_full.is_symlink() or not f_full.is_file():
                            raise CheckpointArchiveError(f"禁止归档符号链接或特殊文件: {f_full.relative_to(root)}")
                        if f_full.stat(follow_symlinks=False).st_nlink > 1:
                            raise CheckpointArchiveError(f"禁止归档硬链接文件: {f_full.relative_to(root)}")
                        rel_f = _normalize_member_path(f_full.relative_to(root).as_posix(), allow_dir=False)
                        data = f_full.read_bytes()
                        total_bytes += len(data)
                        if len(data) > self._max_member_bytes or total_bytes > self._max_total_bytes:
                            raise CheckpointArchiveError("归档内容体积超过上限。")
                        self._sanitize_entry(rel_f, data)
                        files[rel_f] = data
            else:
                if not top_path.is_file():
                    raise CheckpointArchiveError(f"归档项 {top_name!r} 必须为常规文件。")
                if top_path.stat(follow_symlinks=False).st_nlink > 1:
                    raise CheckpointArchiveError(f"禁止归档硬链接文件: {top_name}")
                data = top_path.read_bytes()
                total_bytes += len(data)
                if len(data) > self._max_member_bytes or total_bytes > self._max_total_bytes:
                    raise CheckpointArchiveError("归档内容体积超过上限。")
                self._sanitize_entry(top_name, data)
                files[top_name] = data

        if len(files) + len(dirs) + 1 > self._max_members:
            raise CheckpointArchiveError("归档成员数量超过上限。")
        return sorted(dirs), files

    def _build_tar_gz_bytes(
        self,
        dirs: Sequence[str],
        files: Mapping[str, bytes],
    ) -> tuple[bytes, dict[str, str]]:
        """在内存中生成确定性 `.tar.gz` 字节串与 payload SHA-256 校验映射。"""
        checksums = {rel: _sha256_bytes(files[rel]) for rel in sorted(files)}
        checksum_bytes = ("\n".join(f"{digest}  {rel}" for rel, digest in checksums.items()) + "\n").encode("utf-8")
        buf = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz_fh:
            with tarfile.open(fileobj=gz_fh, mode="w", format=tarfile.PAX_FORMAT) as tf:
                for d_rel in sorted(set(dirs)):
                    info = tarfile.TarInfo(name=f"{d_rel}/")
                    info.type = tarfile.DIRTYPE
                    info.mode = 0o755
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    info.mtime = 0
                    tf.addfile(info)
                all_files = dict(files)
                all_files["checksums.sha256"] = checksum_bytes
                for f_rel in sorted(all_files):
                    payload = all_files[f_rel]
                    info = tarfile.TarInfo(name=f_rel)
                    info.type = tarfile.REGTYPE
                    info.size = len(payload)
                    info.mode = 0o644
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    info.mtime = 0
                    tf.addfile(info, io.BytesIO(payload))
        return buf.getvalue(), checksums

    def pack_bytes(
        self,
        files: Mapping[str, bytes],
        dirs: Sequence[str] = (),
    ) -> tuple[bytes, ArchivePackResult]:
        """纯内存确定性打包 `.tar.gz` 归档（零落盘，严守防 TarSlip 与声明式净化）。"""
        norm_dirs: set[str] = {"surface", "patches"}
        for raw_d in dirs:
            norm_d = _normalize_member_path(raw_d, allow_dir=True)
            top_d = norm_d.split("/", 1)[0]
            if top_d not in PAYLOAD_TOP_LEVEL:
                raise CheckpointArchiveError(f"归档目录包含未允许的顶层项: {norm_d!r}")
            norm_dirs.add(norm_d)
            norm_dirs.update(_ancestor_prefixes(norm_d))

        norm_files: dict[str, bytes] = {}
        total_bytes = 0
        for raw_f, raw_data in sorted(files.items()):
            norm_f = _normalize_member_path(raw_f, allow_dir=False)
            top_f = norm_f.split("/", 1)[0]
            if top_f == "checksums.sha256":
                raise CheckpointArchiveError("pack_bytes 不允许调用方预置 checksums.sha256。")
            if top_f not in PAYLOAD_TOP_LEVEL:
                raise CheckpointArchiveError(f"归档文件包含未允许的顶层项: {norm_f!r}")
            if not isinstance(raw_data, (bytes, bytearray)):
                raise CheckpointArchiveError(f"归档成员 {norm_f!r} 内容必须为 bytes。")
            data = bytes(raw_data)
            if norm_f in norm_files:
                raise CheckpointArchiveError(f"归档包含重复成员路径: {norm_f!r}")
            if norm_f in norm_dirs:
                raise CheckpointArchiveError(f"归档路径冲突（文件与目录同名并存）: {norm_f!r}")
            for anc in _ancestor_prefixes(norm_f):
                if anc in norm_files:
                    raise CheckpointArchiveError(f"归档路径冲突（父路径为常规文件）: {norm_f!r}")
                norm_dirs.add(anc)
            total_bytes += len(data)
            if len(data) > self._max_member_bytes or total_bytes > self._max_total_bytes:
                raise CheckpointArchiveError("归档内容体积超过上限。")
            self._sanitize_entry(norm_f, data)
            norm_files[norm_f] = data

        required_files = PAYLOAD_TOP_LEVEL - REQUIRED_ARCHIVE_DIRS
        missing = sorted(f for f in required_files if f not in norm_files)
        if missing:
            raise CheckpointArchiveError(f"归档输入缺少必需顶层文件: {missing}")
        if len(norm_files) + len(norm_dirs) + 1 > self._max_members:
            raise CheckpointArchiveError("归档成员数量超过上限。")

        raw_archive, checksums = self._build_tar_gz_bytes(sorted(norm_dirs), norm_files)
        result = ArchivePackResult(
            archive_path=None,
            sha256=_sha256_bytes(raw_archive),
            size_bytes=len(raw_archive),
            file_count=len(norm_files) + 1,
            checksums=checksums,
        )
        return raw_archive, result

    def pack(self, source_dir: Path | str, output_path: Path | str) -> ArchivePackResult:
        """将规范 Checkpoint 目录原子打包为确定性 `.tar.gz`（含 `checksums.sha256`）。"""
        dirs, files = self._collect_source_files(Path(source_dir))
        raw_archive, checksums = self._build_tar_gz_bytes(dirs, files)

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".ckpt_pack_", suffix=".tmp", dir=str(out_path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as raw_fh:
                raw_fh.write(raw_archive)
            os.replace(tmp_path, out_path)
        except BaseException:
            with _SuppressUnlink(tmp_path):
                pass
            raise

        return ArchivePackResult(
            archive_path=out_path,
            sha256=_sha256_bytes(raw_archive),
            size_bytes=len(raw_archive),
            file_count=len(files) + 1,
            checksums=checksums,
        )

    def _inspect_tar_stream(self, raw_fh: BinaryIO) -> tuple[dict[str, bytes], list[str], dict[str, Any]]:
        """从二进制流读取并执行全量安全、结构、校验和与净化检查。"""
        seen_paths: set[str] = set()
        file_paths: set[str] = set()
        dir_paths: set[str] = set()
        top_levels: set[str] = set()
        dirs: list[str] = []
        file_bytes: dict[str, bytes] = {}
        total_bytes = 0
        member_count = 0
        max_stream_bytes = self._max_total_bytes + self._max_members * 8192 + 1_048_576

        last_data_end = 0
        try:
            gz_stream = StrictSingleGzipStream(
                raw_fh,
                max_bytes=max_stream_bytes,
                error_factory=CheckpointArchiveError,
            )
            with tarfile.open(fileobj=gz_stream, mode="r|") as tf:
                _validate_pax_headers(tf.pax_headers, label="<global>")
                for member in tf:
                    member_count += 1
                    if member_count > self._max_members:
                        raise CheckpointArchiveError("归档成员数量超过上限。")
                    _validate_pax_headers(tf.pax_headers, label="<global>")
                    _validate_pax_headers(member.pax_headers, label=member.name)
                    if member.issym() or member.islnk():
                        raise CheckpointArchiveError(f"禁止符号链接或硬链接（TarSlip）: {member.name!r}")
                    if member.ischr() or member.isblk() or member.isfifo() or member.isdev():
                        raise CheckpointArchiveError(f"禁止设备或特殊文件: {member.name!r}")
                    if not (member.isdir() or member.isfile()):
                        raise CheckpointArchiveError(f"不支持的归档条目类型: {member.name!r}")
                    norm = _normalize_member_path(member.name, allow_dir=member.isdir())
                    if norm in seen_paths:
                        raise CheckpointArchiveError(f"归档包含重复成员路径: {norm!r}")
                    ancestors = _ancestor_prefixes(norm)
                    for anc in ancestors:
                        if anc in file_paths:
                            raise CheckpointArchiveError(f"归档路径冲突（父路径为常规文件）: {norm!r}")
                        dir_paths.add(anc)
                    if member.isdir():
                        if norm in file_paths:
                            raise CheckpointArchiveError(f"归档路径冲突（文件与目录同名并存）: {norm!r}")
                        dir_paths.add(norm)
                        seen_paths.add(norm)
                        top_levels.add(norm.split("/", 1)[0])
                        dirs.append(norm)
                        if member.offset_data > last_data_end:
                            last_data_end = member.offset_data
                        continue
                    if norm in dir_paths or norm in REQUIRED_ARCHIVE_DIRS:
                        raise CheckpointArchiveError(f"归档路径冲突（文件与目录同名并存）: {norm!r}")
                    seen_paths.add(norm)
                    file_paths.add(norm)
                    top_levels.add(norm.split("/", 1)[0])
                    if member.size < 0 or member.size > self._max_member_bytes:
                        raise CheckpointArchiveError(f"归档单文件体积超过上限: {norm!r}")
                    total_bytes += member.size
                    if total_bytes > self._max_total_bytes:
                        raise CheckpointArchiveError("归档解压总体积超过上限。")
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        raise CheckpointArchiveError(f"无法读取归档文件内容: {norm!r}")
                    data = extracted.read(self._max_member_bytes + 1)
                    if len(data) != member.size or len(data) > self._max_member_bytes:
                        raise CheckpointArchiveError(f"归档文件长度异常: {norm!r}")
                    member_end = member.offset_data + ((member.size + 511) // 512) * 512
                    if member_end > last_data_end:
                        last_data_end = member_end
                    file_bytes[norm] = data
            # 排空剩余 tar 尾部字节至严格单成员 gzip EOF，并校验无非零走私或多余 NUL 垃圾
            while True:
                chunk = gz_stream.read(65536)
                if not chunk:
                    break
                if any(chunk):
                    raise CheckpointArchiveError("tar EOF 后存在非零尾随走私数据，已拒绝。")
            if gz_stream.last_nonzero_end > last_data_end:
                raise CheckpointArchiveError("tar EOF 后存在非零尾随走私数据，已拒绝。")
            total_unpacked = gz_stream.total_out
            if total_unpacked % 512 != 0:
                raise CheckpointArchiveError("tar 流总长度非 512 字节块对齐，存在尾随垃圾。")
            min_tar_end = last_data_end + 1024
            std_tar_end = ((min_tar_end + tarfile.RECORDSIZE - 1) // tarfile.RECORDSIZE) * tarfile.RECORDSIZE
            if total_unpacked > std_tar_end:
                raise CheckpointArchiveError("tar EOF 后存在多余尾随 NUL 填充垃圾，已拒绝。")
        except (tarfile.TarError, EOFError, zlib.error) as exc:
            raise CheckpointArchiveError(f"无效的 tar.gz 归档文件: {exc}") from exc
        except OSError as exc:
            raise CheckpointArchiveError(f"读取归档文件失败: {exc}") from exc

        missing = sorted(REQUIRED_ARCHIVE_TOP_LEVEL - top_levels)
        unexpected = sorted(top_levels - REQUIRED_ARCHIVE_TOP_LEVEL)
        if missing:
            raise CheckpointArchiveError(f"归档缺少必需顶层项: {missing}")
        if unexpected:
            raise CheckpointArchiveError(f"归档包含未允许的顶层项: {unexpected}")
        for req_file in sorted(REQUIRED_ARCHIVE_FILES):
            if req_file not in file_bytes:
                raise CheckpointArchiveError(f"必需文件 {req_file!r} 必须为常规文件。")
        for req_dir in sorted(REQUIRED_ARCHIVE_DIRS):
            if req_dir not in dirs and not any(p.startswith(f"{req_dir}/") for p in file_bytes):
                raise CheckpointArchiveError(f"必需项 {req_dir!r} 必须为目录。")

        try:
            checksum_text = file_bytes["checksums.sha256"].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CheckpointArchiveError("checksums.sha256 非合法 UTF-8 文本。") from exc
        declared: dict[str, str] = {}
        for line in checksum_text.splitlines():
            if not line.strip():
                continue
            match = _CHECKSUM_LINE_RE.fullmatch(line)
            if match is None:
                raise CheckpointArchiveError(f"checksums.sha256 行格式非法: {line!r}")
            digest, raw_rel = match.group(1), match.group(2)
            norm_rel = _normalize_member_path(raw_rel, allow_dir=False)
            if norm_rel in declared:
                raise CheckpointArchiveError(f"checksums.sha256 存在重复条目: {norm_rel!r}")
            declared[norm_rel] = digest

        actual_payload_files = {k: v for k, v in file_bytes.items() if k != "checksums.sha256"}
        missing_in_checksums = sorted(set(actual_payload_files) - set(declared))
        missing_in_archive = sorted(set(declared) - set(actual_payload_files))
        if missing_in_checksums:
            raise CheckpointArchiveError(f"checksums.sha256 漏记文件: {missing_in_checksums}")
        if missing_in_archive:
            raise CheckpointArchiveError(f"checksums.sha256 引用了不存在的文件: {missing_in_archive}")
        for rel, data in sorted(actual_payload_files.items()):
            if _sha256_bytes(data) != declared[rel]:
                raise CheckpointArchiveError(f"文件 {rel!r} SHA-256 校验不匹配。")
            self._sanitize_entry(rel, data)

        manifest = json.loads(file_bytes["manifest.json"].decode("utf-8"))
        return file_bytes, sorted(dirs), manifest

    def _inspect_tar(self, archive_path: Path) -> tuple[dict[str, bytes], list[str], dict[str, Any]]:
        if not archive_path.is_file() or archive_path.is_symlink():
            raise CheckpointArchiveError(f"归档文件不存在或为符号链接: {archive_path}")
        try:
            with archive_path.open("rb") as raw_fh:
                return self._inspect_tar_stream(raw_fh)
        except OSError as exc:
            raise CheckpointArchiveError(f"读取归档文件失败: {exc}") from exc

    def verify_stream(self, raw_fh: BinaryIO) -> ArchiveVerifyResult:
        """单遍流式校验 `.tar.gz` 归档包（边解压校验边计算原始压缩流 SHA-256）。"""
        # 注意：tarfile.open(mode="r|") 会在首个全零块停止，其内部 10240B 缓冲已读完末尾，
        # _StrictSingleGzipStream 亦已确认 gzip EOF 后无任何尾随字节
        hashing = _HashingReader(raw_fh)
        file_bytes, _, manifest = self._inspect_tar_stream(hashing)  # type: ignore[arg-type]
        return ArchiveVerifyResult(
            ok=True,
            sha256=hashing.hexdigest(),
            manifest=manifest,
            file_count=len(file_bytes),
            entries=tuple(sorted(file_bytes)),
        )

    def verify_bytes(self, data: bytes) -> ArchiveVerifyResult:
        """纯内存校验 `.tar.gz` 归档字节串（零落盘）。"""
        if not isinstance(data, (bytes, bytearray)):
            raise CheckpointArchiveError("归档数据必须为 bytes。")
        return self.verify_stream(io.BytesIO(bytes(data)))

    def verify(self, archive_path: Path | str) -> ArchiveVerifyResult:
        """校验归档包的路径安全性、固定 6 项结构、SHA-256 与声明式净化。"""
        path = Path(archive_path)
        file_bytes, _, manifest = self._inspect_tar(path)
        return ArchiveVerifyResult(
            ok=True,
            sha256=_sha256_file(path),
            manifest=manifest,
            file_count=len(file_bytes),
            entries=tuple(sorted(file_bytes)),
        )

    def extract(self, archive_path: Path | str, dest_dir: Path | str) -> ArchiveVerifyResult:
        """先全量校验归档安全性，再解包至同级临时目录并原子替换至 `dest_dir`（失败零残留）。"""
        path = Path(archive_path)
        file_bytes, dirs, manifest = self._inspect_tar(path)
        dest_raw = Path(dest_dir)
        if dest_raw.is_symlink():
            raise CheckpointArchiveError(f"禁止解包至符号链接目标目录: {dest_dir}")
        dest_root = dest_raw.resolve()
        resolved_archive = path.resolve()
        try:
            resolved_archive.relative_to(dest_root)
        except ValueError:
            pass
        else:
            raise CheckpointArchiveError("解包目标目录不得包含源归档文件。")
        archive_sha = _sha256_file(path)
        dest_root.parent.mkdir(parents=True, exist_ok=True)
        stage_dir = Path(tempfile.mkdtemp(prefix=".ckpt_extract_", dir=str(dest_root.parent)))
        stage_root = stage_dir.resolve()
        backup_dir: Path | None = None
        try:
            for d_rel in dirs:
                target_dir = (stage_root / d_rel).resolve()
                try:
                    target_dir.relative_to(stage_root)
                except ValueError as exc:
                    raise CheckpointArchiveError(f"解包目录逃逸目标根路径: {d_rel!r}") from exc
                target_dir.mkdir(parents=True, exist_ok=True)
            for f_rel, data in sorted(file_bytes.items()):
                target_file = (stage_root / f_rel).resolve()
                try:
                    target_file.relative_to(stage_root)
                except ValueError as exc:
                    raise CheckpointArchiveError(f"解包文件逃逸目标根路径: {f_rel!r}") from exc
                target_file.parent.mkdir(parents=True, exist_ok=True)
                target_file.write_bytes(data)
            if dest_root.exists():
                if not dest_root.is_dir():
                    raise CheckpointArchiveError(f"解包目标路径已存在且非目录: {dest_dir}")
                backup_dir = Path(tempfile.mkdtemp(prefix=".ckpt_bak_", dir=str(dest_root.parent)))
                backup_dir.rmdir()
                os.replace(dest_root, backup_dir)
                try:
                    os.replace(stage_root, dest_root)
                except BaseException:
                    os.replace(backup_dir, dest_root)
                    backup_dir = None
                    raise
                shutil.rmtree(backup_dir, ignore_errors=True)
            else:
                os.replace(stage_root, dest_root)
        except BaseException:
            if stage_root.exists():
                shutil.rmtree(stage_root, ignore_errors=True)
            raise
        return ArchiveVerifyResult(
            ok=True,
            sha256=archive_sha,
            manifest=manifest,
            file_count=len(file_bytes),
            entries=tuple(sorted(file_bytes)),
        )


__all__ = [
    "ArchivePackResult",
    "ArchiveStorePort",
    "ArchiveVerifyResult",
    "CheckpointArchiveError",
    "CheckpointArchiver",
    "InMemoryArchiveStore",
    "LocalFsArchiveStore",
    "PAYLOAD_TOP_LEVEL",
    "REQUIRED_ARCHIVE_DIRS",
    "REQUIRED_ARCHIVE_FILES",
    "REQUIRED_ARCHIVE_TOP_LEVEL",
]
