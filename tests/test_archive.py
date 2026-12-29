"""CheckpointArchiver 固定 6 项、SHA-256 与防 TarSlip 校验测试。"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from tidaltolabs.agent_evolve import (
    REQUIRED_ARCHIVE_TOP_LEVEL,
    CheckpointArchiveError,
    CheckpointArchiver,
)


def _create_valid_source_dir(base: Path) -> Path:
    src = base / "src"
    (src / "surface").mkdir(parents=True)
    (src / "patches").mkdir(parents=True)
    (src / "surface" / "prompt.md").write_text("hello evolve\n", encoding="utf-8")
    (src / "patches" / "hint.patch").write_text("--- a/x\n+++ b/x\n", encoding="utf-8")
    (src / "manifest.json").write_text(
        json.dumps({"runtime_key": "rt1", "checkpoint_id": "ckpt-1"}),
        encoding="utf-8",
    )
    (src / "eval_report.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    (src / "EVIDENCE.md").write_text("# Evidence\n", encoding="utf-8")
    return src


def test_pack_verify_and_extract_roundtrip(tmp_path: Path) -> None:
    """确定性打包应包含固定 6 项顶层并支持校验和解包。"""
    src = _create_valid_source_dir(tmp_path)
    out = tmp_path / "ckpt-1.tar.gz"
    archiver = CheckpointArchiver()

    pack_res = archiver.pack(src, out)
    assert out.is_file()
    assert pack_res.file_count == 6
    assert "surface/prompt.md" in pack_res.checksums

    verify_res = archiver.verify(out)
    assert verify_res.ok is True
    top_levels = {entry.split("/", 1)[0] for entry in verify_res.entries}
    assert top_levels == REQUIRED_ARCHIVE_TOP_LEVEL

    extract_dir = tmp_path / "extracted"
    archiver.extract(out, extract_dir)
    assert (extract_dir / "surface" / "prompt.md").read_text(encoding="utf-8") == "hello evolve\n"


def test_archive_blocks_tarslip_and_symlink(tmp_path: Path) -> None:
    """恶意路径穿越与符号链接归档必须被拦截。"""
    archiver = CheckpointArchiver()

    # 路径穿越 ../evil
    slip_tar = tmp_path / "slip.tar.gz"
    with tarfile.open(slip_tar, mode="w:gz") as tf:
        data = b"pwn"
        info = tarfile.TarInfo(name="../evil.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(CheckpointArchiveError, match="TarSlip"):
        archiver.verify(slip_tar)

    # 符号链接
    sym_tar = tmp_path / "sym.tar.gz"
    with tarfile.open(sym_tar, mode="w:gz") as tf:
        info = tarfile.TarInfo(name="surface/link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(CheckpointArchiveError, match="符号链接"):
        archiver.verify(sym_tar)


def test_archive_rejects_executable_surface_and_tampered_checksum(tmp_path: Path) -> None:
    """surface/ 可执行文件、manifest 可执行键与篡改 checksum 均须拦截。"""
    src = _create_valid_source_dir(tmp_path)
    (src / "surface" / "evil.py").write_text("print(1)\n", encoding="utf-8")
    archiver = CheckpointArchiver()
    with pytest.raises(CheckpointArchiveError, match="可执行文件"):
        archiver.pack(src, tmp_path / "bad_exec.tar.gz")

    (src / "surface" / "evil.py").unlink()
    (src / "manifest.json").write_text(json.dumps({"script": "rm -rf /"}), encoding="utf-8")
    with pytest.raises(CheckpointArchiveError, match="可执行字段"):
        archiver.pack(src, tmp_path / "bad_manifest.tar.gz")

    # 合法打包后篡改 checksums.sha256
    (src / "manifest.json").write_text(json.dumps({"runtime_key": "rt1"}), encoding="utf-8")
    good_tar = tmp_path / "good.tar.gz"
    archiver.pack(src, good_tar)
    tampered_tar = tmp_path / "tampered.tar.gz"
    with tarfile.open(good_tar, mode="r:gz") as src_tf, tarfile.open(tampered_tar, mode="w:gz") as dst_tf:
        for member in src_tf.getmembers():
            fh = src_tf.extractfile(member)
            data = fh.read() if fh is not None else b""
            if member.name == "surface/prompt.md":
                data = b"tampered!\n"
                member.size = len(data)
            dst_tf.addfile(member, io.BytesIO(data) if member.isfile() else None)
    with pytest.raises(CheckpointArchiveError, match="SHA-256"):
        archiver.verify(tampered_tar)
