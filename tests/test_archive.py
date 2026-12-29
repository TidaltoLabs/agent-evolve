"""CheckpointArchiver 固定 6 项、SHA-256 与防 TarSlip 校验测试。"""

from __future__ import annotations

import io
import json
import os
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


def test_archive_blocks_pax_bomb_and_member_flood(tmp_path: Path) -> None:
    """20MB PAX 扩展头与 50k 空目录压缩炸弹必须被流式限制与 PAX 校验拦截。"""
    src = _create_valid_source_dir(tmp_path)
    base_tar = tmp_path / "base.tar.gz"
    CheckpointArchiver().pack(src, base_tar)

    # 1. 构造含 20 MB PAX 扩展头的归档
    pax_bomb = tmp_path / "pax_bomb.tar.gz"
    huge_val = "A" * (20 * 1024 * 1024)
    with tarfile.open(base_tar, mode="r:gz") as r_tf, tarfile.open(
        pax_bomb, mode="w:gz", format=tarfile.PAX_FORMAT
    ) as w_tf:
        for member in r_tf.getmembers():
            fh = r_tf.extractfile(member)
            data = fh.read() if fh is not None else None
            if member.name == "surface/prompt.md":
                member.pax_headers = {"comment": huge_val}
            w_tf.addfile(member, io.BytesIO(data) if data is not None else None)

    small_archiver = CheckpointArchiver(max_member_bytes=1024, max_total_bytes=4096, max_members=20)
    with pytest.raises(CheckpointArchiveError, match="PAX|压缩炸弹|上限"):
        small_archiver.verify(pax_bomb)

    # 2. 构造 50,000 个空目录的压缩炸弹
    flood_tar = tmp_path / "flood.tar.gz"
    with tarfile.open(flood_tar, mode="w:gz", format=tarfile.USTAR_FORMAT) as w_tf:
        for i in range(50_000):
            info = tarfile.TarInfo(name=f"surface/d{i}/")
            info.type = tarfile.DIRTYPE
            w_tf.addfile(info)

    with pytest.raises(CheckpointArchiveError, match="成员数量|上限"):
        small_archiver.verify(flood_tar)


def test_archive_blocks_file_dir_collision_and_extracts_atomically(tmp_path: Path) -> None:
    """顶层文件 `surface` 与 `surface/a.md` 并存必须在 verify 阶段拒绝，且目标目录无残留。"""
    src = _create_valid_source_dir(tmp_path)
    good_tar = tmp_path / "good_atomic.tar.gz"
    archiver = CheckpointArchiver()
    archiver.pack(src, good_tar)

    collision_tar = tmp_path / "collision.tar.gz"
    with tarfile.open(good_tar, mode="r:gz") as r_tf, tarfile.open(collision_tar, mode="w:gz") as w_tf:
        for member in r_tf.getmembers():
            if member.name.rstrip("/") == "surface":
                continue
            fh = r_tf.extractfile(member)
            data = fh.read() if fh is not None else None
            w_tf.addfile(member, io.BytesIO(data) if data is not None else None)
        fake_file = tarfile.TarInfo(name="surface")
        fake_payload = b"clash"
        fake_file.size = len(fake_payload)
        w_tf.addfile(fake_file, io.BytesIO(fake_payload))

    with pytest.raises(CheckpointArchiveError, match="路径冲突"):
        archiver.verify(collision_tar)

    # 反向顺序：常规文件 surface 出现在 surface/prompt.md 之前
    collision_before = tmp_path / "collision_before.tar.gz"
    with tarfile.open(good_tar, mode="r:gz") as r_tf, tarfile.open(collision_before, mode="w:gz") as w_tf:
        fake_file = tarfile.TarInfo(name="surface")
        fake_payload = b"clash"
        fake_file.size = len(fake_payload)
        w_tf.addfile(fake_file, io.BytesIO(fake_payload))
        for member in r_tf.getmembers():
            if member.name.rstrip("/") == "surface":
                continue
            fh = r_tf.extractfile(member)
            data = fh.read() if fh is not None else None
            w_tf.addfile(member, io.BytesIO(data) if data is not None else None)

    with pytest.raises(CheckpointArchiveError, match="路径冲突"):
        archiver.verify(collision_before)

    dest = tmp_path / "atomic_dest"
    with pytest.raises(CheckpointArchiveError, match="路径冲突"):
        archiver.extract(collision_tar, dest)
    assert not dest.exists()

    # 正常原子解包覆盖旧目录
    dest.mkdir()
    (dest / "stale.txt").write_text("old", encoding="utf-8")
    archiver.extract(good_tar, dest)
    assert (dest / "surface" / "prompt.md").is_file()
    assert not (dest / "stale.txt").exists()


def test_archive_blocks_hardlink_and_uppercase_leak_glob(tmp_path: Path) -> None:
    """pack() 必须拦截硬链接（st_nlink > 1）及大写变体 `.ENV`。"""
    archiver = CheckpointArchiver()

    # 硬链接
    src_hl = _create_valid_source_dir(tmp_path / "hl")
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("top-secret", encoding="utf-8")
    os.link(outside_secret, src_hl / "surface" / "leak.txt")
    with pytest.raises(CheckpointArchiveError, match="硬链接"):
        archiver.pack(src_hl, tmp_path / "hl.tar.gz")

    # 大小写敏感绕过 .ENV
    src_env = _create_valid_source_dir(tmp_path / "env")
    (src_env / "surface" / ".ENV").write_text("API_KEY=secret\n", encoding="utf-8")
    with pytest.raises(CheckpointArchiveError, match="敏感泄密规则"):
        archiver.pack(src_env, tmp_path / "env.tar.gz")
