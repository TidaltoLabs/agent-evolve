"""EpochGitWorkspace 真 Git 换代归零、归档与 git apply --check 集成测试。"""

from __future__ import annotations

import subprocess
import tarfile
from pathlib import Path

import pytest

from tidaltolabs.agent_evolve import EpochGitWorkspace, ExperienceLibrary, make_experience_entry


def _init_baseline_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    guard_file = repo_dir / "guard.txt"
    guard_file.write_text("line1\nline2\n", encoding="utf-8")
    subprocess.run(["git", "add", "guard.txt"], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True)
    return sha.stdout.strip()


def test_epoch_reset_archives_old_repo_and_preserves_library(tmp_path: Path) -> None:
    """换代后旧工作 Git 完整归档、新代 commit_count == 1、persistent/library 字节级零丢失。"""
    ws = EpochGitWorkspace(tmp_path, "rt_epoch")
    ver = ws.preflight()
    assert "git version" in ver.lower()

    lib = ExperienceLibrary(tmp_path, "rt_epoch")
    lib.record_entry(
        make_experience_entry(
            entry_id="e1",
            domain="finance",
            checkpoint_id="ckpt-v1-1",
            epoch_id="1.0.0-aaa111",
            attribution="helped",
            summary="强化币种校验",
            evidence_refs=("eval:diag+0.25",),
            metric_deltas={"diag": 0.25},
        )
    )
    lib_before = lib.snapshot_files()

    # 世代 1 初始化
    r1 = ws.sync_epoch(
        app_version="1.0.0",
        app_base_commit="aaa111222333",
        surface_files={"surface/system_prompt.md": "v1 prompt\n"},
    )
    assert r1.reset_performed is True
    assert r1.commit_count == 1
    assert ws.commit_count() == 1

    # 同代再次同步幂等
    r1_dup = ws.sync_epoch(
        app_version="1.0.0",
        app_base_commit="aaa111222333",
        surface_files={"surface/system_prompt.md": "v1 prompt\n"},
    )
    assert r1_dup.reset_performed is False
    assert r1_dup.commit_count == 1

    # 世代 1 提交一个 Checkpoint
    ckpt = ws.commit_checkpoint(
        checkpoint_id="ckpt-v1-1",
        surface_files={"surface/system_prompt.md": "v1 prompt improved\n"},
        summary="改进 v1 提示词",
    )
    assert ckpt.tag_name == "ckpt/ckpt-v1-1"
    assert "v1 prompt improved" in ckpt.diff_text
    assert ws.commit_count() == 2

    # 换代至世代 2：归档旧代、新代 0 历史归零
    r2 = ws.sync_epoch(
        app_version="2.0.0",
        app_base_commit="bbb444555666",
        surface_files={"surface/system_prompt.md": "v2 baseline\n"},
    )
    assert r2.reset_performed is True
    assert r2.archived_path is not None and r2.archived_path.is_file()
    assert r2.commit_count == 1
    assert ws.commit_count() == 1

    # 归档包可读且包含旧代内容
    with tarfile.open(r2.archived_path, mode="r:gz") as tf:
        names = tf.getnames()
    assert any(name.endswith("surface/system_prompt.md") for name in names)

    # 验证跨代经验库字节级零丢失
    assert lib.snapshot_files() == lib_before


def test_commit_checkpoint_validates_git_apply_check(tmp_path: Path) -> None:
    """附带 .patch 守卫建议时必须通过基线仓库 git apply --check 校验。"""
    app_repo = tmp_path / "app_repo"
    base_sha = _init_baseline_repo(app_repo)

    ws = EpochGitWorkspace(tmp_path / "evolve_root", "rt_patch")
    ws.sync_epoch(
        app_version="1.3.0",
        app_base_commit=base_sha,
        surface_files={"surface/prompt.md": "base\n"},
    )

    valid_patch = (
        "diff --git a/guard.txt b/guard.txt\n"
        "--- a/guard.txt\n"
        "+++ b/guard.txt\n"
        "@@ -1,2 +1,3 @@\n"
        " line1\n"
        " line2\n"
        "+line3_guard\n"
    )
    res = ws.commit_checkpoint(
        checkpoint_id="ckpt-patch-ok",
        surface_files={"surface/prompt.md": "improved\n"},
        patch_content=valid_patch,
        apply_check_repo=app_repo,
    )
    assert res.patch_check_ok is True
    assert res.patch_path is not None and res.patch_path.is_file()

    bad_patch = (
        "diff --git a/guard.txt b/guard.txt\n"
        "--- a/guard.txt\n"
        "+++ b/guard.txt\n"
        "@@ -1,2 +1,2 @@\n"
        "-nonexistent\n"
        "+broken\n"
    )
    with pytest.raises(ValueError, match="git apply --check"):
        ws.commit_checkpoint(
            checkpoint_id="ckpt-patch-bad",
            surface_files={"surface/prompt.md": "bad\n"},
            patch_content=bad_patch,
            apply_check_repo=app_repo,
        )
