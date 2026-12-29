"""EpochGitWorkspace 真 Git 换代归零、归档与 git apply --check 集成测试。"""

from __future__ import annotations

import json
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

from tidaltolabs.agent_evolve import EpochGitWorkspace, EpochState, ExperienceLibrary, make_experience_entry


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


def test_epoch_state_rejects_traversal_and_archive_filters_symlinks(tmp_path: Path) -> None:
    """篡改 `.epoch_state.json` 越界 `epoch_id` 必须拦截，归档旧代必须跳过软链。"""
    with pytest.raises(ValueError, match="epoch_id"):
        EpochState.from_dict(
            {
                "runtime_key": "demo_rt",
                "epoch_id": "../../persistent/demo_rt",
                "app_version": "1.0.0",
                "app_base_commit": "abc123",
                "initial_commit": "def456",
                "created_at": "2026-01-01T00:00:00+00:00",
            }
        )

    ws = EpochGitWorkspace(tmp_path, "demo_rt")
    ws.sync_epoch(
        app_version="1.0.0",
        app_base_commit="abc123",
        surface_files={"surface/prompt.md": "v1\n"},
    )
    # 在 repo_dir 中放入符号链接，换代归档时必须被过滤
    link_path = ws.repo_dir / "link.txt"
    os.symlink("/etc/passwd", link_path)

    r2 = ws.sync_epoch(
        app_version="2.0.0",
        app_base_commit="def456",
        surface_files={"surface/prompt.md": "v2\n"},
    )
    assert r2.archived_path is not None
    with tarfile.open(r2.archived_path, mode="r:gz") as tf:
        assert not any(m.issym() or m.islnk() for m in tf.getmembers())
        assert not any(m.name.endswith("link.txt") for m in tf.getmembers())

    # 篡改 .epoch_state.json 后换代必须直接拒绝，绝不写入 archives_dir 之外
    persistent_marker = ws.persistent_dir / "keep.txt"
    persistent_marker.write_text("do-not-touch", encoding="utf-8")
    state_file = ws.repo_dir / ".epoch_state.json"
    tampered = json.loads(state_file.read_text(encoding="utf-8"))
    tampered["epoch_id"] = "../../persistent/demo_rt"
    state_file.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(ValueError, match="epoch_id"):
        ws.sync_epoch(
            app_version="3.0.0",
            app_base_commit="ghi789",
            surface_files={"surface/prompt.md": "v3\n"},
        )
    assert persistent_marker.read_text(encoding="utf-8") == "do-not-touch"
    assert not any(p.name.startswith("demo_rt-") for p in (tmp_path / "persistent").iterdir())


def test_epoch_git_rejects_invalid_tags_symlink_patches_and_symlink_root(tmp_path: Path) -> None:
    """非法 tag 字符不得留下脏提交；120000 软链/二进制补丁与软链 epoch_git 必须拒绝。"""
    app_repo = tmp_path / "app_repo"
    base_sha = _init_baseline_repo(app_repo)

    ws = EpochGitWorkspace(tmp_path / "evolve_root", "rt_sec")
    ws.sync_epoch(
        app_version="1.3.0",
        app_base_commit=base_sha,
        surface_files={"surface/prompt.md": "base\n"},
    )
    assert ws.commit_count() == 1

    for bad_id in ("ckpt:v1", "ckpt.lock", "ckpt.", "../../pwn"):
        with pytest.raises(ValueError):
            ws.commit_checkpoint(
                checkpoint_id=bad_id,
                surface_files={"surface/prompt.md": "dirty\n"},
            )
    assert ws.commit_count() == 1

    symlink_patch = (
        "diff --git a/evil_link b/evil_link\n"
        "new file mode 120000\n"
        "index 0000000..1111111\n"
        "--- /dev/null\n"
        "+++ b/evil_link\n"
        "@@ -0,0 +1 @@\n"
        "+/etc/passwd\n"
    )
    assert ws.verify_patch_applies(symlink_patch, app_repo) is False

    binary_patch = (
        "diff --git a/bin.dat b/bin.dat\n"
        "new file mode 100644\n"
        "GIT binary patch\n"
        "literal 4\n"
        "LcmZQzU|<0U00000\n"
    )
    assert ws.verify_patch_applies(binary_patch, app_repo) is False

    # epoch_git 若被软链指向 persistent/ 必须拒绝清理
    root2 = tmp_path / "sym_root"
    (root2 / "persistent" / "rt_sym").mkdir(parents=True)
    sentinel = root2 / "persistent" / "rt_sym" / "important.md"
    sentinel.write_text("safe", encoding="utf-8")
    os.symlink(root2 / "persistent", root2 / "epoch_git")
    ws2 = EpochGitWorkspace(root2, "rt_sym")
    with pytest.raises(ValueError, match="符号链接|边界"):
        ws2.sync_epoch(
            app_version="1.0.0",
            app_base_commit="abc123",
            surface_files={"surface/prompt.md": "x\n"},
        )
    assert sentinel.read_text(encoding="utf-8") == "safe"


def test_epoch_git_tenant_scope_isolation(tmp_path: Path) -> None:
    """非 global 的 tenant_scope 必须隔离于 tenants/<scope>/ 子树且保持 global 旧布局不变。"""
    ws_global = EpochGitWorkspace(tmp_path, "rt_t")
    ws_a = EpochGitWorkspace(tmp_path, "rt_t", tenant_scope="tenant_a")
    ws_b = EpochGitWorkspace(tmp_path, "rt_t", tenant_scope="tenant_b")

    assert ws_global.repo_dir == (tmp_path / "epoch_git" / "rt_t").resolve()
    assert ws_a.repo_dir == (tmp_path / "tenants" / "tenant_a" / "epoch_git" / "rt_t").resolve()
    assert ws_b.repo_dir == (tmp_path / "tenants" / "tenant_b" / "epoch_git" / "rt_t").resolve()
    assert ws_a.persistent_dir != ws_b.persistent_dir

    r_a = ws_a.sync_epoch(app_version="1.0.0", app_base_commit="aaa", surface_files={"surface/p.md": "a\n"})
    assert r_a.state.tenant_scope == "tenant_a"
    assert "tenant_scope: tenant_a" in (ws_a.repo_dir / "manifest.yaml").read_text(encoding="utf-8")
    loaded = ws_a.load_state()
    assert loaded is not None and loaded.tenant_scope == "tenant_a"

    with pytest.raises(ValueError, match="tenant_scope"):
        EpochGitWorkspace(tmp_path, "rt_t", tenant_scope="../escape")
