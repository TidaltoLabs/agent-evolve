"""ExperienceLibrary 四态因果归因、NO_ENTRY 与人工批注回流测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from tidaltolabs.agent_evolve import (
    NO_ENTRY_SENTINEL,
    ExperienceLibrary,
    make_experience_entry,
)


def test_experience_library_attribution_and_no_entry(tmp_path: Path) -> None:
    """严拒无证据 helped/hurt 臆造，支持 NO_ENTRY 与四态归因记录。"""
    lib = ExperienceLibrary(tmp_path, "rt_lib")

    # 无证据 helped 必须拒绝
    with pytest.raises(ValueError, match="严禁无证据臆造"):
        make_experience_entry(
            entry_id="bad-1",
            domain="bi",
            checkpoint_id="ckpt-bad",
            epoch_id="1.3.0-abc",
            attribution="helped",
            summary="感觉更准了",
        )

    # 合法的四态条目
    for idx, attr in enumerate(("helped", "hurt", "no_observed_effect", "confounded")):
        lib.record_entry(
            make_experience_entry(
                entry_id=f"e-{idx}",
                domain="bi",
                checkpoint_id=f"ckpt-{idx}",
                epoch_id="1.3.0-abc",
                attribution=attr,
                summary=f"状态 {attr} 验证记录",
                evidence_refs=("eval:run-1",) if attr in ("helped", "hurt") else (),
                metric_deltas={"diag": 0.1 if attr == "helped" else -0.1} if attr in ("helped", "hurt") else {},
            )
        )

    sentinel = lib.record_no_entry(
        domain="bi",
        checkpoint_id="ckpt-none",
        epoch_id="1.3.0-abc",
        reason="信号太弱不沉淀经验",
    )
    assert sentinel == NO_ENTRY_SENTINEL
    assert len(lib.read_entries("bi")) == 4
    assert len(lib.read_no_entry_records("bi")) == 1


def test_human_review_feedback_and_index_reload(tmp_path: Path) -> None:
    """人工审批/驳回批注必须结构化回流对应领域并动态重建 INDEX.md。"""
    lib = ExperienceLibrary(tmp_path, "rt_rev")
    lib.record_entry(
        make_experience_entry(
            entry_id="e-sql",
            domain="sql",
            checkpoint_id="ckpt-sql-1",
            epoch_id="1.3.0-xyz",
            attribution="helped",
            summary="避免 JOIN 笛卡尔积",
            evidence_refs=("trace:case-9",),
        )
    )

    # 模拟新进程重启后自动恢复 checkpoint_id -> domain 映射
    lib_reloaded = ExperienceLibrary(tmp_path, "rt_rev")
    review = lib_reloaded.record_human_review(
        "ckpt-sql-1",
        approved=False,
        note="驳回：示例未覆盖跨年分区字段。",
        reviewer="alice",
    )
    assert review.domain == "sql"
    assert review.approved is False

    reviews = lib_reloaded.read_human_reviews("sql")
    assert len(reviews) == 1
    assert reviews[0]["note"] == "驳回：示例未覆盖跨年分区字段。"

    index_text = (lib_reloaded.library_dir / "INDEX.md").read_text(encoding="utf-8")
    assert "## sql" in index_text
    assert "驳回 1 次" in index_text
    assert "[HUMAN:REJECTED]" in index_text
    assert "ckpt-sql-1" in index_text
