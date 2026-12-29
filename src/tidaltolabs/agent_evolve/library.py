"""跨代持久化元级经验库（ExperienceLibrary，严守 D48 / C91）。"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from tidaltolabs.agent_core.checkpoint import validate_runtime_key
from tidaltolabs.agent_eval import DEFAULT_VERDICT_MARKERS
from tidaltolabs.agent_eval import sanitize_verdict_markers as _sanitize_verdict_markers

AttributionStatus = Literal["helped", "hurt", "no_observed_effect", "confounded"]
VALID_ATTRIBUTIONS: frozenset[str] = frozenset(
    {"helped", "hurt", "no_observed_effect", "confounded"}
)
NO_ENTRY_SENTINEL = "NO_ENTRY"

_DOMAIN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_domain(domain: str) -> str:
    cleaned = domain.strip()
    if not cleaned or ".." in cleaned or not _DOMAIN_RE.fullmatch(cleaned):
        raise ValueError(f"非法经验领域标识 domain={domain!r}")
    return cleaned


@dataclass(frozen=True, kw_only=True)
class ExperienceEntry:
    """单条跨代因果反思经验记录（严拒无证据臆造）。"""

    entry_id: str
    domain: str
    checkpoint_id: str
    epoch_id: str
    attribution: AttributionStatus
    summary: str
    evidence_refs: tuple[str, ...] = ()
    metric_deltas: Mapping[str, float] = field(default_factory=dict)
    dimension: str = "DOM"
    created_at: str = field(default_factory=_utc_now_iso)

    def __post_init__(self) -> None:
        _validate_domain(self.domain)
        if self.attribution not in VALID_ATTRIBUTIONS:
            raise ValueError(f"非法归因状态 {self.attribution!r}，仅允许 {sorted(VALID_ATTRIBUTIONS)}")
        if not self.summary.strip():
            raise ValueError("经验 summary 不能为空")
        # 严拒无证据臆造：明确声称 helped / hurt 必须绑定证据引用或量化指标差值
        if self.attribution in ("helped", "hurt") and not self.evidence_refs and not self.metric_deltas:
            raise ValueError(
                f"归因状态 {self.attribution!r} 必须提供 evidence_refs 或 metric_deltas，严禁无证据臆造"
            )

    def to_dict(self) -> dict[str, Any]:
        """导出为 JSON 友好字典结构。"""
        return {
            "kind": "experience",
            "entry_id": self.entry_id,
            "domain": self.domain,
            "checkpoint_id": self.checkpoint_id,
            "epoch_id": self.epoch_id,
            "attribution": self.attribution,
            "dimension": self.dimension,
            "summary": self.summary,
            "evidence_refs": list(self.evidence_refs),
            "metric_deltas": dict(self.metric_deltas),
            "created_at": self.created_at,
        }


@dataclass(frozen=True, kw_only=True)
class HumanReviewEntry:
    """结构化人工审批/驳回批注记录（回流至对应领域经验库）。"""

    checkpoint_id: str
    domain: str
    approved: bool
    note: str
    reviewer: str = "human"
    created_at: str = field(default_factory=_utc_now_iso)

    def __post_init__(self) -> None:
        _validate_domain(self.domain)
        if not self.checkpoint_id.strip():
            raise ValueError("checkpoint_id 不能为空")
        if not self.note.strip():
            raise ValueError("人工批注 note 不能为空")

    def to_dict(self) -> dict[str, Any]:
        """导出为 JSON 友好字典结构。"""
        return {
            "kind": "human_review",
            "checkpoint_id": self.checkpoint_id,
            "domain": self.domain,
            "approved": self.approved,
            "note": self.note,
            "reviewer": self.reviewer,
            "created_at": self.created_at,
        }


class ExperienceLibrary:
    """存放于独立 `persistent/<runtime_key>/library/<domain>/` 的跨代经验库。

    换代重置 `epoch_git/` 时，本目录字节级零丢失；`INDEX.md` 仅输出轻量摘要索引，
    避免随跨代积累无限膨胀挤占上下文预算。
    """

    def __init__(
        self,
        root_dir: str | Path,
        runtime_key: str,
        *,
        sanitize_verdict_markers: bool = True,
        verdict_markers: tuple[str, ...] = DEFAULT_VERDICT_MARKERS,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.runtime_key = validate_runtime_key(runtime_key)
        self.sanitize_verdict_markers = bool(sanitize_verdict_markers)
        self.verdict_markers = tuple(verdict_markers)
        self.library_dir = self.root_dir / "persistent" / self.runtime_key / "library"
        self.library_dir.mkdir(parents=True, exist_ok=True)
        self._ckpt_domain_map: dict[str, str] = {}
        self._load_checkpoint_domain_index()

    def _clean(self, text: str) -> str:
        """按配置清洗裁决标记词，防止经验库与索引在下一轮证据树构建时触发泄密自锁。"""
        if not self.sanitize_verdict_markers or not self.verdict_markers:
            return text
        return _sanitize_verdict_markers(text, self.verdict_markers)

    def _domain_dir(self, domain: str) -> Path:
        safe = _validate_domain(domain)
        target = (self.library_dir / safe).resolve()
        target.relative_to(self.library_dir.resolve())
        target.mkdir(parents=True, exist_ok=True)
        return target

    def _entries_file(self, domain: str) -> Path:
        return self._domain_dir(domain) / "entries.jsonl"

    def _reviews_file(self, domain: str) -> Path:
        return self._domain_dir(domain) / "human_reviews.jsonl"

    def _load_checkpoint_domain_index(self) -> None:
        for domain_dir in sorted(self.library_dir.iterdir()):
            if not domain_dir.is_dir():
                continue
            entries_file = domain_dir / "entries.jsonl"
            if not entries_file.is_file():
                continue
            for line in entries_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                ckpt_id = item.get("checkpoint_id")
                dom = item.get("domain")
                if isinstance(ckpt_id, str) and isinstance(dom, str) and ckpt_id:
                    self._ckpt_domain_map[ckpt_id] = dom

    def _append_jsonl(self, path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(payload), ensure_ascii=False, sort_keys=True) + "\n")

    def record_entry(self, entry: ExperienceEntry) -> Path:
        """写入一条经证据核实的四态因果反思记录，并重建轻量 `INDEX.md`。"""
        path = self._entries_file(entry.domain)
        payload = entry.to_dict()
        payload["summary"] = self._clean(str(payload["summary"]))
        self._append_jsonl(path, payload)
        if entry.checkpoint_id:
            self._ckpt_domain_map[entry.checkpoint_id] = entry.domain
        self.rebuild_index()
        return path

    def record_no_entry(
        self,
        *,
        domain: str,
        checkpoint_id: str,
        epoch_id: str,
        reason: str = "证据不足以归纳可复用经验",
    ) -> str:
        """显式记录 `NO_ENTRY`（拒绝无证据硬编经验），返回哨兵值 `"NO_ENTRY"`。"""
        _validate_domain(domain)
        if checkpoint_id:
            self._ckpt_domain_map[checkpoint_id] = domain
        log_path = self._domain_dir(domain) / "no_entry_log.jsonl"
        self._append_jsonl(
            log_path,
            {
                "kind": NO_ENTRY_SENTINEL,
                "domain": domain,
                "checkpoint_id": checkpoint_id,
                "epoch_id": epoch_id,
                "reason": self._clean(reason.strip() or NO_ENTRY_SENTINEL),
                "created_at": _utc_now_iso(),
            },
        )
        self.rebuild_index()
        return NO_ENTRY_SENTINEL

    def record_human_review(
        self,
        checkpoint_id: str,
        approved: bool,
        note: str,
        *,
        domain: str | None = None,
        reviewer: str = "human",
    ) -> HumanReviewEntry:
        """将人工审批或驳回批注结构化写回对应领域经验库，并动态重建 `INDEX.md`。"""
        target_domain = domain or self._ckpt_domain_map.get(checkpoint_id) or "general"
        review = HumanReviewEntry(
            checkpoint_id=checkpoint_id,
            domain=target_domain,
            approved=bool(approved),
            note=self._clean(note.strip()),
            reviewer=reviewer.strip() or "human",
        )
        self._append_jsonl(self._reviews_file(target_domain), review.to_dict())
        self._ckpt_domain_map[checkpoint_id] = target_domain
        self.rebuild_index()
        return review

    def list_domains(self) -> tuple[str, ...]:
        """列出当前经验库已有的全部领域目录名。"""
        return tuple(
            sorted(p.name for p in self.library_dir.iterdir() if p.is_dir())
        )

    def read_entries(self, domain: str) -> list[dict[str, Any]]:
        """读取指定领域的全部四态因果反思条目。"""
        path = self._entries_file(domain)
        if not path.is_file():
            return []
        items: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(json.loads(line))
        return items

    def read_human_reviews(self, domain: str) -> list[dict[str, Any]]:
        """读取指定领域的全部人工审批/驳回批注条目。"""
        path = self._reviews_file(domain)
        if not path.is_file():
            return []
        items: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(json.loads(line))
        return items

    def read_no_entry_records(self, domain: str) -> list[dict[str, Any]]:
        """读取指定领域的 `NO_ENTRY` 审慎弃写记录。"""
        path = self._domain_dir(domain) / "no_entry_log.jsonl"
        if not path.is_file():
            return []
        items: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(json.loads(line))
        return items

    def rebuild_index(self, *, max_items_per_domain: int = 8) -> Path:
        """动态重建轻量摘要索引 `INDEX.md`（仅含统计与最近短摘要，按需下钻读取正文）。"""
        lines: list[str] = [
            f"# ExperienceLibrary 索引（`{self.runtime_key}`）",
            "",
            "> 本文件仅保存轻量摘要；完整证据与批注位于对应 `<domain>/entries.jsonl` 与 `human_reviews.jsonl`。",
            "",
        ]
        domains = self.list_domains()
        if not domains:
            lines.append("_暂无领域经验记录。_")
        for domain in domains:
            entries = self.read_entries(domain)
            reviews = self.read_human_reviews(domain)
            no_entries = self.read_no_entry_records(domain)
            rejected_count = sum(1 for r in reviews if not r.get("approved"))
            lines.append(
                f"## {domain}（经验 {len(entries)} 条 / 人工批注 {len(reviews)} 条"
                f" / 驳回 {rejected_count} 次 / NO_ENTRY {len(no_entries)} 条）"
            )
            lines.append("")
            for item in entries[-max_items_per_domain:]:
                short_sum = self._clean(str(item.get("summary", ""))).replace("\n", " ")[:100]
                lines.append(
                    f"- [{item.get('attribution')}] `{item.get('checkpoint_id')}` "
                    f"({item.get('epoch_id')}, {item.get('dimension')}): {short_sum}"
                )
            for rev in reviews[-max_items_per_domain:]:
                tag = "APPROVED" if rev.get("approved") else "REJECTED"
                short_note = self._clean(str(rev.get("note", ""))).replace("\n", " ")[:100]
                lines.append(f"- [HUMAN:{tag}] `{rev.get('checkpoint_id')}`: {short_note}")
            lines.append("")

        index_path = self.library_dir / "INDEX.md"
        index_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        return index_path

    def snapshot_files(self) -> dict[str, bytes]:
        """导出 `library/` 目录内全部文件的相对路径与原始字节（供跨代零丢失核验）。"""
        snap: dict[str, bytes] = {}
        for fp in sorted(self.library_dir.rglob("*")):
            if fp.is_file():
                snap[fp.relative_to(self.library_dir).as_posix()] = fp.read_bytes()
        return snap


def make_experience_entry(
    *,
    entry_id: str,
    domain: str,
    checkpoint_id: str,
    epoch_id: str,
    attribution: AttributionStatus,
    summary: str,
    dimension: str = "DOM",
    evidence_refs: Sequence[str] = (),
    metric_deltas: Mapping[str, float] | None = None,
) -> ExperienceEntry:
    """便捷构造函数：构造经证据约束的四态因果经验条目。"""
    return ExperienceEntry(
        entry_id=entry_id,
        domain=domain,
        checkpoint_id=checkpoint_id,
        epoch_id=epoch_id,
        attribution=attribution,
        dimension=dimension,
        summary=summary,
        evidence_refs=tuple(evidence_refs),
        metric_deltas=dict(metric_deltas or {}),
    )


__all__ = [
    "AttributionStatus",
    "ExperienceEntry",
    "ExperienceLibrary",
    "HumanReviewEntry",
    "NO_ENTRY_SENTINEL",
    "VALID_ATTRIBUTIONS",
    "make_experience_entry",
]
