"""提案解析、手术式 Prompt 编辑与共享单轮诊断提案生成器原语。"""

from __future__ import annotations

import asyncio
import hashlib
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tidaltolabs.agent_core.checkpoint import HarnessBundle

from tidaltolabs.agent_evolve._json_scan_helpers import (
    _find_think_tag,
    _scan_json_dict,
    _try_parse_whole_json_dict,
)
from tidaltolabs.agent_evolve.engine import EvolveProposal, ProposalDimension
from tidaltolabs.agent_evolve.evidence import EvidenceReader


def strip_think_blocks(text: str, *, drop_unclosed: bool = True) -> str:
    """剥离多段、多行大小写不敏感 `<think>...</think>` 思考块及可选未闭合尾部 `<think>...` 块。

    采用无回溯线性词法扫描支持嵌套 `<think>` 标签与 `<think/>` 自闭合标签透传；
    当 `drop_unclosed=False` 时仅剥离已闭合块并保留末尾未闭合 `<think>` 片段。
    """
    if not text:
        return ""
    parts: list[str] = []
    scan_pos = 0
    cursor = 0
    depth = 0
    open_start: int | None = None
    while True:
        tag = _find_think_tag(text, scan_pos)
        if tag is None:
            break
        tag_start, tag_end, is_closing, is_self_closing = tag
        if is_self_closing:
            if depth == 0:
                parts.append(text[cursor:tag_start])
                cursor = tag_end
            scan_pos = tag_end
            continue
        if not is_closing:
            if depth == 0:
                parts.append(text[cursor:tag_start])
                open_start = tag_start
            depth += 1
            cursor = tag_end
        elif depth > 0:
            depth -= 1
            if depth == 0:
                open_start = None
                cursor = tag_end
        else:
            # 游离闭合标签保留原文，避免误删正文
            parts.append(text[cursor:tag_end])
            cursor = tag_end
        scan_pos = tag_end
    if depth == 0:
        parts.append(text[cursor:])
    elif not drop_unclosed and open_start is not None:
        parts.append(text[open_start:])
    return "".join(parts).strip()


def extract_json_object(text: str) -> dict[str, Any]:
    """从模型输出中提取并解析首个合法 JSON 对象（`dict`）。

    采用两段线性扫描策略兼顾零草稿泄漏与 JSON 字符串字面量完整性：
    1. 原始整体 JSON 快路径；
    2. 统一线性扫描器（感知 `<think>` 嵌套/未闭合、代码围栏与 RFC 8259 局部语法）。
    """
    raw_stripped = text.strip() if text else ""
    if not raw_stripped:
        raise ValueError("模型输出为空，无法提取 JSON 对象")

    # Path 1: 原始整体 JSON 快路径（保留字符串内任何 <think> 或 ``` 字面量）
    whole_raw = _try_parse_whole_json_dict(raw_stripped)
    if whole_raw is not None:
        return whole_raw

    # Path 2: 统一线性扫描器，跳过已闭合 <think>、遇未闭合 <think> 立即终止且绝不篡改 JSON 字符串
    outside_parts: list[str] = []
    found, unclosed, _ = _scan_json_dict(text, collect_outside=outside_parts)
    if found is not None:
        return found
    if not unclosed:
        outside = "".join(outside_parts).strip()
        if outside and outside != raw_stripped:
            _try_parse_whole_json_dict(outside)

    raise ValueError("未能从模型输出中提取合法 JSON 对象（dict）")


@dataclass(frozen=True, kw_only=True)
class SurgicalReplaceBlock:
    """构造手术式替换指令。"""

    search: str
    replace: str
    label: str = ""
    replace_all: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.search, str) or not self.search:
            raise ValueError("SurgicalReplaceBlock.search 必须为非空字符串")
        if not isinstance(self.replace, str):
            raise ValueError("SurgicalReplaceBlock.replace 必须为字符串")


@dataclass(frozen=True, kw_only=True)
class SurgicalEditResult:
    """手术式 Prompt 编辑结果摘要。"""

    content: str
    applied_count: int
    appended_count: int
    unmatched_blocks: tuple[str, ...]
    changed: bool


def _coerce_replace_block(item: SurgicalReplaceBlock | Mapping[str, Any]) -> SurgicalReplaceBlock:
    if isinstance(item, SurgicalReplaceBlock):
        return item
    if not isinstance(item, Mapping):
        raise TypeError(f"replace_blocks 元素必须为 SurgicalReplaceBlock 或 Mapping，实际为 {type(item).__name__}")
    raw_search = item.get("search")
    raw_replace = item.get("replace")
    if not isinstance(raw_search, str) or not raw_search:
        raise ValueError("replace_blocks 项缺少非空字符串字段 'search'")
    if not isinstance(raw_replace, str):
        raise ValueError("replace_blocks 项缺少字符串字段 'replace'")
    raw_label = item.get("label", "")
    raw_replace_all = item.get("replace_all", False)
    if not isinstance(raw_replace_all, bool):
        raise ValueError("replace_blocks 项字段 'replace_all' 必须为布尔值")
    return SurgicalReplaceBlock(
        search=raw_search,
        replace=raw_replace,
        label=str(raw_label) if raw_label else "",
        replace_all=raw_replace_all,
    )


def apply_surgical_prompt_edits(
    base_prompt: str,
    *,
    replace_blocks: Sequence[SurgicalReplaceBlock | Mapping[str, Any]] = (),
    append_rules: Sequence[str] = (),
) -> SurgicalEditResult:
    """按顺序执行手术式 Prompt 替换与去重规则追加。

    - 未命中的替换块仅记录至 `unmatched_blocks`，绝不抛错或毁损原 Prompt；
    - `append_rules` 仅追加尚未存在于当前 Prompt 中的非空规则文本；
    - 返回结果包含精确的 `changed` 布尔标志，便于配合零产出 `UNSAFE` 检查。
    """
    current = base_prompt
    applied_count = 0
    unmatched: list[str] = []

    for raw_block in replace_blocks:
        block = _coerce_replace_block(raw_block)
        if block.search not in current:
            unmatched.append(block.label or block.search[:80])
            continue
        if block.replace_all:
            current = current.replace(block.search, block.replace)
        else:
            current = current.replace(block.search, block.replace, 1)
        applied_count += 1

    appended_count = 0
    for raw_rule in append_rules:
        if not isinstance(raw_rule, str):
            continue
        rule = raw_rule.strip()
        if not rule or rule in current:
            continue
        if current and not current.endswith("\n"):
            current += "\n"
        current += rule
        appended_count += 1

    return SurgicalEditResult(
        content=current,
        applied_count=applied_count,
        appended_count=appended_count,
        unmatched_blocks=tuple(unmatched),
        changed=(current != base_prompt),
    )


def _evidence_identity_key(evidence: EvidenceReader | Path) -> str:
    """为 `EvidenceReader | Path` 生成稳定缓存键（纯内存快照使用内容摘要）。"""
    if isinstance(evidence, Path):
        return str(evidence.resolve())
    backing_dir = evidence.as_dir()
    if backing_dir is not None:
        return str(backing_dir.resolve())
    return f"mem:{evidence.content_sha256()}"


class SharedDiagnosisProposalGenerator(ABC):
    """支持 `INV` / `DOM` 双维共享单轮诊断的提案生成器抽象基类（兼容 `EvidenceReader | Path`）。

    按 `(evidence_identity, base_bundle.compute_content_sha256())` 键加 `asyncio.Lock`
    缓存单轮诊断结果，确保并发执行双维提案时仅发起一次诊断，并向子类透传确定性
    `diagnosis_charge_id` 供 `EvolveBudgetGuard.record(..., charge_id=...)` 防双计。
    """

    def __init__(self) -> None:
        self._diagnosis_lock = asyncio.Lock()
        self._diagnosis_cache: dict[tuple[str, str], Any] = {}

    @staticmethod
    def diagnosis_charge_id(*, evidence_dir: EvidenceReader | Path, base_bundle: HarnessBundle) -> str:
        """为当前证据树/快照与基线 Bundle 组合生成确定性诊断计费幂等键。"""
        ev_digest = hashlib.sha256(_evidence_identity_key(evidence_dir).encode("utf-8")).hexdigest()[:12]
        bundle_sha = base_bundle.compute_content_sha256()[:16]
        return f"diagnosis:{bundle_sha}:{ev_digest}"

    def clear_diagnosis_cache(self) -> None:
        """清空本地缓存的单轮诊断结果。"""
        self._diagnosis_cache.clear()

    async def _get_or_create_diagnosis(
        self,
        *,
        evidence_dir: EvidenceReader | Path,
        base_bundle: HarnessBundle,
    ) -> Any:
        key = (_evidence_identity_key(evidence_dir), base_bundle.compute_content_sha256())
        if key in self._diagnosis_cache:
            return self._diagnosis_cache[key]
        async with self._diagnosis_lock:
            if key in self._diagnosis_cache:
                return self._diagnosis_cache[key]
            charge_id = self.diagnosis_charge_id(evidence_dir=evidence_dir, base_bundle=base_bundle)
            diagnosis = await self.diagnose(
                evidence_dir=evidence_dir,
                base_bundle=base_bundle,
                charge_id=charge_id,
            )
            self._diagnosis_cache[key] = diagnosis
            return diagnosis

    @abstractmethod
    async def diagnose(
        self,
        *,
        evidence_dir: EvidenceReader | Path,
        base_bundle: HarnessBundle,
        charge_id: str,
    ) -> Any:
        """执行单轮共享诊断（建议透传 `charge_id` 至 LLM 客户端以防重复计费）。"""

    @abstractmethod
    async def propose_for_dimension(
        self,
        dimension: ProposalDimension,
        *,
        evidence_dir: EvidenceReader | Path,
        base_bundle: HarnessBundle,
        diagnosis: Any,
        validation_feedback: tuple[str, ...] = (),
        attempt: int = 0,
    ) -> EvolveProposal | None:
        """基于共享诊断结果为指定维度（`INV` / `DOM`）生成演进提案。"""

    async def generate(
        self,
        dimension: ProposalDimension,
        *,
        evidence_dir: EvidenceReader | Path,
        base_bundle: HarnessBundle,
        validation_feedback: tuple[str, ...] = (),
        attempt: int = 0,
    ) -> EvolveProposal | None:
        """满足 `ProposalGenerator` 协议：共享单次诊断并分发至单维提案生成。"""
        diagnosis = await self._get_or_create_diagnosis(evidence_dir=evidence_dir, base_bundle=base_bundle)
        return await self.propose_for_dimension(
            dimension,
            evidence_dir=evidence_dir,
            base_bundle=base_bundle,
            diagnosis=diagnosis,
            validation_feedback=validation_feedback,
            attempt=attempt,
        )


__all__ = [
    "SharedDiagnosisProposalGenerator",
    "SurgicalEditResult",
    "SurgicalReplaceBlock",
    "apply_surgical_prompt_edits",
    "extract_json_object",
    "strip_think_blocks",
]
