"""提案解析、手术式 Prompt 编辑与共享单轮诊断提案生成器原语。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tidaltolabs.agent_core.checkpoint import HarnessBundle

from tidaltolabs.agent_evolve.engine import EvolveProposal, ProposalDimension

_THINK_TAG_RE = re.compile(r"</?think\b[^>]*>", re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_JSON_TYPED_FENCE_RE = re.compile(r"```json\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


def strip_think_blocks(text: str, *, drop_unclosed: bool = True) -> str:
    """剥离多段、多行大小写不敏感 `<think>...</think>` 思考块及可选未闭合尾部 `<think>...` 块。

    采用线性词法扫描支持嵌套 `<think>` 标签，避免正则回溯风险；
    当 `drop_unclosed=False` 时仅剥离已闭合块并保留末尾未闭合 `<think>` 片段。
    """
    if not text:
        return ""
    parts: list[str] = []
    cursor = 0
    depth = 0
    open_start: int | None = None
    for match in _THINK_TAG_RE.finditer(text):
        token = match.group(0)
        is_closing = token.startswith("</")
        if not is_closing:
            if depth == 0:
                parts.append(text[cursor : match.start()])
                open_start = match.start()
            depth += 1
            cursor = match.end()
        else:
            if depth > 0:
                depth -= 1
                if depth == 0:
                    open_start = None
                    cursor = match.end()
            else:
                # 游离闭合标签保留原文，避免误删正文
                parts.append(text[cursor : match.end()])
                cursor = match.end()
    if depth == 0:
        parts.append(text[cursor:])
    elif not drop_unclosed and open_start is not None:
        parts.append(text[open_start:])
    return "".join(parts).strip()


def _first_think_open_pos(text: str) -> int | None:
    """返回文本中首个非闭合 `<think...>` 标签的起始偏移；不存在则返回 `None`。"""
    for match in _THINK_TAG_RE.finditer(text):
        if not match.group(0).startswith("</"):
            return match.start()
    return None


def _iter_balanced_json_objects_with_pos(text: str) -> list[tuple[int, str]]:
    """扫描文本中所有顶层括号平衡且尊重字符串转义的 `(起始偏移, {...})` 候选片段。"""
    candidates: list[tuple[int, str]] = []
    length = len(text)
    idx = 0
    while idx < length:
        if text[idx] != "{":
            idx += 1
            continue
        start = idx
        depth = 0
        in_string = False
        escaped = False
        pos = idx
        while pos < length:
            ch = text[pos]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidates.append((start, text[start : pos + 1]))
                        idx = pos + 1
                        break
            pos += 1
        else:
            # 未闭合的 '{'，结束扫描
            break
    return candidates


def _extract_json_from_fences(text: str, *, before_pos: int | None = None) -> dict[str, Any] | None:
    """按显式 `json` 围栏优先、通用围栏其次的顺序提取合法 JSON 对象。"""
    fence_candidates: list[str] = []
    for regex in (_JSON_TYPED_FENCE_RE, _JSON_FENCE_RE):
        for match in regex.finditer(text):
            if before_pos is not None and match.start() >= before_pos:
                continue
            body = match.group(1).strip()
            if body and body not in fence_candidates:
                fence_candidates.append(body)
    for block in fence_candidates:
        try:
            parsed = json.loads(block)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
        raise ValueError(f"代码块内 JSON 解析结果必须为对象（dict），实际为 {type(parsed).__name__}")
    return None


def _try_parse_whole_json_dict(text: str) -> dict[str, Any] | None:
    """尝试将整段文本解析为 JSON；非 JSON 返回 `None`，合法非 `dict` 立即抛 `ValueError`。"""
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    if isinstance(parsed, dict):
        return parsed
    raise ValueError(f"JSON 解析结果必须为对象（dict），实际为 {type(parsed).__name__}")


def _extract_balanced_json_dict(text: str, *, before_pos: int | None = None) -> dict[str, Any] | None:
    """从括号平衡片段中提取首个合法 JSON 对象（可选限定起始偏移早于 `before_pos`）。"""
    for start, raw_obj in _iter_balanced_json_objects_with_pos(text):
        if before_pos is not None and start >= before_pos:
            break
        try:
            parsed = json.loads(raw_obj)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def extract_json_object(text: str) -> dict[str, Any]:
    """从模型输出中提取并解析首个合法 JSON 对象（`dict`）。

    采用四段解析顺序防止 JSON 字符串字面量中的 `<think>` 被误删，同时阻止 `<think>` 内草稿泄漏：
    1. 原始整体 JSON 快路径；
    2. 起始位置早于首个 `<think>` 的原始代码围栏；
    3. 仅剥离已闭合 `<think>...</think>` 后的整体 JSON / 受限围栏 / 括号平衡扫描；
    4. 剥离全部（含尾部未闭合）`<think>` 后的经典兜底提取。
    """
    raw_stripped = text.strip() if text else ""
    if not raw_stripped:
        raise ValueError("模型输出为空，无法提取 JSON 对象")

    # Path 1: 原始整体 JSON 快路径（保留字符串内任何 <think> 字面量）
    whole_raw = _try_parse_whole_json_dict(raw_stripped)
    if whole_raw is not None:
        return whole_raw

    # Path 2: 早于首个非闭合 <think> 的原始代码围栏（阻断前置思考块内草稿围栏）
    raw_think_pos = _first_think_open_pos(text)
    fence_raw = _extract_json_from_fences(text, before_pos=raw_think_pos)
    if fence_raw is not None:
        return fence_raw

    # Path 3: 仅剥离已闭合 <think>...</think>，覆盖 JSON 内含 <think> 字面量的场景
    keep_unclosed = strip_think_blocks(text, drop_unclosed=False)
    if keep_unclosed:
        whole_keep = _try_parse_whole_json_dict(keep_unclosed)
        if whole_keep is not None:
            return whole_keep
        unclosed_pos = _first_think_open_pos(keep_unclosed)
        fence_keep = _extract_json_from_fences(keep_unclosed, before_pos=unclosed_pos)
        if fence_keep is not None:
            return fence_keep
        balanced_keep = _extract_balanced_json_dict(keep_unclosed, before_pos=unclosed_pos)
        if balanced_keep is not None:
            return balanced_keep

    # Path 4: 经典尾部未闭合兜底（围栏 -> 整体 JSON -> 括号平衡扫描）
    cleaned = strip_think_blocks(text, drop_unclosed=True)
    if not cleaned:
        raise ValueError("模型输出为空，无法提取 JSON 对象")
    fence_cleaned = _extract_json_from_fences(cleaned)
    if fence_cleaned is not None:
        return fence_cleaned
    whole_cleaned = _try_parse_whole_json_dict(cleaned)
    if whole_cleaned is not None:
        return whole_cleaned
    balanced_cleaned = _extract_balanced_json_dict(cleaned)
    if balanced_cleaned is not None:
        return balanced_cleaned

    raise ValueError("未能从模型输出中提取合法 JSON 对象（dict）")


@dataclass(frozen=True, kw_only=True)
class SurgicalReplaceBlock:
    """单条手术式文本替换指令。"""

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


class SharedDiagnosisProposalGenerator(ABC):
    """支持 `INV` / `DOM` 双维共享单轮诊断的提案生成器抽象基类。

    按 `(str(evidence_dir.resolve()), base_bundle.compute_content_sha256())` 键加 `asyncio.Lock`
    缓存单轮诊断结果，确保并发执行双维提案时仅发起一次诊断，并向子类透传确定性
    `diagnosis_charge_id` 供 `EvolveBudgetGuard.record(..., charge_id=...)` 防双计。
    """

    def __init__(self) -> None:
        self._diagnosis_lock = asyncio.Lock()
        self._diagnosis_cache: dict[tuple[str, str], Any] = {}

    @staticmethod
    def diagnosis_charge_id(*, evidence_dir: Path, base_bundle: HarnessBundle) -> str:
        """为当前证据树与基线 Bundle 组合生成确定性诊断计费幂等键。"""
        ev_digest = hashlib.sha256(str(evidence_dir.resolve()).encode("utf-8")).hexdigest()[:12]
        bundle_sha = base_bundle.compute_content_sha256()[:16]
        return f"diagnosis:{bundle_sha}:{ev_digest}"

    def clear_diagnosis_cache(self) -> None:
        """清空本地缓存的单轮诊断结果。"""
        self._diagnosis_cache.clear()

    async def _get_or_create_diagnosis(self, *, evidence_dir: Path, base_bundle: HarnessBundle) -> Any:
        key = (str(evidence_dir.resolve()), base_bundle.compute_content_sha256())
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
        evidence_dir: Path,
        base_bundle: HarnessBundle,
        charge_id: str,
    ) -> Any:
        """执行单轮共享诊断（建议透传 `charge_id` 至 LLM 客户端以防重复计费）。"""

    @abstractmethod
    async def propose_for_dimension(
        self,
        dimension: ProposalDimension,
        *,
        evidence_dir: Path,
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
        evidence_dir: Path,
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
