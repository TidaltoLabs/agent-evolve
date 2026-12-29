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


def strip_think_blocks(text: str) -> str:
    """剥离多段、多行大小写不敏感 `<think>...</think>` 思考块及未闭合尾部 `<think>...` 块。

    采用线性词法扫描支持嵌套 `<think>` 标签，避免正则回溯风险。
    """
    if not text:
        return ""
    parts: list[str] = []
    cursor = 0
    depth = 0
    for match in _THINK_TAG_RE.finditer(text):
        token = match.group(0)
        is_closing = token.startswith("</")
        if not is_closing:
            if depth == 0:
                parts.append(text[cursor : match.start()])
            depth += 1
            cursor = match.end()
        else:
            if depth > 0:
                depth -= 1
                if depth == 0:
                    cursor = match.end()
            else:
                # 游离闭合标签保留原文，避免误删正文
                parts.append(text[cursor : match.end()])
                cursor = match.end()
    if depth == 0:
        parts.append(text[cursor:])
    return "".join(parts).strip()


def _iter_balanced_json_objects(text: str) -> list[str]:
    """扫描文本中所有顶层括号平衡且尊重字符串转义的 `{...}` 候选片段。"""
    candidates: list[str] = []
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
                        candidates.append(text[start : pos + 1])
                        idx = pos + 1
                        break
            pos += 1
        else:
            # 未闭合的 '{'，结束扫描
            break
    return candidates


def extract_json_object(text: str) -> dict[str, Any]:
    """从模型输出中提取并解析首个合法 JSON 对象（`dict`）。

    自动剥离 `<think>` 块，优先识别 ```` ```json ```` / ```` ``` ```` 代码围栏，
    否则扫描首个括号平衡的 `{...}` 对象；若解析结果非 `dict` 或未找到合法对象则抛 `ValueError`。
    """
    cleaned = strip_think_blocks(text)
    if not cleaned:
        raise ValueError("模型输出为空，无法提取 JSON 对象")

    # 1. 优先尝试显式 json 围栏，再尝试通用代码块围栏
    fence_candidates: list[str] = [m.group(1).strip() for m in _JSON_TYPED_FENCE_RE.finditer(cleaned)]
    for match in _JSON_FENCE_RE.finditer(cleaned):
        body = match.group(1).strip()
        if body not in fence_candidates:
            fence_candidates.append(body)

    for block in fence_candidates:
        if not block:
            continue
        try:
            parsed = json.loads(block)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
        raise ValueError(f"代码块内 JSON 解析结果必须为对象（dict），实际为 {type(parsed).__name__}")

    # 2. 若整体文本本身即为合法 JSON，严格要求其类型为 dict（如 JSON 数组应直接拒收）
    try:
        whole_parsed = json.loads(cleaned)
    except ValueError:
        whole_parsed = None
    else:
        if isinstance(whole_parsed, dict):
            return whole_parsed
        raise ValueError(f"JSON 解析结果必须为对象（dict），实际为 {type(whole_parsed).__name__}")

    # 3. 退回扫描首个可解析的括号平衡 `{...}` 片段
    for raw_obj in _iter_balanced_json_objects(cleaned):
        try:
            parsed = json.loads(raw_obj)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed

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
