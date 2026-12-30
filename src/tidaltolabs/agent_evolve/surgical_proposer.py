"""基于共享单轮诊断的手术式 LLM 提案生成器（兼容 `EvidenceReader | Path`）。"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tidaltolabs.agent_core.checkpoint import HarnessBundle
from tidaltolabs.agent_eval import DEFAULT_VERDICT_MARKERS, sanitize_verdict_markers
from tidaltolabs.agent_llm import TokenUsage

from tidaltolabs.agent_evolve.engine import EvolveProposal, ProposalDimension
from tidaltolabs.agent_evolve.evidence import EvidenceReader, as_evidence_reader
from tidaltolabs.agent_evolve.llm_router import EvolveLlmRouter
from tidaltolabs.agent_evolve.proposal_helpers import (
    SharedDiagnosisProposalGenerator,
    apply_surgical_prompt_edits,
    extract_json_object,
)

_DEFAULT_TRIGGER_KEYWORDS: tuple[str, ...] = (
    "当",
    "如果",
    "若",
    "仅在",
    "触发",
    "遇到",
    "when ",
    "if ",
    "only when",
    "trigger",
)


def _has_trigger_clause(rule_text: str, keywords: Sequence[str]) -> bool:
    low = rule_text.strip().lower()
    return any(kw.lower() in low for kw in keywords)


class LlmSurgicalProposalGenerator(SharedDiagnosisProposalGenerator):
    """结合 `EvolveLlmRouter` 的手术式双维（`INV` / `DOM`）提案生成器。

    特性：
    - 兼容纯内存 `EvidenceReader` 与本地目录 `Path`；
    - 通过父类共享单轮 `diagnose(..., charge_id=...)` 避免双维并发重复计费；
    - 解析 JSON 中的 `replace_blocks`（`search`/`replace`）与 `append_rules`；
    - 支持 `skill_trigger_required` 过滤无触发条件的泛化规则；
    - 支持 `always_on_max_chars` 保护常驻 Prompt 字符预算；
    - 自动对 `rationale` 执行 `sanitize_verdict_markers`。
    """

    def __init__(
        self,
        llm_router: EvolveLlmRouter,
        *,
        target_prompt_key: str = "system_0",
        always_on_keys: Sequence[str] = ("system_0",),
        always_on_max_chars: int = 8000,
        skill_trigger_required: bool = True,
        skill_prompt_prefixes: tuple[str, ...] = ("skill:", "skills/"),
        trigger_keywords: Sequence[str] = _DEFAULT_TRIGGER_KEYWORDS,
        domain: str = "general",
        verdict_markers: Sequence[str] = DEFAULT_VERDICT_MARKERS,
        max_evidence_chars: int = 12_000,
    ) -> None:
        super().__init__()
        if always_on_max_chars < 1:
            raise ValueError("always_on_max_chars 必须 >= 1")
        self.llm_router = llm_router
        self.target_prompt_key = target_prompt_key
        self.always_on_keys = tuple(always_on_keys)
        self.always_on_max_chars = always_on_max_chars
        self.skill_trigger_required = bool(skill_trigger_required)
        self.skill_prompt_prefixes = tuple(skill_prompt_prefixes)
        self.trigger_keywords = tuple(trigger_keywords)
        self.domain = domain
        self.verdict_markers = tuple(verdict_markers)
        self.max_evidence_chars = max_evidence_chars

    def _summarize_evidence(self, reader: EvidenceReader) -> str:
        parts: list[str] = []
        used = 0
        for rel_path in reader.list_paths():
            try:
                content = reader.read_text(rel_path)
            except (FileNotFoundError, OSError, ValueError):
                continue
            chunk = f"### {rel_path}\n{content}\n"
            remaining = self.max_evidence_chars - used
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                parts.append(chunk[:remaining])
                break
            parts.append(chunk)
            used += len(chunk)
        return "\n".join(parts)

    async def diagnose(
        self,
        *,
        evidence_dir: EvidenceReader | Path,
        base_bundle: HarnessBundle,
        charge_id: str,
    ) -> dict[str, Any]:
        """执行单轮共享根因诊断并透传确定性 `charge_id` 防双计。"""
        reader = as_evidence_reader(evidence_dir)
        evidence_text = self._summarize_evidence(reader)
        messages = [
            {
                "role": "system",
                "content": (
                    "你是离线 Agent 系统根因诊断专家。"
                    '请基于给定脱敏证据输出 JSON 对象：{"root_causes": [...], "inv_focus": "...", "dom_focus": "..."}。'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"当前基线 prompt 键：{sorted(base_bundle.system_prompts)}\n\n"
                    f"脱敏证据：\n{evidence_text}"
                ),
            },
        ]
        res = await self.llm_router.complete(
            "diagnoser",
            messages,
            extra_body={"response_format": {"type": "json_object"}},
            charge_id=charge_id,
        )
        try:
            parsed = extract_json_object(res.content)
        except ValueError:
            parsed = {"raw_diagnosis": res.content[:500]}
        parsed["_usage"] = res.usage
        parsed["_cost_usd"] = res.cost_usd
        return parsed

    def _is_skill_target(self, key: str) -> bool:
        return any(key.startswith(prefix) for prefix in self.skill_prompt_prefixes)

    def _filter_append_rules(
        self,
        target_key: str,
        raw_rules: Sequence[Any],
        *,
        require_trigger_flag: bool,
    ) -> tuple[list[str], int]:
        enforce_trigger = self.skill_trigger_required and (
            require_trigger_flag or self._is_skill_target(target_key)
        )
        kept: list[str] = []
        filtered = 0
        for item in raw_rules:
            if not isinstance(item, str):
                continue
            cleaned = item.strip()
            if not cleaned:
                continue
            if enforce_trigger and not _has_trigger_clause(cleaned, self.trigger_keywords):
                filtered += 1
                continue
            kept.append(cleaned)
        return kept, filtered

    def _apply_with_char_guard(
        self,
        base_prompts: Mapping[str, str],
        *,
        target_key: str,
        replace_blocks: Sequence[Mapping[str, Any]],
        append_rules: Sequence[str],
    ) -> tuple[dict[str, str], bool, bool]:
        """应用手术式编辑并保护 `always_on_max_chars` 常驻预算上限。"""
        base_text = base_prompts.get(target_key, "")
        other_always_chars = sum(
            len(base_prompts.get(k, "")) for k in self.always_on_keys if k != target_key
        )
        is_always_on = target_key in self.always_on_keys

        # 先尝试完整替换，若突破上限则回退保留原文本
        step_replace = apply_surgical_prompt_edits(base_text, replace_blocks=replace_blocks, append_rules=())
        cur_text = step_replace.content
        truncated_by_budget = False
        if is_always_on and (other_always_chars + len(cur_text) > self.always_on_max_chars):
            cur_text = base_text
            truncated_by_budget = True

        # 逐条追加规则，严守常驻字符预算不越界
        for rule in append_rules:
            candidate = apply_surgical_prompt_edits(cur_text, append_rules=(rule,)).content
            if is_always_on and (other_always_chars + len(candidate) > self.always_on_max_chars):
                truncated_by_budget = True
                continue
            cur_text = candidate

        updated_prompts = dict(base_prompts)
        updated_prompts[target_key] = cur_text
        changed = cur_text != base_text
        return updated_prompts, changed, truncated_by_budget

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
        """基于共享诊断生成 `INV` 或 `DOM` 手术式提案。"""
        _ = as_evidence_reader(evidence_dir)
        diag_summary = {
            k: v for k, v in (diagnosis.items() if isinstance(diagnosis, Mapping) else ()) if not k.startswith("_")
        }
        feedback_text = "\n".join(f"- {msg}" for msg in validation_feedback) if validation_feedback else "无"
        messages = [
            {
                "role": "system",
                "content": (
                    f"你是 Harness² 演进专家，当前负责 `{dimension}` 维度手术式改进。"
                    "请仅输出 JSON 对象，字段包括：proposal_id, target_key, rationale, claims_edit, "
                    "replace_blocks（[{search, replace}]）, append_rules（[str]）, is_skill_rule（bool）。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"诊断摘要：{json.dumps(diag_summary, ensure_ascii=False)}\n"
                    f"目标 prompt 键：{self.target_prompt_key}\n"
                    f"当前文本：\n{base_bundle.system_prompts.get(self.target_prompt_key, '')}\n"
                    f"上轮校验反馈：\n{feedback_text}"
                ),
            },
        ]
        bundle_sha = base_bundle.compute_content_sha256()[:12]
        res = await self.llm_router.complete(
            "proposer",
            messages,
            extra_body={"response_format": {"type": "json_object"}},
            charge_id=f"propose:{dimension}:{bundle_sha}:a{attempt}",
        )
        parsed = extract_json_object(res.content)
        target_key = str(parsed.get("target_key") or self.target_prompt_key).strip() or self.target_prompt_key
        raw_replaces = parsed.get("replace_blocks") or ()
        replace_blocks = [item for item in raw_replaces if isinstance(item, Mapping)]
        raw_rules = parsed.get("append_rules") or ()
        require_trigger_flag = bool(parsed.get("is_skill_rule", False))
        filtered_rules, filtered_count = self._filter_append_rules(
            target_key,
            raw_rules if isinstance(raw_rules, Sequence) and not isinstance(raw_rules, (str, bytes)) else (),
            require_trigger_flag=require_trigger_flag,
        )
        updated_prompts, _changed, budget_capped = self._apply_with_char_guard(
            base_bundle.system_prompts,
            target_key=target_key,
            replace_blocks=replace_blocks,
            append_rules=filtered_rules,
        )

        raw_rationale = str(parsed.get("rationale") or f"{dimension} 手术式提案").strip()
        notes: list[str] = []
        if filtered_count > 0:
            notes.append(f"已过滤 {filtered_count} 条缺失触发条件的规则")
        if budget_capped:
            notes.append(f"已触发 always_on_max_chars={self.always_on_max_chars} 预算保护")
        if notes:
            raw_rationale = f"{raw_rationale}（{'；'.join(notes)}）"
        safe_rationale = sanitize_verdict_markers(raw_rationale, markers=self.verdict_markers)

        proposal_id = str(parsed.get("proposal_id") or f"{dimension.lower()}-surg-a{attempt}").strip()
        new_bundle = HarnessBundle(
            system_prompts=updated_prompts,
            guardrails=base_bundle.guardrails,
            surface_paths=base_bundle.surface_paths,
            tool_refs=base_bundle.tool_refs,
        )
        usage = res.usage if isinstance(res.usage, TokenUsage) else TokenUsage()
        return EvolveProposal(
            proposal_id=proposal_id,
            dimension=dimension,
            bundle=new_bundle,
            rationale=safe_rationale,
            domain=str(parsed.get("domain") or self.domain),
            patch_content=parsed.get("patch_content") if isinstance(parsed.get("patch_content"), str) else None,
            usage=usage,
            cost_usd=res.cost_usd,
            claims_edit=bool(parsed.get("claims_edit", True)),
        )


__all__ = ["LlmSurgicalProposalGenerator"]
