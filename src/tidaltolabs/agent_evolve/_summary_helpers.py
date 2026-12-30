"""演进评估摘要、候选代表选取、Token 细项与清洗版失败明细渲染辅助纯函数。"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from tidaltolabs.agent_eval import DEFAULT_VERDICT_MARKERS, sanitize_verdict_markers
from tidaltolabs.agent_llm import BudgetSnapshot

if TYPE_CHECKING:
    from tidaltolabs.agent_core import SurfaceSpec
    from tidaltolabs.agent_core.checkpoint import HarnessBundle, ToolRecordReplayInterceptor

    from tidaltolabs.agent_evolve.engine import EvolveResult, ProposalOutcome
    from tidaltolabs.agent_evolve.target import ProbeResult, ThreeSetEvaluation


def compute_always_on_prompt_chars(
    bundle: HarnessBundle,
    surface_spec: SurfaceSpec | None = None,
) -> int:
    """计算常驻提示词字符数（优先累加 `always_on_keys`，未配置时回落全量 `system_prompts`）。"""
    prompts = bundle.system_prompts
    if surface_spec is not None and surface_spec.always_on_keys:
        return sum(len(prompts.get(key, "")) for key in dict.fromkeys(surface_spec.always_on_keys))
    return sum(len(text) for text in prompts.values())

_REPLAY_INT_KEYS: frozenset[str] = frozenset(
    {
        "hits",
        "misses",
        "real_handler_calls",
        "fixture_entries",
        "recorded_calls",
        "skipped_calls",
        "total_calls",
    }
)
_REPLAY_FLOAT_KEYS: frozenset[str] = frozenset({"hit_rate"})
_REPLAY_BOOL_KEYS: frozenset[str] = frozenset({"offline_only"})
_REPLAY_STR_KEYS: frozenset[str] = frozenset({"on_miss", "fixture_sha256"})
_REPLAY_STR_LIST_KEYS: frozenset[str] = frozenset({"missed_tools", "unique_tools"})
_VALID_REPLAY_ON_MISS: frozenset[str] = frozenset({"fail_closed", "shadow_stub", "passthrough"})
_REPLAY_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_VERDICT_PLACEHOLDER = "[verdict_term]"
_REPLAY_MAX_STR_LEN = 128
_REPLAY_MAX_LIST_ITEMS = 50


def _sanitize_replay_str(raw: str, *, markers: Sequence[str]) -> str:
    """清洗回放统计字符串并安全截断，避免劈断 `[verdict_term]` 占位符。"""
    sanitized = sanitize_verdict_markers(raw, markers=markers)
    if len(sanitized) <= _REPLAY_MAX_STR_LEN:
        return sanitized
    cut = _REPLAY_MAX_STR_LEN
    marker_len = len(_VERDICT_PLACEHOLDER)
    search_start = max(0, cut - marker_len + 1)
    idx = sanitized.find(_VERDICT_PLACEHOLDER, search_start, cut + marker_len - 1)
    if idx != -1 and idx < cut < idx + marker_len:
        cut = idx
    return sanitized[:cut]


def attach_replay_stats_if_missing(
    probe: ProbeResult,
    replay_interceptor: ToolRecordReplayInterceptor | None,
    *,
    fixture_entries: int | None = None,
) -> ProbeResult:
    """当 `probe.replay_stats` 缺失且挂载了录播回放拦截器时自动回填 `stats_dict()`。"""
    if probe.replay_stats is not None or replay_interceptor is None:
        return probe
    raw_stats: dict[str, Any] = dict(replay_interceptor.stats_dict())
    if fixture_entries is not None:
        raw_stats["fixture_entries"] = fixture_entries
    return replace(probe, replay_stats=raw_stats)


def sanitize_replay_stats(
    raw_stats: Mapping[str, Any],
    *,
    markers: Sequence[str] = DEFAULT_VERDICT_MARKERS,
) -> dict[str, Any]:
    """按严格白名单清洗离线录播回放统计字典，严防工具参数或返回值原文泄漏。"""
    if not isinstance(raw_stats, Mapping):
        return {}
    cleaned: dict[str, Any] = {}
    for raw_key, val in raw_stats.items():
        if not isinstance(raw_key, str):
            continue
        if raw_key in _REPLAY_INT_KEYS:
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                cleaned[raw_key] = val
        elif raw_key in _REPLAY_FLOAT_KEYS:
            try:
                if isinstance(val, int) and not isinstance(val, bool):
                    if val in (0, 1):
                        cleaned[raw_key] = float(val)
                elif isinstance(val, float) and math.isfinite(val) and 0.0 <= val <= 1.0:
                    cleaned[raw_key] = val
            except OverflowError:
                continue
        elif raw_key in _REPLAY_BOOL_KEYS:
            if isinstance(val, bool):
                cleaned[raw_key] = val
        elif raw_key in _REPLAY_STR_KEYS:
            if isinstance(val, str):
                if raw_key == "on_miss":
                    if val in _VALID_REPLAY_ON_MISS:
                        cleaned[raw_key] = val
                elif _REPLAY_SHA256_RE.fullmatch(val):
                    cleaned[raw_key] = val.lower()
        elif raw_key in _REPLAY_STR_LIST_KEYS:
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
                safe_items: list[str] = []
                for item in val:
                    if not isinstance(item, str) or not item.strip():
                        continue
                    safe_item = _sanitize_replay_str(item, markers=markers)
                    if safe_item:
                        safe_items.append(safe_item)
                        if len(safe_items) >= _REPLAY_MAX_LIST_ITEMS:
                            break
                cleaned[raw_key] = safe_items
    return cleaned


def build_token_breakdown(snapshot: BudgetSnapshot) -> dict[str, int]:
    """从 `BudgetSnapshot` 提取四项标准 Token 细项字典。"""
    return {
        "prompt_tokens": int(snapshot.prompt_tokens),
        "completion_tokens": int(snapshot.completion_tokens),
        "cached_tokens": int(snapshot.cached_tokens),
        "reasoning_tokens": int(snapshot.reasoning_tokens),
    }


def _sanitize_note_value(value: Any, markers: Sequence[str]) -> Any:
    """递归清洗样本备注中的字符串值（保留字典结构键）。"""
    if isinstance(value, str):
        return sanitize_verdict_markers(value, markers=markers)
    if isinstance(value, list):
        return [_sanitize_note_value(item, markers) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_note_value(item, markers) for item in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_note_value(v, markers) for k, v in value.items()}
    return value


def _sanitize_three_set_dict(eval_dict: dict[str, Any], markers: Sequence[str]) -> dict[str, Any]:
    """清洗三集评估字典中的动态文本与分类键（保留 `pass_rate` 等标准 Schema 键）。"""
    out = dict(eval_dict)
    for set_key in ("diag", "regression", "holdout"):
        raw_set = out.get(set_key)
        if not isinstance(raw_set, dict):
            continue
        cleaned_set = dict(raw_set)
        if isinstance(cleaned_set.get("name"), str):
            cleaned_set["name"] = sanitize_verdict_markers(cleaned_set["name"], markers=markers)
        raw_fb = cleaned_set.get("failure_breakdown")
        if isinstance(raw_fb, dict):
            cleaned_fb: dict[str, int] = {}
            for k, v in raw_fb.items():
                safe_k = sanitize_verdict_markers(str(k), markers=markers)
                # 键名清洗后可能碰撞合并，按累加保留完整失败计数
                cleaned_fb[safe_k] = cleaned_fb.get(safe_k, 0) + v
            cleaned_set["failure_breakdown"] = cleaned_fb
        raw_notes = cleaned_set.get("sample_notes")
        if isinstance(raw_notes, list):
            cleaned_set["sample_notes"] = [_sanitize_note_value(note, markers) for note in raw_notes]
        out[set_key] = cleaned_set
    return out


def _sanitize_verdict_dict(verdict_dict: dict[str, Any], markers: Sequence[str]) -> dict[str, Any]:
    """清洗门禁裁决字典中的 `reasons` 文本列表。"""
    out = dict(verdict_dict)
    raw_reasons = out.get("reasons")
    if isinstance(raw_reasons, list):
        out["reasons"] = [sanitize_verdict_markers(str(r), markers=markers) for r in raw_reasons]
    return out


def summarize_proposal_outcome(
    outcome: ProposalOutcome,
    *,
    markers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """精简单条 `INV` / `DOM` 提案结果，供 `eval_summary` 与 `eval_report.json` 持久化展示。"""
    validation_errors = (
        [sanitize_verdict_markers(e, markers=markers) for e in outcome.validation_errors]
        if markers
        else list(outcome.validation_errors)
    )
    gate_dict = outcome.gate_verdict.to_dict() if outcome.gate_verdict is not None else None
    if gate_dict is not None and markers:
        gate_dict = _sanitize_verdict_dict(gate_dict, markers)
    eval_dict = outcome.evaluation.to_dict() if outcome.evaluation is not None else None
    if eval_dict is not None and markers:
        eval_dict = _sanitize_three_set_dict(eval_dict, markers)
    summary: dict[str, Any] = {
        "proposal_id": outcome.proposal_id,
        "dimension": outcome.dimension,
        "status": outcome.status,
        "retried_validation": outcome.retried_validation,
        "validation_errors": validation_errors,
        "shadow_interceptions": len(outcome.shadow_records),
        "gate_verdict": gate_dict,
        "eval": eval_dict,
    }
    if outcome.probe is not None and outcome.probe.replay_stats:
        eff_markers = markers if markers is not None else DEFAULT_VERDICT_MARKERS
        safe_replay = sanitize_replay_stats(outcome.probe.replay_stats, markers=eff_markers)
        if safe_replay:
            summary["replay_stats"] = safe_replay
    return summary


def _rank_optional_score(value: float | None) -> tuple[int, float]:
    """将可空得分/差值映射为严格全序键（真实数值恒优于 `None`，绝不将 `None` 伪装为 `0.0`）。"""
    return (1, value) if value is not None else (0, -1.0)


def pick_best_candidate_eval(outcomes: Sequence[ProposalOutcome]) -> ThreeSetEvaluation | None:
    """按 `(holdout, diag, regression)` 通过率从已产出评估的提案中选取代表候选；无则返回 `None`。"""
    candidates = [o.evaluation for o in outcomes if o.evaluation is not None]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda ev: (
            _rank_optional_score(ev.holdout.pass_rate),
            _rank_optional_score(ev.diag.pass_rate),
            _rank_optional_score(ev.regression.pass_rate),
        ),
    )


def _select_representative_verdict(result: EvolveResult) -> tuple[Any | None, bool | None]:
    """从终态 `EvolveResult` 解析代表性 `gate_verdict` 与 `overfit_suspected` 标志。"""
    winner_outcome = next(
        (o for o in result.outcomes if o.proposal_id == result.selected_proposal_id),
        None,
    )
    if winner_outcome is not None and winner_outcome.gate_verdict is not None:
        return winner_outcome.gate_verdict, bool(winner_outcome.gate_verdict.overfit_suspected)

    gated_verdicts = [o.gate_verdict for o in result.outcomes if o.gate_verdict is not None]
    if not gated_verdicts:
        return None, None
    overfit_verdicts = [v for v in gated_verdicts if v.overfit_suspected]
    rep_pool = overfit_verdicts if overfit_verdicts else gated_verdicts
    rep_verdict = max(
        rep_pool,
        key=lambda v: (
            _rank_optional_score(v.deltas.get("holdout")),
            _rank_optional_score(v.deltas.get("diag")),
        ),
    )
    return rep_verdict, bool(overfit_verdicts)


def resolve_overfit_suspected(result: EvolveResult) -> bool | None:
    """返回终态演进结果对应的过拟合嫌疑标志（无门禁结论时返回 `None`）。"""
    _, overfit_suspected = _select_representative_verdict(result)
    return overfit_suspected


def build_unified_eval_summary(
    result: EvolveResult,
    *,
    include_token_breakdown: bool = True,
    prompt_chars: int | None = None,
    surface_spec: SurfaceSpec | None = None,
) -> dict[str, Any]:
    """在 `PROMOTE_CANDIDATE` 与 `KEEP_BASE` 两种终态下统一构建 `eval_summary`。

    保留原有 `selected_eval.to_dict()` 顶层字段、`gate_verdict` 与顶层 `gatePassed`（兼容 `v1.3.0`），
    同时统一写入 6 个顶层汇总指标并附带 `baseline`、`best_candidate`、`outcomes` 及可选 `token_breakdown`。
    """
    selected_eval = result.selected_eval
    summary = selected_eval.to_dict()
    eff_prompt_chars = (
        prompt_chars
        if prompt_chars is not None
        else (
            compute_always_on_prompt_chars(result.selected_bundle, surface_spec)
            if result.selected_bundle is not None
            else None
        )
    )
    summary["diag_score"] = selected_eval.diag.pass_rate
    summary["regression_score"] = selected_eval.regression.pass_rate
    summary["holdout_score"] = selected_eval.holdout.pass_rate
    summary["tool_error_rate"] = selected_eval.tool_error_rate
    summary["avg_steps"] = selected_eval.avg_steps
    summary["prompt_chars"] = eff_prompt_chars

    rep_verdict, _ = _select_representative_verdict(result)
    if rep_verdict is not None:
        summary["gate_verdict"] = rep_verdict.to_dict()
        # 门禁结果双写：保留嵌套 gate_verdict.passed 并同步写入顶层 gatePassed
        summary["gatePassed"] = bool(rep_verdict.passed)
    elif result.decision != "PROMOTE_CANDIDATE":
        summary["gatePassed"] = False

    best_cand = (
        result.best_candidate_eval
        if result.best_candidate_eval is not None
        else pick_best_candidate_eval(result.outcomes)
    )
    summary["baseline"] = result.baseline_eval.to_dict()
    summary["best_candidate"] = best_cand.to_dict() if best_cand is not None else None
    summary["outcomes"] = [summarize_proposal_outcome(o) for o in result.outcomes]
    if include_token_breakdown:
        summary["token_breakdown"] = build_token_breakdown(result.budget_snapshot)
    return summary


def format_failure_breakdown_markdown(
    label: str,
    evaluation: ThreeSetEvaluation,
    *,
    markers: Sequence[str] = DEFAULT_VERDICT_MARKERS,
    max_notes_per_set: int = 10,
    max_reason_chars: int = 240,
) -> list[str]:
    """将三集评估中的 `failure_breakdown` 与样本备注渲染为清洗后的 Markdown 行列表。

    所有动态文本均经 `agent_eval.sanitize_verdict_markers` 清洗，避免触发 `archiver.pack` 泄密拦截。
    """
    def _clean(raw: str) -> str:
        cleaned = sanitize_verdict_markers(raw, markers=markers)
        # 替换换行与反引号，防止 Markdown 标题注入或破坏行内代码格式
        return cleaned.replace("\r", " ").replace("\n", " ").replace("`", "'")

    body_lines: list[str] = []
    for eval_set in (evaluation.diag, evaluation.regression, evaluation.holdout):
        has_breakdown = bool(eval_set.failure_breakdown)
        has_notes = bool(eval_set.sample_notes)
        if not has_breakdown and not has_notes:
            continue
        set_name = _clean(eval_set.name)
        body_lines.append(f"### {_clean(label)} / `{set_name}`")
        if eval_set.failure_breakdown:
            items = ", ".join(
                f"`{_clean(str(k))}`: {v}" for k, v in sorted(eval_set.failure_breakdown.items())
            )
            body_lines.append(f"- 失败分布：{items}")
        if eval_set.sample_notes:
            shown = eval_set.sample_notes[: max(0, max_notes_per_set)]
            for note in shown:
                case_id = _clean(str(note.get("case_id", "")))
                stage = _clean(str(note.get("stage", "")))
                raw_reason = _clean(str(note.get("reason", ""))).replace("\n", " ").strip()
                if len(raw_reason) > max_reason_chars:
                    raw_reason = raw_reason[: max(0, max_reason_chars - 3)] + "..."
                body_lines.append(f"- 样本 `{case_id}`（阶段 `{stage}`）：{raw_reason}")
            omitted = len(eval_set.sample_notes) - len(shown)
            if omitted > 0:
                body_lines.append(f"- （其余 {omitted} 条样本备注已省略）")
        body_lines.append("")

    if not body_lines:
        return []
    return [f"## {_clean(label)} 失败明细", "", *body_lines]


def format_replay_stats_markdown(
    outcomes: Sequence[ProposalOutcome],
    *,
    markers: Sequence[str] = DEFAULT_VERDICT_MARKERS,
) -> list[str]:
    """将各提案经白名单清洗后的离线录播回放统计渲染为 Markdown 小节。"""

    def _clean(raw: str) -> str:
        cleaned = sanitize_verdict_markers(raw, markers=markers)
        # 替换换行与反引号，防止 Markdown 标题注入或破坏行内代码格式
        return cleaned.replace("\r", " ").replace("\n", " ").replace("`", "'")

    entries: list[tuple[ProposalOutcome, dict[str, Any]]] = []
    for outcome in outcomes:
        if outcome.probe is None or not outcome.probe.replay_stats:
            continue
        safe_stats = sanitize_replay_stats(outcome.probe.replay_stats, markers=markers)
        if safe_stats:
            entries.append((outcome, safe_stats))
    if not entries:
        return []

    lines = ["## 离线录播回放统计", ""]
    for outcome, stats in entries:
        dim = _clean(outcome.dimension)
        prop_id = _clean(outcome.proposal_id)
        parts: list[str] = []
        for int_key in ("hits", "misses", "real_handler_calls", "fixture_entries"):
            if int_key in stats:
                parts.append(f"{int_key}={stats[int_key]}")
        if stats.get("missed_tools"):
            missed_fmt = ", ".join(f"`{_clean(tool)}`" for tool in stats["missed_tools"])
            parts.append(f"missed_tools=[{missed_fmt}]")
        if not parts:
            parts.append(", ".join(f"{k}={_clean(str(v))}" for k, v in sorted(stats.items())))
        lines.append(f"- `{dim}` / `{prop_id}`: " + "，".join(parts))
    lines.append("")
    return lines


def build_archive_payloads(
    *,
    checkpoint_id: str,
    runtime_key: str,
    epoch_id: str,
    dimension: str,
    proposal_id: str,
    rationale: str,
    outcome: ProposalOutcome,
    outcomes: Sequence[ProposalOutcome],
    baseline_eval: ThreeSetEvaluation,
    selected_eval: ThreeSetEvaluation,
    best_candidate_eval: ThreeSetEvaluation | None,
    budget_snapshot: BudgetSnapshot,
    markers: Sequence[str] = DEFAULT_VERDICT_MARKERS,
    prompt_chars: int | None = None,
) -> tuple[dict[str, Any], str]:
    """构建归档内经清洗的 `eval_report.json` 字典与 `EVIDENCE.md` 文本。"""
    assert outcome.gate_verdict is not None

    def _clean(raw: str) -> str:
        cleaned = sanitize_verdict_markers(raw, markers=markers)
        # 替换换行与反引号，防止 Markdown 标题注入或破坏行内代码格式
        return cleaned.replace("\r", " ").replace("\n", " ").replace("`", "'")

    eval_report: dict[str, Any] = {
        "decision": "PROMOTE_CANDIDATE",
        "diag_score": selected_eval.diag.pass_rate,
        "regression_score": selected_eval.regression.pass_rate,
        "holdout_score": selected_eval.holdout.pass_rate,
        "tool_error_rate": selected_eval.tool_error_rate,
        "avg_steps": selected_eval.avg_steps,
        "prompt_chars": prompt_chars,
        "baseline": _sanitize_three_set_dict(baseline_eval.to_dict(), markers),
        "candidate": _sanitize_three_set_dict(selected_eval.to_dict(), markers),
        "best_candidate": (
            _sanitize_three_set_dict(best_candidate_eval.to_dict(), markers)
            if best_candidate_eval is not None
            else None
        ),
        "outcomes": [summarize_proposal_outcome(o, markers=markers) for o in outcomes],
        "token_breakdown": build_token_breakdown(budget_snapshot),
        "gate_verdict": _sanitize_verdict_dict(outcome.gate_verdict.to_dict(), markers),
        "shadow_interceptions": len(outcome.shadow_records),
        "retried_validation": outcome.retried_validation,
    }
    if outcome.probe is not None and outcome.probe.replay_stats:
        safe_winner_replay = sanitize_replay_stats(outcome.probe.replay_stats, markers=markers)
        if safe_winner_replay:
            eval_report["replay_stats"] = safe_winner_replay
    cleaned_rationale = _clean(rationale) if rationale else "无"
    evidence_lines = [
        f"# Checkpoint `{_clean(checkpoint_id)}` 演进证据摘要",
        "",
        f"- 运行时：`{_clean(runtime_key)}`",
        f"- 世代：`{_clean(epoch_id)}`",
        f"- 维度：`{_clean(dimension)}`（提案 `{_clean(proposal_id)}`）",
        f"- 理由：{cleaned_rationale}",
        f"- 影子拦截次数：{len(outcome.shadow_records)}",
        "",
        _clean(outcome.gate_verdict.to_markdown()),
        "",
    ]
    evidence_lines.extend(format_failure_breakdown_markdown("基线", baseline_eval, markers=markers))
    evidence_lines.extend(format_failure_breakdown_markdown("入选候选", selected_eval, markers=markers))
    evidence_lines.extend(format_replay_stats_markdown(outcomes, markers=markers))
    return eval_report, "\n".join(evidence_lines)


__all__ = [
    "attach_replay_stats_if_missing",
    "build_archive_payloads",
    "build_token_breakdown",
    "build_unified_eval_summary",
    "compute_always_on_prompt_chars",
    "format_failure_breakdown_markdown",
    "format_replay_stats_markdown",
    "pick_best_candidate_eval",
    "resolve_overfit_suspected",
    "sanitize_replay_stats",
    "summarize_proposal_outcome",
]
