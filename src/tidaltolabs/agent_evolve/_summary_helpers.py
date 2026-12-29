"""演进评估摘要、候选代表选取、Token 细项与清洗版失败明细渲染辅助纯函数。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from tidaltolabs.agent_eval import DEFAULT_VERDICT_MARKERS, sanitize_verdict_markers
from tidaltolabs.agent_llm import BudgetSnapshot

if TYPE_CHECKING:
    from tidaltolabs.agent_evolve.engine import EvolveResult, ProposalOutcome
    from tidaltolabs.agent_evolve.target import ThreeSetEvaluation


def build_token_breakdown(snapshot: BudgetSnapshot) -> dict[str, int]:
    """从 `BudgetSnapshot` 提取四项标准 Token 细项字典。"""
    return {
        "prompt_tokens": int(snapshot.prompt_tokens),
        "completion_tokens": int(snapshot.completion_tokens),
        "cached_tokens": int(snapshot.cached_tokens),
        "reasoning_tokens": int(snapshot.reasoning_tokens),
    }


def summarize_proposal_outcome(outcome: ProposalOutcome) -> dict[str, Any]:
    """精简单条 `INV` / `DOM` 提案结果，供 `eval_summary` 与 `eval_report.json` 持久化展示。"""
    return {
        "proposal_id": outcome.proposal_id,
        "dimension": outcome.dimension,
        "status": outcome.status,
        "retried_validation": outcome.retried_validation,
        "validation_errors": list(outcome.validation_errors),
        "shadow_interceptions": len(outcome.shadow_records),
        "gate_verdict": outcome.gate_verdict.to_dict() if outcome.gate_verdict is not None else None,
        "eval": outcome.evaluation.to_dict() if outcome.evaluation is not None else None,
    }


def pick_best_candidate_eval(outcomes: Sequence[ProposalOutcome]) -> ThreeSetEvaluation | None:
    """按 `(holdout, diag, regression)` 通过率从已产出评估的提案中选取代表候选；无则返回 `None`。"""
    candidates = [o.evaluation for o in outcomes if o.evaluation is not None]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda ev: (ev.holdout.pass_rate, ev.diag.pass_rate, ev.regression.pass_rate),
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
        key=lambda v: (v.deltas.get("holdout", 0.0), v.deltas.get("diag", 0.0)),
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
) -> dict[str, Any]:
    """在 `PROMOTE_CANDIDATE` 与 `KEEP_BASE` 两种终态下统一构建 `eval_summary`。

    保留原有 `selected_eval.to_dict()` 顶层字段、`gate_verdict` 与顶层 `gatePassed`（兼容 `v1.3.0`），
    同时统一附带 `baseline`、`best_candidate`、`outcomes` 及可选 `token_breakdown`。
    """
    summary = result.selected_eval.to_dict()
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
        return sanitize_verdict_markers(raw, markers=markers)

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
) -> tuple[dict[str, Any], str]:
    """构建归档内 `eval_report.json` 字典与经清洗的 `EVIDENCE.md` 文本。"""
    assert outcome.gate_verdict is not None
    eval_report: dict[str, Any] = {
        "decision": "PROMOTE_CANDIDATE",
        "baseline": baseline_eval.to_dict(),
        "candidate": selected_eval.to_dict(),
        "best_candidate": best_candidate_eval.to_dict() if best_candidate_eval is not None else None,
        "outcomes": [summarize_proposal_outcome(o) for o in outcomes],
        "token_breakdown": build_token_breakdown(budget_snapshot),
        "gate_verdict": outcome.gate_verdict.to_dict(),
        "shadow_interceptions": len(outcome.shadow_records),
        "retried_validation": outcome.retried_validation,
    }
    evidence_lines = [
        f"# Checkpoint `{checkpoint_id}` 演进证据摘要",
        "",
        f"- 运行时：`{runtime_key}`",
        f"- 世代：`{epoch_id}`",
        f"- 维度：`{dimension}`（提案 `{proposal_id}`）",
        f"- 理由：{rationale or '无'}",
        f"- 影子拦截次数：{len(outcome.shadow_records)}",
        "",
        outcome.gate_verdict.to_markdown(),
        "",
    ]
    evidence_lines.extend(format_failure_breakdown_markdown("基线", baseline_eval, markers=markers))
    evidence_lines.extend(format_failure_breakdown_markdown("入选候选", selected_eval, markers=markers))
    return eval_report, "\n".join(evidence_lines)


__all__ = [
    "build_archive_payloads",
    "build_token_breakdown",
    "build_unified_eval_summary",
    "format_failure_breakdown_markdown",
    "pick_best_candidate_eval",
    "resolve_overfit_suspected",
    "summarize_proposal_outcome",
]
