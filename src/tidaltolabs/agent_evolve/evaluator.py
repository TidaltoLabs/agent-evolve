"""离线三集评估器：确定性硬规则短路、中性业务上下文与批量 JSON Judge（严守 C99 / C89）。"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from tidaltolabs.agent_core.checkpoint import HarnessBundle
from tidaltolabs.agent_eval import DEFAULT_VERDICT_MARKERS, EvalSetSummary, sanitize_verdict_markers
from tidaltolabs.agent_llm import TokenUsage

from tidaltolabs.agent_evolve._async_utils import maybe_await
from tidaltolabs.agent_evolve.llm_router import EvolveLlmRouter
from tidaltolabs.agent_evolve.proposal_helpers import extract_json_object
from tidaltolabs.agent_evolve.target import ThreeSetEvaluation, TraceCase

JudgeErrorPolicy = Literal["ungraded", "fail"]


@runtime_checkable
class HardRule(Protocol):
    """确定性评估硬规则协议（命中失败直接短路跳过 Judge LLM）。"""

    @property
    def rule_id(self) -> str: ...

    def evaluate(
        self,
        *,
        case: TraceCase,
        reply: str,
        finish_reason: str | None = None,
    ) -> tuple[bool, str] | None: ...


class LengthTruncatedEmptyReplyRule:
    """内置硬规则 1：因 `length` 截断且最终回复为空。"""

    rule_id = "length_truncated_empty_reply"

    def evaluate(
        self,
        *,
        case: TraceCase,
        reply: str,
        finish_reason: str | None = None,
    ) -> tuple[bool, str] | None:
        _ = case
        if finish_reason == "length" and not (reply or "").strip():
            return False, "输出达到长度上限被截断且正文为空"
        return None


class EmptyReplyRule:
    """内置硬规则 2：最终回复为空或纯空白。"""

    rule_id = "empty_reply"

    def evaluate(
        self,
        *,
        case: TraceCase,
        reply: str,
        finish_reason: str | None = None,
    ) -> tuple[bool, str] | None:
        _ = (case, finish_reason)
        if not (reply or "").strip():
            return False, "业务回复内容为空"
        return None


class LengthTruncatedReplyRule:
    """内置硬规则 3：非空回复因 `length` 截断。"""

    rule_id = "length_truncated_reply"

    def evaluate(
        self,
        *,
        case: TraceCase,
        reply: str,
        finish_reason: str | None = None,
    ) -> tuple[bool, str] | None:
        _ = case
        if finish_reason == "length" and bool((reply or "").strip()):
            return False, "输出达到长度上限被截断，结果可能不完整"
        return None


DEFAULT_HARD_RULES: tuple[HardRule, ...] = (
    LengthTruncatedEmptyReplyRule(),
    EmptyReplyRule(),
    LengthTruncatedReplyRule(),
)


@runtime_checkable
class JudgeRubricProvider(Protocol):
    """为单条样本提供领域判别准则的扩展协议。"""

    def build_rubric(self, case: TraceCase) -> str: ...


@runtime_checkable
class CaseContextFormatter(Protocol):
    """将业务样本与候选回复格式化为中性上下文的扩展协议。"""

    def format_case(self, case: TraceCase, *, reply: str) -> str: ...


def build_neutral_case_context(
    case: TraceCase,
    *,
    max_obs_chars: int = 240,
    verdict_markers: Sequence[str] = DEFAULT_VERDICT_MARKERS,
) -> str:
    """构造中性业务上下文包装文本（严禁包含任何诱导性元词）。"""
    clean_domain = sanitize_verdict_markers(case.domain, markers=verdict_markers)
    lines = [f"业务场景：{clean_domain}"]
    if case.user_message.strip():
        clean_user = sanitize_verdict_markers(case.user_message.strip(), markers=verdict_markers)
        lines.append(f"用户提问：{clean_user}")
    if case.trajectory:
        step_lines: list[str] = []
        for idx, step in enumerate(case.trajectory[:10], start=1):
            tool_name = str(step.get("tool_name") or step.get("name") or step.get("tool") or f"step_{idx}")
            raw_obs = step.get("observation") or step.get("result") or step.get("output") or ""
            obs_text = sanitize_verdict_markers(str(raw_obs), markers=verdict_markers)
            obs_text = obs_text.replace("\r", " ").replace("\n", " ").strip()
            if len(obs_text) > max_obs_chars:
                obs_text = obs_text[: max(0, max_obs_chars - 3)] + "..."
            line = (
                f"{idx}. 工具 `{tool_name}` 返回摘要：{obs_text}"
                if obs_text
                else f"{idx}. 工具 `{tool_name}`"
            )
            step_lines.append(line)
        lines.append("过程记录：\n" + "\n".join(step_lines))
    return "\n\n".join(lines)


@dataclass(frozen=True, kw_only=True)
class CaseEvalOutcome:
    """单条样本评估结果（严守 C89：`passed=None` 代表未评分，绝不等价于失败 `0`）。"""

    case_id: str
    passed: bool | None
    stage: str
    reason: str = ""
    short_circuited_rule: str | None = None
    ungraded: bool = False


ReplyOutput = tuple[str, str | None] | str
ReplyGeneratorFn = Callable[[HarnessBundle, TraceCase], ReplyOutput | Awaitable[ReplyOutput]]


def _merge_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=a.prompt_tokens + b.prompt_tokens,
        completion_tokens=a.completion_tokens + b.completion_tokens,
        total_tokens=(a.total_tokens or a.prompt_tokens + a.completion_tokens)
        + (b.total_tokens or b.prompt_tokens + b.completion_tokens),
        cached_tokens=a.cached_tokens + b.cached_tokens,
        reasoning_tokens=a.reasoning_tokens + b.reasoning_tokens,
    )


class OfflineThreeSetEvaluator:
    """离线三集评估器（有界并发、硬规则短路、中性 Prompt、批量 JSON Judge）。"""

    def __init__(
        self,
        *,
        llm_router: EvolveLlmRouter,
        reply_generator: ReplyGeneratorFn,
        rubric_provider: JudgeRubricProvider | None = None,
        context_formatter: CaseContextFormatter | None = None,
        hard_rules: Sequence[HardRule] = DEFAULT_HARD_RULES,
        on_judge_error: JudgeErrorPolicy = "ungraded",
        concurrency: int = 4,
        batch_size: int = 5,
        verdict_markers: Sequence[str] = DEFAULT_VERDICT_MARKERS,
        regression_cases: Sequence[TraceCase] = (),
        holdout_cases: Sequence[TraceCase] = (),
    ) -> None:
        if on_judge_error not in ("ungraded", "fail"):
            raise ValueError(f"on_judge_error 仅支持 'ungraded' 或 'fail'，实际为: {on_judge_error!r}")
        if isinstance(concurrency, bool) or concurrency < 1:
            raise ValueError("concurrency 必须为 >= 1 的整数")
        if isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("batch_size 必须为 >= 1 的整数")
        self.llm_router = llm_router
        self.reply_generator = reply_generator
        self.rubric_provider = rubric_provider
        self.context_formatter = context_formatter
        self.hard_rules = tuple(hard_rules)
        self.on_judge_error: JudgeErrorPolicy = on_judge_error
        self.concurrency = concurrency
        self.batch_size = batch_size
        self.verdict_markers = tuple(verdict_markers)
        self.regression_cases = tuple(regression_cases)
        self.holdout_cases = tuple(holdout_cases)

    def _clean(self, text: str) -> str:
        return sanitize_verdict_markers(text, markers=self.verdict_markers)

    async def _generate_reply(
        self,
        bundle: HarnessBundle,
        case: TraceCase,
        sem: asyncio.Semaphore,
    ) -> tuple[str, str | None]:
        async with sem:
            out = await maybe_await(self.reply_generator(bundle, case))
        if isinstance(out, tuple):
            reply_text, finish_reason = out
            return str(reply_text or ""), (str(finish_reason) if finish_reason is not None else None)
        return str(out or ""), None

    def _apply_hard_rules(self, case: TraceCase, reply: str, finish_reason: str | None) -> CaseEvalOutcome | None:
        for rule in self.hard_rules:
            verdict = rule.evaluate(case=case, reply=reply, finish_reason=finish_reason)
            if verdict is None:
                continue
            ok, reason = verdict
            if not ok:
                return CaseEvalOutcome(
                    case_id=case.case_id,
                    passed=False,
                    stage=rule.rule_id,
                    reason=self._clean(reason),
                    short_circuited_rule=rule.rule_id,
                )
        return None

    async def _judge_batch(
        self,
        batch: Sequence[tuple[TraceCase, str]],
        *,
        set_name: str,
        batch_idx: int,
        bundle_sha: str,
        eval_nonce: str,
    ) -> tuple[dict[str, CaseEvalOutcome], TokenUsage, float]:
        payload_items: list[dict[str, Any]] = []
        for case, reply in batch:
            formatted = (
                self.context_formatter.format_case(case, reply=reply)
                if self.context_formatter is not None
                else (
                    f"{build_neutral_case_context(case, verdict_markers=self.verdict_markers)}\n\n"
                    f"候选回复：{self._clean(reply)}"
                )
            )
            item: dict[str, Any] = {
                "case_id": case.case_id,
                "context": formatted,
            }
            if self.rubric_provider is not None:
                item["criteria"] = self.rubric_provider.build_rubric(case)
            payload_items.append(item)

        messages = [
            {
                "role": "system",
                "content": (
                    "你是严格的质量核验助手。请逐条核对给定上下文与候选回复，"
                    '仅输出 JSON 对象：{"results": [{"case_id": "...", "passed": true/false, "reason": "..."}]}。'
                ),
            },
            {
                "role": "user",
                "content": json.dumps({"items": payload_items}, ensure_ascii=False),
            },
        ]

        usage = TokenUsage()
        cost_usd = 0.0
        outcomes: dict[str, CaseEvalOutcome] = {}
        try:
            res = await self.llm_router.complete(
                "judge",
                messages,
                extra_body={"response_format": {"type": "json_object"}},
                charge_id=f"judge:{set_name}:{bundle_sha}:{eval_nonce}:b{batch_idx}",
            )
            usage = res.usage
            cost_usd = res.cost_usd
            parsed = extract_json_object(res.content)
            raw_results = parsed.get("results")
            if not isinstance(raw_results, list):
                raise ValueError("Judge 响应缺少 results 数组")
            by_id: dict[str, Mapping[str, Any]] = {}
            for entry in raw_results:
                if isinstance(entry, Mapping) and isinstance(entry.get("case_id"), str):
                    by_id[entry["case_id"]] = entry
            for case, _ in batch:
                entry = by_id.get(case.case_id)
                if entry is None or not isinstance(entry.get("passed"), bool):
                    outcomes[case.case_id] = self._judge_error_outcome(
                        case.case_id,
                        "Judge 响应缺失该样本或 passed 非布尔值",
                    )
                else:
                    outcomes[case.case_id] = CaseEvalOutcome(
                        case_id=case.case_id,
                        passed=bool(entry["passed"]),
                        stage="judge",
                        reason=self._clean(str(entry.get("reason") or "")),
                    )
        except Exception as exc:
            err_reason = self._clean(f"Judge 调用异常: {exc}")
            for case, _ in batch:
                outcomes[case.case_id] = self._judge_error_outcome(case.case_id, err_reason)
        return outcomes, usage, cost_usd

    def _judge_error_outcome(self, case_id: str, reason: str) -> CaseEvalOutcome:
        cleaned = self._clean(reason)
        if self.on_judge_error == "fail":
            return CaseEvalOutcome(
                case_id=case_id,
                passed=False,
                stage="judge_error",
                reason=cleaned,
                ungraded=False,
            )
        # C89：默认 ungraded 时严守 None != 0，绝不把异常当成 0 分或失败
        return CaseEvalOutcome(
            case_id=case_id,
            passed=None,
            stage="judge_ungraded",
            reason=cleaned,
            ungraded=True,
        )

    async def evaluate_set(
        self,
        bundle: HarnessBundle,
        set_name: str,
        cases: Sequence[TraceCase],
        *,
        eval_nonce: str | None = None,
    ) -> tuple[EvalSetSummary, list[CaseEvalOutcome], TokenUsage, float]:
        """评估单个样本集（硬规则短路 + 有界并发批量 JSON Judge，拒绝重复 case_id）。"""
        seen_ids: set[str] = set()
        for case in cases:
            if case.case_id in seen_ids:
                raise ValueError(f"评估样本集 {set_name!r} 包含重复 case_id: {case.case_id!r}")
            seen_ids.add(case.case_id)
        if not cases:
            empty_sum = EvalSetSummary(
                name=self._clean(set_name),
                pass_rate=None,
                sample_size=0,
                passed_count=None,
            )
            return empty_sum, [], TokenUsage(), 0.0

        bundle_sha = bundle.compute_content_sha256()[:12]
        eff_nonce = eval_nonce or uuid.uuid4().hex[:8]
        sem = asyncio.Semaphore(self.concurrency)
        replies = await asyncio.gather(*(self._generate_reply(bundle, c, sem) for c in cases))

        outcomes_by_id: dict[str, CaseEvalOutcome] = {}
        pending_judge: list[tuple[TraceCase, str]] = []
        for case, (reply, finish_reason) in zip(cases, replies, strict=True):
            hard_fail = self._apply_hard_rules(case, reply, finish_reason)
            if hard_fail is not None:
                outcomes_by_id[case.case_id] = hard_fail
            else:
                pending_judge.append((case, reply))

        total_usage = TokenUsage()
        total_cost = 0.0
        batches = [
            pending_judge[i : i + self.batch_size]
            for i in range(0, len(pending_judge), self.batch_size)
        ]
        for idx, batch in enumerate(batches):
            b_outcomes, b_usage, b_cost = await self._judge_batch(
                batch,
                set_name=set_name,
                batch_idx=idx,
                bundle_sha=bundle_sha,
                eval_nonce=eff_nonce,
            )
            outcomes_by_id.update(b_outcomes)
            total_usage = _merge_usage(total_usage, b_usage)
            total_cost = round(total_cost + b_cost, 8)

        ordered_outcomes = [outcomes_by_id[c.case_id] for c in cases]
        failure_breakdown: dict[str, int] = {}
        sample_notes: list[dict[str, Any]] = []
        graded_count = 0
        passed_count = 0
        ungraded_count = 0
        for item in ordered_outcomes:
            if item.passed is None:
                ungraded_count += 1
                failure_breakdown["judge_ungraded"] = failure_breakdown.get("judge_ungraded", 0) + 1
                sample_notes.append(
                    {
                        "case_id": self._clean(item.case_id),
                        "stage": self._clean(item.stage),
                        "reason": self._clean(item.reason),
                        "ungraded": True,
                    }
                )
            elif item.passed:
                graded_count += 1
                passed_count += 1
            else:
                graded_count += 1
                key = self._clean(item.stage or "failed")
                failure_breakdown[key] = failure_breakdown.get(key, 0) + 1
                sample_notes.append(
                    {
                        "case_id": self._clean(item.case_id),
                        "stage": key,
                        "reason": self._clean(item.reason),
                    }
                )

        # C89 / R13-P1-2：on_judge_error="ungraded" 下只要存在未评分样本即 Fail-Closed 返回 pass_rate=None，
        # 保留 sample_size=len(cases) 供门禁触发 reject_ungraded，严禁剔除分母虚高通过率
        if ungraded_count > 0 or graded_count == 0:
            summary = EvalSetSummary(
                name=self._clean(set_name),
                pass_rate=None,
                sample_size=len(cases),
                passed_count=None,
                failure_breakdown=failure_breakdown or None,
                sample_notes=tuple(sample_notes),
            )
        else:
            pass_rate = passed_count / graded_count
            summary = EvalSetSummary(
                name=self._clean(set_name),
                pass_rate=pass_rate,
                sample_size=graded_count,
                passed_count=passed_count,
                failure_breakdown=failure_breakdown or None,
                sample_notes=tuple(sample_notes),
            )
        return summary, ordered_outcomes, total_usage, total_cost

    async def evaluate_three_sets(
        self,
        bundle: HarnessBundle,
        *,
        diag_cases: Sequence[TraceCase],
        regression_cases: Sequence[TraceCase] | None = None,
        holdout_cases: Sequence[TraceCase] | None = None,
        eval_nonce: str | None = None,
    ) -> ThreeSetEvaluation:
        """执行 `diag` / `regression` / `holdout` 三集评估并汇总成本与用量。"""
        reg = self.regression_cases if regression_cases is None else regression_cases
        hold = self.holdout_cases if holdout_cases is None else holdout_cases
        eff_nonce = eval_nonce or uuid.uuid4().hex[:8]

        diag_sum, _, u_d, c_d = await self.evaluate_set(bundle, "diag", diag_cases, eval_nonce=eff_nonce)
        reg_sum, _, u_r, c_r = await self.evaluate_set(bundle, "regression", reg, eval_nonce=eff_nonce)
        hold_sum, _, u_h, c_h = await self.evaluate_set(bundle, "holdout", hold, eval_nonce=eff_nonce)

        total_usage = _merge_usage(_merge_usage(u_d, u_r), u_h)
        total_cost = round(c_d + c_r + c_h, 8)
        all_cases = [*diag_cases, *reg, *hold]
        err_total = sum(c.tool_error_count for c in all_cases)
        step_total = sum((c.step_count if c.step_count > 0 else len(c.trajectory)) for c in all_cases)
        # 严格遵守 None != 0：空样本或无有效步数时返回 None，有步数且零错误时仍返回 0.0
        tool_err_rate: float | None = (err_total / step_total) if step_total > 0 else None
        avg_steps: float | None = (step_total / len(all_cases)) if (all_cases and step_total > 0) else None
        router_guard = self.llm_router.budget_guard

        return ThreeSetEvaluation(
            diag=diag_sum,
            regression=reg_sum,
            holdout=hold_sum,
            usage=total_usage,
            cost_usd=total_cost,
            tool_error_rate=tool_err_rate,
            avg_steps=avg_steps,
            usage_already_recorded=router_guard is not None,
            recorded_budget_guard_id=id(router_guard) if router_guard is not None else None,
        )


__all__ = [
    "CaseContextFormatter",
    "CaseEvalOutcome",
    "DEFAULT_HARD_RULES",
    "EmptyReplyRule",
    "HardRule",
    "JudgeErrorPolicy",
    "JudgeRubricProvider",
    "LengthTruncatedEmptyReplyRule",
    "LengthTruncatedReplyRule",
    "OfflineThreeSetEvaluator",
    "ReplyGeneratorFn",
    "build_neutral_case_context",
]
