"""独立后台 EvolveWorker 执行入口与阶段可观测上报（含预算熔断 `budget_exceeded`）。"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

import httpx
from tidaltolabs.agent_core.checkpoint import validate_checkpoint_id, validate_runtime_key
from tidaltolabs.agent_llm import BudgetExceededError, EvolveBudgetGuard

from tidaltolabs.agent_evolve._summary_helpers import (
    build_unified_eval_summary,
    compute_always_on_prompt_chars,
    resolve_overfit_suspected,
)
from tidaltolabs.agent_evolve.control_plane import CheckpointPublisher, ReviewFeedbackSyncer
from tidaltolabs.agent_evolve.engine import EvolveEngine, EvolveResult
from tidaltolabs.agent_evolve.epoch_git import EpochGitWorkspace
from tidaltolabs.agent_evolve.state_store import EvolveStateConflictError
from tidaltolabs.agent_evolve.target import TraceCase, compute_dataset_sha256, validate_tenant_scope
from tidaltolabs.agent_evolve.trace_source import (
    AuthMode,
    assert_same_origin,
    build_hmac_headers,
    validate_endpoint_path,
    validate_internal_base_url,
)

EvolveStage = Literal[
    "collecting",
    "diagnosing",
    "probing",
    "composing",
    "eval_gating",
    "awaiting_review",
    "promoted",
    "rejected",
    "budget_exceeded",
    "failed",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, kw_only=True)
class EvolveStageEvent:
    """后台演进任务单次阶段上报事件（完整对齐 `WorkerRunEventBody` 与扩展遥测字段）。"""

    evolve_run_id: str
    runtime_key: str
    stage: EvolveStage
    tenant_scope: str = "global"
    app_version: str | None = None
    app_base_commit: str | None = None
    dataset_sha256: str | None = None
    base_checkpoint_id: str | None = None
    result_checkpoint_id: str | None = None
    diag_score: float | None = None
    regression_score: float | None = None
    holdout_score: float | None = None
    tool_error_rate: float | None = None
    avg_steps: float | None = None
    prompt_chars: int | None = None
    overfit_suspected: bool | None = None
    archive_uri: str | None = None
    archive_sha256: str | None = None
    eval_summary: dict[str, Any] | None = None
    tokens_used: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    calls_used: int = 0
    checkpoint_id: str | None = None
    error_message: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的阶段事件字典（对齐 `agent_evolve_run` 字段契约）。"""
        return {
            "evolve_run_id": self.evolve_run_id,
            "runtime_key": self.runtime_key,
            "tenant_scope": self.tenant_scope,
            "app_version": self.app_version,
            "app_base_commit": self.app_base_commit,
            "dataset_sha256": self.dataset_sha256,
            "base_checkpoint_id": self.base_checkpoint_id,
            "result_checkpoint_id": self.result_checkpoint_id,
            "diag_score": self.diag_score,
            "regression_score": self.regression_score,
            "holdout_score": self.holdout_score,
            "tool_error_rate": self.tool_error_rate,
            "avg_steps": self.avg_steps,
            "prompt_chars": self.prompt_chars,
            "overfit_suspected": self.overfit_suspected,
            "archive_uri": self.archive_uri,
            "archive_sha256": self.archive_sha256,
            "eval_summary": dict(self.eval_summary) if self.eval_summary is not None else None,
            "stage": self.stage,
            "tokens_used": self.tokens_used,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cost_usd": self.cost_usd,
            "calls_used": self.calls_used,
            "checkpoint_id": self.checkpoint_id,
            "error_message": self.error_message,
            "metadata": dict(self.metadata),
            "timestamp": self.timestamp,
        }


StageReporter = Callable[[EvolveStageEvent], Awaitable[None] | None]


@dataclass(frozen=True, kw_only=True)
class WorkerRunOutcome:
    """`EvolveWorker.run` 最终执行状态摘要。"""

    evolve_run_id: str
    final_stage: EvolveStage
    result: EvolveResult | None = None
    error_message: str | None = None
    budget_exceeded: bool = False
    state_conflict: bool = False
    events: tuple[EvolveStageEvent, ...] = ()


class RestStageReporter:
    """通过受 Bearer 或 HMAC 鉴权的内部 REST 端点上报演进阶段（强制 SSRF/同源校验）。"""

    def __init__(
        self,
        *,
        base_url: str,
        auth_token: str = "",
        auth_mode: AuthMode = "bearer",
        hmac_secret: str | None = None,
        hmac_key_id: str | None = None,
        endpoint_path: str = "/internal/evolve/runs",
        allow_insecure_http: bool = False,
        timeout_sec: float = 10.0,
        max_response_bytes: int = 16_777_216,
        client: httpx.AsyncClient | None = None,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self._base_origin = validate_internal_base_url(base_url, allow_insecure_http=allow_insecure_http)
        self.base_url = base_url
        self.auth_mode: AuthMode = auth_mode
        self.auth_token = auth_token
        self.hmac_secret = hmac_secret
        self.hmac_key_id = hmac_key_id or "evolve-worker"
        self.endpoint_path = validate_endpoint_path(endpoint_path)
        self.allow_insecure_http = allow_insecure_http
        self.timeout_sec = timeout_sec
        if max_response_bytes < 1:
            raise ValueError("max_response_bytes 必须 >= 1")
        self.max_response_bytes = max_response_bytes
        self._client = client
        self._clock_fn = clock_fn
        if self.auth_mode == "bearer" and not self.auth_token.strip():
            raise ValueError("bearer 鉴权模式下 auth_token 不能为空")
        if self.auth_mode == "hmac" and not (self.hmac_secret or "").strip():
            raise ValueError("hmac 鉴权模式下 hmac_secret 不能为空")

    def __repr__(self) -> str:
        return (
            f"RestStageReporter(base_url={self.base_url!r}, "
            f"auth_mode={self.auth_mode!r}, endpoint_path={self.endpoint_path!r}, "
            f"allow_insecure_http={self.allow_insecure_http!r})"
        )

    def _build_headers(self, endpoint: str, body: bytes) -> dict[str, str]:
        headers: dict[str, str] = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if self.auth_mode == "bearer":
            headers["Authorization"] = f"Bearer {self.auth_token}"
        else:
            assert self.hmac_secret is not None
            headers.update(
                build_hmac_headers(
                    method="POST",
                    path_with_query=endpoint,
                    secret=self.hmac_secret,
                    key_id=self.hmac_key_id,
                    timestamp=int(self._clock_fn()),
                    body=body,
                )
            )
        return headers

    async def __call__(self, event: EvolveStageEvent) -> None:
        endpoint = validate_endpoint_path(self.endpoint_path)
        # 移除 None 字段以兼容服务端非空默认字段（如 app_version/app_base_commit）校验
        raw_payload = {k: v for k, v in event.to_dict().items() if v is not None}
        # 同步写入 timestamp 与 event_timestamp，确保新旧服务端均可正确锚定事件时间
        if "timestamp" in raw_payload and "event_timestamp" not in raw_payload:
            raw_payload["event_timestamp"] = raw_payload["timestamp"]
        body = json.dumps(raw_payload, ensure_ascii=False).encode("utf-8")
        headers = self._build_headers(endpoint, body)

        async def _send(client: httpx.AsyncClient) -> None:
            req = client.build_request("POST", endpoint, content=body, headers=headers)
            assert_same_origin(self._base_origin, req.url)
            resp = await client.send(req, stream=True, follow_redirects=False)
            try:
                assert_same_origin(self._base_origin, resp.url)
                if 300 <= resp.status_code < 400:
                    location = resp.headers.get("location")
                    if location:
                        assert_same_origin(self._base_origin, resp.url.join(location))
                    raise httpx.HTTPStatusError(
                        f"REST stage reporter redirect rejected (HTTP {resp.status_code})",
                        request=httpx.Request(req.method, req.url),
                        response=httpx.Response(resp.status_code),
                    )
                if resp.status_code >= 400:
                    raise httpx.HTTPStatusError(
                        f"REST stage reporter returned HTTP {resp.status_code}",
                        request=httpx.Request(req.method, req.url),
                        response=httpx.Response(resp.status_code),
                    )
                total_bytes = 0
                async for chunk in resp.aiter_bytes():
                    total_bytes += len(chunk)
                    if total_bytes > self.max_response_bytes:
                        raise ValueError(
                            f"REST stage reporter response exceeds max_response_bytes ({self.max_response_bytes})"
                        )
            finally:
                await resp.aclose()

        if self._client is not None:
            await _send(self._client)
            return
        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout_sec,
            follow_redirects=False,
        ) as client:
            await _send(client)


class EvolveWorker:
    """独立进程后台演进 Worker：驱动 `EvolveEngine`、同步审阅回执、注册 Checkpoint 并上报阶段状态。"""

    def __init__(
        self,
        engine: EvolveEngine,
        *,
        reporter: StageReporter | None = None,
        tenant_scope: str | None = None,
        base_checkpoint_id: str | None = None,
        checkpoint_publisher: CheckpointPublisher | None = None,
        review_feedback_syncer: ReviewFeedbackSyncer | None = None,
    ) -> None:
        self.engine = engine
        self._reporter = reporter
        raw_scope = tenant_scope if tenant_scope is not None else engine.config.tenant_scope
        self.tenant_scope = validate_tenant_scope(raw_scope)
        self.base_checkpoint_id = (
            validate_checkpoint_id(base_checkpoint_id) if base_checkpoint_id is not None else None
        )
        self._checkpoint_publisher = checkpoint_publisher
        self._review_feedback_syncer = review_feedback_syncer

    async def _emit(self, events: list[EvolveStageEvent], event: EvolveStageEvent) -> None:
        events.append(event)
        if self._reporter is None:
            return
        maybe_coro = self._reporter(event)
        if inspect.isawaitable(maybe_coro):
            await maybe_coro

    async def run(
        self,
        *,
        evolve_run_id: str,
        checkpoint_id: str,
        cases: Sequence[TraceCase],
        budget_guard: EvolveBudgetGuard | None = None,
        tenant_scope: str | None = None,
        base_checkpoint_id: str | None = None,
    ) -> WorkerRunOutcome:
        """执行单次后台演进任务并完成双向控制面闭环与终态可观测上报。"""
        clean_checkpoint_id = validate_checkpoint_id(checkpoint_id)
        eff_scope = validate_tenant_scope(tenant_scope if tenant_scope is not None else self.tenant_scope)
        eff_base_ckpt = (
            validate_checkpoint_id(base_checkpoint_id)
            if base_checkpoint_id is not None
            else self.base_checkpoint_id
        )
        runtime_key = self.engine.target.runtime_key
        app_version = self.engine.target.app_version
        app_base_commit = self.engine.target.app_base_commit
        dataset_sha = compute_dataset_sha256(cases)
        cfg = self.engine.config
        budget = budget_guard or EvolveBudgetGuard(
            max_tokens=cfg.max_tokens,
            max_usd=cfg.max_usd,
            max_calls=cfg.max_calls,
        )
        events: list[EvolveStageEvent] = []
        base_prompt_chars = compute_always_on_prompt_chars(
            self.engine.target.base_bundle,
            self.engine.target.surface_spec,
        )

        common_kwargs: dict[str, Any] = {
            "evolve_run_id": evolve_run_id,
            "runtime_key": runtime_key,
            "tenant_scope": eff_scope,
            "app_version": app_version,
            "app_base_commit": app_base_commit,
            "dataset_sha256": dataset_sha,
            "base_checkpoint_id": eff_base_ckpt,
        }

        review_sync_meta: dict[str, Any] | None = None
        if self._review_feedback_syncer is not None:
            try:
                sync_res = await self._review_feedback_syncer.sync()
                review_sync_meta = {
                    "fetched": sync_res.fetched_count,
                    "applied": sync_res.applied_count,
                    "skipped": sync_res.skipped_count,
                    "cursor": sync_res.last_cursor,
                }
            except Exception as exc:
                snap = budget.snapshot()
                is_conflict = isinstance(exc, EvolveStateConflictError)
                await self._emit(
                    events,
                    EvolveStageEvent(
                        **common_kwargs,
                        stage="failed",
                        tokens_used=snap.tokens_used,
                        prompt_tokens=snap.prompt_tokens,
                        completion_tokens=snap.completion_tokens,
                        cached_tokens=snap.cached_tokens,
                        reasoning_tokens=snap.reasoning_tokens,
                        cost_usd=snap.cost_usd,
                        calls_used=snap.calls_used,
                        prompt_chars=base_prompt_chars,
                        error_message=f"review_feedback_sync failed: {exc}",
                    ),
                )
                return WorkerRunOutcome(
                    evolve_run_id=evolve_run_id,
                    final_stage="failed",
                    result=None,
                    error_message=f"review_feedback_sync failed: {exc}",
                    budget_exceeded=False,
                    state_conflict=is_conflict,
                    events=tuple(events),
                )

        collecting_meta: dict[str, Any] = {"case_count": len(cases)}
        if review_sync_meta is not None:
            collecting_meta["review_sync"] = review_sync_meta
        await self._emit(
            events,
            EvolveStageEvent(
                **common_kwargs,
                stage="collecting",
                prompt_chars=base_prompt_chars,
                metadata=collecting_meta,
            ),
        )
        await self._emit(
            events,
            EvolveStageEvent(
                **common_kwargs,
                stage="probing",
                prompt_chars=base_prompt_chars,
            ),
        )

        try:
            result = await self.engine.run_round(
                cases,
                checkpoint_id=clean_checkpoint_id,
                budget_guard=budget,
            )
        except BudgetExceededError as exc:
            snap = exc.snapshot
            await self._emit(
                events,
                EvolveStageEvent(
                    **common_kwargs,
                    stage="budget_exceeded",
                    tokens_used=snap.tokens_used,
                    prompt_tokens=snap.prompt_tokens,
                    completion_tokens=snap.completion_tokens,
                    cached_tokens=snap.cached_tokens,
                    reasoning_tokens=snap.reasoning_tokens,
                    cost_usd=snap.cost_usd,
                    calls_used=snap.calls_used,
                    prompt_chars=base_prompt_chars,
                    error_message=str(exc),
                    metadata={"exceeded_dimension": snap.exceeded_dimension},
                ),
            )
            return WorkerRunOutcome(
                evolve_run_id=evolve_run_id,
                final_stage="budget_exceeded",
                result=None,
                error_message=str(exc),
                budget_exceeded=True,
                events=tuple(events),
            )
        except Exception as exc:
            snap = budget.snapshot()
            is_conflict = isinstance(exc, EvolveStateConflictError)
            await self._emit(
                events,
                EvolveStageEvent(
                    **common_kwargs,
                    stage="failed",
                    tokens_used=snap.tokens_used,
                    prompt_tokens=snap.prompt_tokens,
                    completion_tokens=snap.completion_tokens,
                    cached_tokens=snap.cached_tokens,
                    reasoning_tokens=snap.reasoning_tokens,
                    cost_usd=snap.cost_usd,
                    calls_used=snap.calls_used,
                    prompt_chars=base_prompt_chars,
                    error_message=str(exc),
                ),
            )
            return WorkerRunOutcome(
                evolve_run_id=evolve_run_id,
                final_stage="failed",
                result=None,
                error_message=str(exc),
                budget_exceeded=False,
                state_conflict=is_conflict,
                events=tuple(events),
            )

        selected_eval = result.selected_eval
        eff_bundle = result.selected_bundle or self.engine.target.base_bundle
        prompt_chars = compute_always_on_prompt_chars(eff_bundle, self.engine.target.surface_spec)
        eval_summary = build_unified_eval_summary(result, prompt_chars=prompt_chars)
        overfit_suspected = resolve_overfit_suspected(result)
        archive_sha256 = result.archive_result.sha256 if result.archive_result is not None else None
        archive_uri: str | None = None

        if result.decision == "PROMOTE_CANDIDATE" and self._checkpoint_publisher is not None:
            assert result.checkpoint_id is not None
            try:
                reg_kwargs: dict[str, Any] = {
                    "runtime_key": runtime_key,
                    "checkpoint_id": result.checkpoint_id,
                    "tenant_scope": eff_scope,
                    "app_version": app_version,
                    "app_base_commit": app_base_commit,
                    "parent_id": eff_base_ckpt,
                    "evolve_run_id": evolve_run_id,
                    "bundle": eff_bundle,
                    "eval_summary": eval_summary,
                    "archive_sha256": archive_sha256,
                    "status": "eval_passed",
                }
                arch_path = result.archive_result.archive_path if result.archive_result is not None else None
                if arch_path is not None:
                    reg_kwargs["archive_path"] = arch_path
                elif result.archive_bytes is not None:
                    reg_kwargs["archive_bytes"] = result.archive_bytes
                reg_resp = await self._checkpoint_publisher.register_checkpoint(**reg_kwargs)
            except Exception as exc:
                snap = result.budget_snapshot
                await self._emit(
                    events,
                    EvolveStageEvent(
                        **common_kwargs,
                        stage="failed",
                        result_checkpoint_id=result.checkpoint_id,
                        checkpoint_id=result.checkpoint_id,
                        diag_score=selected_eval.diag.pass_rate,
                        regression_score=selected_eval.regression.pass_rate,
                        holdout_score=selected_eval.holdout.pass_rate,
                        tool_error_rate=selected_eval.tool_error_rate,
                        avg_steps=selected_eval.avg_steps,
                        prompt_chars=prompt_chars,
                        overfit_suspected=overfit_suspected,
                        archive_sha256=archive_sha256,
                        eval_summary=eval_summary,
                        tokens_used=snap.tokens_used,
                        prompt_tokens=snap.prompt_tokens,
                        completion_tokens=snap.completion_tokens,
                        cached_tokens=snap.cached_tokens,
                        reasoning_tokens=snap.reasoning_tokens,
                        cost_usd=snap.cost_usd,
                        calls_used=snap.calls_used,
                        error_message=f"checkpoint_register failed: {exc}",
                    ),
                )
                return WorkerRunOutcome(
                    evolve_run_id=evolve_run_id,
                    final_stage="failed",
                    result=result,
                    error_message=f"checkpoint_register failed: {exc}",
                    budget_exceeded=False,
                    events=tuple(events),
                )
            raw_uri = reg_resp.get("archiveUri") or reg_resp.get("archive_uri")
            if isinstance(raw_uri, str) and raw_uri.strip():
                archive_uri = raw_uri.strip()
            raw_sha = reg_resp.get("archiveSha256") or reg_resp.get("archive_sha256")
            if isinstance(raw_sha, str) and raw_sha.strip():
                archive_sha256 = raw_sha.strip()

        snap = result.budget_snapshot
        final_stage: EvolveStage = (
            "awaiting_review" if result.decision == "PROMOTE_CANDIDATE" else "rejected"
        )
        await self._emit(
            events,
            EvolveStageEvent(
                **common_kwargs,
                stage=final_stage,
                tokens_used=snap.tokens_used,
                prompt_tokens=snap.prompt_tokens,
                completion_tokens=snap.completion_tokens,
                cached_tokens=snap.cached_tokens,
                reasoning_tokens=snap.reasoning_tokens,
                cost_usd=snap.cost_usd,
                calls_used=snap.calls_used,
                checkpoint_id=result.checkpoint_id,
                result_checkpoint_id=result.checkpoint_id,
                diag_score=selected_eval.diag.pass_rate,
                regression_score=selected_eval.regression.pass_rate,
                holdout_score=selected_eval.holdout.pass_rate,
                tool_error_rate=selected_eval.tool_error_rate,
                avg_steps=selected_eval.avg_steps,
                prompt_chars=prompt_chars,
                overfit_suspected=overfit_suspected,
                archive_uri=archive_uri,
                archive_sha256=archive_sha256,
                eval_summary=eval_summary,
                metadata={
                    "decision": result.decision,
                    "epoch_id": result.epoch_id,
                    "shadow_interceptions": result.total_shadow_interceptions,
                },
            ),
        )
        return WorkerRunOutcome(
            evolve_run_id=evolve_run_id,
            final_stage=final_stage,
            result=result,
            events=tuple(events),
        )


def build_cli_parser() -> argparse.ArgumentParser:
    """构建 EvolveWorker 命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="python -m tidaltolabs.agent_evolve.worker",
        description="TidaltoLabs 离线 Harness² EvolveWorker 入口（支持参数与安全边界预检）。",
    )
    parser.add_argument(
        "--runtime-key",
        default=os.environ.get("EVOLVE_RUNTIME_KEY", ""),
        help="目标运行时标识（默认读取 EVOLVE_RUNTIME_KEY）。",
    )
    parser.add_argument(
        "--workspace-root",
        default=os.environ.get("EVOLVE_WORKSPACE_ROOT", ""),
        help="隔离工作空间根目录（默认读取 EVOLVE_WORKSPACE_ROOT）。",
    )
    parser.add_argument(
        "--trace-api-url",
        default=os.environ.get("EVOLVE_TRACE_API_URL", ""),
        help="内部只读 Trace API 基地址（默认强制 https://，或读取 EVOLVE_TRACE_API_URL）。",
    )
    parser.add_argument(
        "--report-api-url",
        default=os.environ.get("EVOLVE_REPORT_API_URL", ""),
        help="内部阶段上报 API 基地址（默认强制 https://，或读取 EVOLVE_REPORT_API_URL）。",
    )
    parser.add_argument(
        "--checkpoint-id",
        default=os.environ.get("EVOLVE_CHECKPOINT_ID", ""),
        help="可选目标 Checkpoint ID（将执行严格安全正则校验）。",
    )
    parser.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help="仅限受控内网调试时显式允许非回环 http:// 地址。",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="仅执行配置、URL 安全策略与 git 环境预检后退出。",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """最小可运行 CLI 入口：校验关键参数、URL 安全策略与本地 git 依赖。"""
    parser = build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        runtime_key = validate_runtime_key(args.runtime_key)
        if not str(args.workspace_root).strip():
            raise ValueError("必须提供 --workspace-root 或 EVOLVE_WORKSPACE_ROOT")
        if args.checkpoint_id:
            validate_checkpoint_id(args.checkpoint_id)
        if args.trace_api_url:
            validate_internal_base_url(args.trace_api_url, allow_insecure_http=args.allow_insecure_http)
        if args.report_api_url:
            validate_internal_base_url(args.report_api_url, allow_insecure_http=args.allow_insecure_http)
        ws = EpochGitWorkspace(args.workspace_root, runtime_key)
        ws.preflight()
    except ValueError as exc:
        print(f"[agent-evolve] 参数校验失败: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"[agent-evolve] 环境预检失败: {exc}", file=sys.stderr)
        return 3

    if args.check_config:
        print(f"[agent-evolve] 配置预检通过: runtime_key={runtime_key}")
        return 0

    print(
        "[agent-evolve] 宿主入口未注入 EvolveTarget/ProposalGenerator；"
        "请在业务宿主差分镜像中覆盖 CMD，或先使用 --check-config 执行预检。",
        file=sys.stderr,
    )
    return 1


__all__ = [
    "EvolveStage",
    "EvolveStageEvent",
    "EvolveWorker",
    "RestStageReporter",
    "StageReporter",
    "WorkerRunOutcome",
    "build_cli_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
