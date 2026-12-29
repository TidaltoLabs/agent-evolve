"""独立后台 EvolveWorker 执行入口与阶段可观测上报（含预算熔断 `budget_exceeded`）。"""

from __future__ import annotations

import argparse
import inspect
import os
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

import httpx
from tidaltolabs.agent_core.checkpoint import validate_checkpoint_id, validate_runtime_key
from tidaltolabs.agent_llm import BudgetExceededError, EvolveBudgetGuard

from tidaltolabs.agent_evolve.engine import EvolveEngine, EvolveResult
from tidaltolabs.agent_evolve.epoch_git import EpochGitWorkspace
from tidaltolabs.agent_evolve.target import TraceCase
from tidaltolabs.agent_evolve.trace_source import (
    assert_same_origin,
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
    """后台演进任务单次阶段上报事件。"""

    evolve_run_id: str
    runtime_key: str
    stage: EvolveStage
    tokens_used: int = 0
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
            "stage": self.stage,
            "tokens_used": self.tokens_used,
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
    events: tuple[EvolveStageEvent, ...] = ()


class RestStageReporter:
    """通过受 Bearer 鉴权的内部 REST 端点上报演进阶段。"""

    def __init__(
        self,
        *,
        base_url: str,
        auth_token: str,
        endpoint_path: str = "/internal/evolve/runs",
        allow_insecure_http: bool = False,
        timeout_sec: float = 10.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_origin = validate_internal_base_url(base_url, allow_insecure_http=allow_insecure_http)
        self.base_url = base_url
        self.auth_token = auth_token
        self.endpoint_path = validate_endpoint_path(endpoint_path)
        self.allow_insecure_http = allow_insecure_http
        self.timeout_sec = timeout_sec
        self._client = client

    def __repr__(self) -> str:
        return (
            f"RestStageReporter(base_url={self.base_url!r}, "
            f"endpoint_path={self.endpoint_path!r}, allow_insecure_http={self.allow_insecure_http!r})"
        )

    async def __call__(self, event: EvolveStageEvent) -> None:
        headers = {
            "Authorization": f"Bearer {self.auth_token}",
            "Content-Type": "application/json",
        }
        if self._client is not None:
            req = self._client.build_request("POST", self.endpoint_path, json=event.to_dict(), headers=headers)
            assert_same_origin(self._base_origin, req.url)
            resp = await self._client.send(req)
            resp.raise_for_status()
            return
        async with httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout_sec) as client:
            req = client.build_request("POST", self.endpoint_path, json=event.to_dict(), headers=headers)
            assert_same_origin(self._base_origin, req.url)
            resp = await client.send(req)
            resp.raise_for_status()


class EvolveWorker:
    """独立进程后台演进 Worker：驱动 `EvolveEngine`、捕获预算熔断并上报阶段状态。"""

    def __init__(
        self,
        engine: EvolveEngine,
        *,
        reporter: StageReporter | None = None,
    ) -> None:
        self.engine = engine
        self._reporter = reporter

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
    ) -> WorkerRunOutcome:
        """执行单次后台演进任务并保证异常与预算熔断终态可观测。"""
        clean_checkpoint_id = validate_checkpoint_id(checkpoint_id)
        runtime_key = self.engine.target.runtime_key
        cfg = self.engine.config
        budget = budget_guard or EvolveBudgetGuard(
            max_tokens=cfg.max_tokens,
            max_usd=cfg.max_usd,
            max_calls=cfg.max_calls,
        )
        events: list[EvolveStageEvent] = []

        await self._emit(
            events,
            EvolveStageEvent(
                evolve_run_id=evolve_run_id,
                runtime_key=runtime_key,
                stage="collecting",
                metadata={"case_count": len(cases)},
            ),
        )
        await self._emit(
            events,
            EvolveStageEvent(
                evolve_run_id=evolve_run_id,
                runtime_key=runtime_key,
                stage="probing",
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
                    evolve_run_id=evolve_run_id,
                    runtime_key=runtime_key,
                    stage="budget_exceeded",
                    tokens_used=snap.tokens_used,
                    cost_usd=snap.cost_usd,
                    calls_used=snap.calls_used,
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
            await self._emit(
                events,
                EvolveStageEvent(
                    evolve_run_id=evolve_run_id,
                    runtime_key=runtime_key,
                    stage="failed",
                    tokens_used=snap.tokens_used,
                    cost_usd=snap.cost_usd,
                    calls_used=snap.calls_used,
                    error_message=str(exc),
                ),
            )
            return WorkerRunOutcome(
                evolve_run_id=evolve_run_id,
                final_stage="failed",
                result=None,
                error_message=str(exc),
                budget_exceeded=False,
                events=tuple(events),
            )

        snap = result.budget_snapshot
        final_stage: EvolveStage = (
            "awaiting_review" if result.decision == "PROMOTE_CANDIDATE" else "rejected"
        )
        await self._emit(
            events,
            EvolveStageEvent(
                evolve_run_id=evolve_run_id,
                runtime_key=runtime_key,
                stage=final_stage,
                tokens_used=snap.tokens_used,
                cost_usd=snap.cost_usd,
                calls_used=snap.calls_used,
                checkpoint_id=result.checkpoint_id,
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
