"""EvolveWorker 通用装配外壳与 CLI 退出码契约（严守 C101 / C98）。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Literal, Protocol, runtime_checkable

from tidaltolabs.agent_core.checkpoint import validate_runtime_key
from tidaltolabs.agent_llm import BudgetExceededError, EvolveBudgetGuard

from tidaltolabs.agent_evolve.archive import ArchiveStorePort
from tidaltolabs.agent_evolve.control_plane import (
    CheckpointPublisher,
    ReviewFeedbackSyncer,
    ReviewSyncStatePort,
)
from tidaltolabs.agent_evolve.engine import EvolveConfig, EvolveEngine, ProposalGenerator
from tidaltolabs.agent_evolve.env_config import (
    EvolveEnvSettings,
    ForbiddenEnvironmentError,
    load_evolve_env_config,
)
from tidaltolabs.agent_evolve.epoch_git import EpochWorkspacePort
from tidaltolabs.agent_evolve.library import ExperienceLibraryPort
from tidaltolabs.agent_evolve.llm_router import EvolveLlmRouter, ProbeLlmSlotConfig, StrongLlmSlotConfig
from tidaltolabs.agent_evolve.state_store import EvolveStateConflictError
from tidaltolabs.agent_evolve.target import EvolveTarget, validate_tenant_scope
from tidaltolabs.agent_evolve.trace_pool import (
    ThreeSetSplitResult,
    TracePoolPort,
    TraceSourcePort,
    collect_with_backfill,
    split_three_sets,
)
from tidaltolabs.agent_evolve.trace_source import TraceCursorStore
from tidaltolabs.agent_evolve.worker import EvolveWorker, StageReporter

EXIT_OK = 0
EXIT_RUN_FAILED = 1
EXIT_CONFIG_OR_ENV_ERROR = 2
EXIT_STATE_CONFLICT = 3
EXIT_BUDGET_EXCEEDED = 4


@dataclass(frozen=True, kw_only=True)
class HostStoragePorts:
    """宿主显式注入的存储窄端口集合（严禁隐含本地落盘默认）。"""

    cursor_store: TraceCursorStore
    pool_store: TracePoolPort
    library: ExperienceLibraryPort
    workspace: EpochWorkspacePort
    archive_store: ArchiveStorePort | None = None
    review_sync_state: ReviewSyncStatePort | None = None


@dataclass(frozen=True, kw_only=True)
class HostControlPlanePorts:
    """宿主可选注入的双向控制面端口集合。"""

    checkpoint_publisher: CheckpointPublisher | None = None
    review_feedback_syncer: ReviewFeedbackSyncer | None = None
    reporter: StageReporter | None = None


@runtime_checkable
class HostEvolveAdapter(Protocol):
    """业务宿主接入 `EvolveWorkerApp` 的 6 大薄扩展契约（存储端口显式注入）。"""

    @property
    def runtime_key(self) -> str: ...

    def build_storage_ports(self, settings: EvolveEnvSettings) -> HostStoragePorts: ...

    def build_trace_source(
        self,
        settings: EvolveEnvSettings,
        cursor_store: TraceCursorStore,
    ) -> TraceSourcePort: ...

    def build_target(
        self,
        settings: EvolveEnvSettings,
        *,
        split: ThreeSetSplitResult,
        llm_router: EvolveLlmRouter,
    ) -> EvolveTarget: ...

    def build_proposal_generator(
        self,
        settings: EvolveEnvSettings,
        *,
        llm_router: EvolveLlmRouter,
    ) -> ProposalGenerator: ...

    def build_control_plane(
        self,
        settings: EvolveEnvSettings,
        *,
        storage: HostStoragePorts,
    ) -> HostControlPlanePorts: ...


def _default_checkpoint_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"ckpt-{stamp}"


def _build_default_llm_router(
    settings: EvolveEnvSettings,
    budget_guard: EvolveBudgetGuard,
) -> EvolveLlmRouter:
    strong_cfg: StrongLlmSlotConfig | None = None
    probe_cfg: ProbeLlmSlotConfig | None = None
    if settings.strong_llm_base_url and settings.strong_llm_model:
        strong_cfg = StrongLlmSlotConfig(
            base_url=settings.strong_llm_base_url,
            model=settings.strong_llm_model,
            api_key=settings.strong_llm_api_key,
            allow_insecure_http=settings.allow_insecure_http,
            max_tokens=settings.strong_llm_max_tokens,
            diagnoser_max_tokens=settings.diagnoser_max_tokens,
            proposer_max_tokens=settings.proposer_max_tokens,
            judge_max_tokens=settings.judge_max_tokens,
        )
    if settings.probe_llm_base_url and settings.probe_llm_model:
        probe_cfg = ProbeLlmSlotConfig(
            base_url=settings.probe_llm_base_url,
            model=settings.probe_llm_model,
            api_key=settings.probe_llm_api_key,
            allow_insecure_http=settings.allow_insecure_http,
            max_tokens=settings.probe_max_tokens,
            temperature=settings.probe_temperature,
            top_p=settings.probe_top_p,
        )
    return EvolveLlmRouter(
        strong_config=strong_cfg,
        probe_config=probe_cfg,
        budget_guard=budget_guard,
    )


class EvolveWorkerApp:
    """存储无关的 Harness² 离线演进 Worker 装配应用（默认 `multipart` 上传）。"""

    def __init__(
        self,
        host_adapter: HostEvolveAdapter,
        *,
        default_upload_mode: Literal["base64", "multipart"] = "multipart",
        extra_forbidden_env_keys: Sequence[str] = (),
        allowed_env_keys: Sequence[str] = (),
        evolve_config: EvolveConfig | None = None,
        llm_router_factory: Any | None = None,
    ) -> None:
        if default_upload_mode not in ("base64", "multipart"):
            raise ValueError(f"default_upload_mode 非法: {default_upload_mode!r}")
        self.host_adapter = host_adapter
        self.default_upload_mode: Literal["base64", "multipart"] = default_upload_mode
        self.extra_forbidden_env_keys = tuple(extra_forbidden_env_keys)
        self.allowed_env_keys = tuple(allowed_env_keys)
        self._evolve_config = evolve_config
        self._llm_router_factory = llm_router_factory

    def load_settings(
        self,
        *,
        environ: Mapping[str, str] | None = None,
        runtime_key: str | None = None,
        tenant_scope: str | None = None,
        sample_per_set: int | None = None,
        max_cases: int | None = None,
    ) -> EvolveEnvSettings:
        """执行最小权限环境校验并合并 CLI 覆盖项。"""
        base = load_evolve_env_config(
            environ=environ,
            extra_forbidden_keys=self.extra_forbidden_env_keys,
            allowed_keys=self.allowed_env_keys,
        )
        eff_rk = validate_runtime_key(runtime_key or base.runtime_key or self.host_adapter.runtime_key)
        eff_scope = validate_tenant_scope(tenant_scope or base.tenant_scope)
        env_upload_explicit = (os.environ if environ is None else environ).get("EVOLVE_UPLOAD_MODE", "").strip()
        eff_upload = base.upload_mode if env_upload_explicit else self.default_upload_mode
        return replace(
            base,
            runtime_key=eff_rk,
            tenant_scope=eff_scope,
            sample_per_set=base.sample_per_set if sample_per_set is None else sample_per_set,
            max_cases=base.max_cases if max_cases is None else max_cases,
            upload_mode=eff_upload,
        )

    async def run(
        self,
        *,
        settings: EvolveEnvSettings,
        force_run: bool = False,
        evolve_run_id: str | None = None,
        checkpoint_id: str | None = None,
    ) -> dict[str, Any]:
        """执行完整采集、三集切分、对比演进与收口，返回带标准退出码的报告字典。"""
        storage = self.host_adapter.build_storage_ports(settings)
        control_plane = self.host_adapter.build_control_plane(settings, storage=storage)
        trace_source = self.host_adapter.build_trace_source(settings, storage.cursor_store)

        if control_plane.review_feedback_syncer is not None:
            await control_plane.review_feedback_syncer.sync()

        decision = await collect_with_backfill(
            trace_source,
            storage.pool_store,
            min_new_cases=0 if force_run else settings.min_new_cases,
            min_pool_size=settings.min_pool_size,
            max_cases=settings.max_cases,
            persist_cursor=True,
        )
        if decision.should_skip and not force_run:
            return {
                "status": "skipped",
                "exit_code": EXIT_OK,
                "runtime_key": settings.runtime_key,
                "tenant_scope": settings.tenant_scope,
                "skipped": True,
                "reason": decision.reason,
                "new_case_count": decision.new_case_count,
                "pool_size": len(decision.pool_cases),
            }

        split = split_three_sets(
            decision.pool_cases,
            salt=f"{settings.runtime_key}:{settings.tenant_scope}",
            sample_per_set=settings.sample_per_set,
            min_holdout_samples=min(settings.sample_per_set, len(decision.pool_cases)),
        )
        if not split.diag:
            return {
                "status": "skipped",
                "exit_code": EXIT_OK,
                "runtime_key": settings.runtime_key,
                "tenant_scope": settings.tenant_scope,
                "skipped": True,
                "reason": "diag_split_empty: 小样本池切分后 diag 为空，已跳过以避免三集数据泄漏。",
                "new_case_count": decision.new_case_count,
                "pool_size": len(decision.pool_cases),
            }
        budget_guard = EvolveBudgetGuard(
            max_tokens=settings.max_tokens,
            max_usd=settings.max_usd,
            max_calls=settings.max_calls,
        )
        llm_router = (
            self._llm_router_factory(settings, budget_guard)
            if self._llm_router_factory is not None
            else _build_default_llm_router(settings, budget_guard)
        )
        target = self.host_adapter.build_target(settings, split=split, llm_router=llm_router)
        generator = self.host_adapter.build_proposal_generator(settings, llm_router=llm_router)

        cfg = self._evolve_config or EvolveConfig(
            max_tokens=settings.max_tokens,
            max_usd=settings.max_usd,
            max_calls=settings.max_calls,
            tenant_scope=settings.tenant_scope,
            archive_store=storage.archive_store,
        )
        if cfg.archive_store is None and storage.archive_store is not None:
            cfg = replace(cfg, archive_store=storage.archive_store)

        engine = EvolveEngine(
            target,
            storage.workspace,
            storage.library,
            generator,
            config=cfg,
        )
        worker = EvolveWorker(
            engine,
            reporter=control_plane.reporter,
            tenant_scope=settings.tenant_scope,
            checkpoint_publisher=control_plane.checkpoint_publisher,
            review_feedback_syncer=None,
        )
        eff_ckpt_id = checkpoint_id or settings.checkpoint_id or _default_checkpoint_id()
        eff_run_id = evolve_run_id or f"run-{eff_ckpt_id}"
        outcome = await worker.run(
            evolve_run_id=eff_run_id,
            checkpoint_id=eff_ckpt_id,
            cases=split.diag,
            budget_guard=budget_guard,
        )
        if outcome.budget_exceeded:
            exit_code = EXIT_BUDGET_EXCEEDED
            status = "budget_exceeded"
        elif outcome.state_conflict:
            exit_code = EXIT_STATE_CONFLICT
            status = "state_conflict"
        elif outcome.final_stage == "failed":
            exit_code = EXIT_RUN_FAILED
            status = "failed"
        else:
            exit_code = EXIT_OK
            status = "ok"
        return {
            "status": status,
            "exit_code": exit_code,
            "runtime_key": settings.runtime_key,
            "tenant_scope": settings.tenant_scope,
            "evolve_run_id": eff_run_id,
            "checkpoint_id": outcome.result.checkpoint_id if outcome.result is not None else None,
            "decision": outcome.result.decision if outcome.result is not None else None,
            "final_stage": outcome.final_stage,
            "skipped": False,
            "budget_exceeded": outcome.budget_exceeded,
            "state_conflict": outcome.state_conflict,
            "error_message": outcome.error_message,
            "usage_summary": llm_router.total_usage_summary(),
        }


def build_worker_app_cli_parser() -> argparse.ArgumentParser:
    """构建标准 `run_evolve_worker_cli` 参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="evolve-worker",
        description="TidaltoLabs Harness² 存储无关 EvolveWorker CLI",
    )
    parser.add_argument("--check-config", action="store_true", help="仅校验环境变量、安全策略与配置后退出。")
    parser.add_argument("--force-run", action="store_true", help="忽略零增量跳过阈值强制运行演进。")
    parser.add_argument("--sample-per-set", type=int, default=None, help="每集样本数上限。")
    parser.add_argument("--max-cases", type=int, default=None, help="单轮最大拉取样本数。")
    parser.add_argument("--runtime-key", default=None, help="覆写运行时标识。")
    parser.add_argument("--tenant-scope", default=None, help="覆写租户域标识。")
    parser.add_argument("--json-report", action="store_true", help="以 JSON 格式输出终态执行摘要。")
    return parser


def _emit_report(report: Mapping[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(dict(report), ensure_ascii=False, sort_keys=True))
    else:
        stream = sys.stdout if report.get("exit_code") == EXIT_OK else sys.stderr
        print(
            f"[evolve-worker] status={report.get('status')} exit_code={report.get('exit_code')} "
            f"decision={report.get('decision')} error={report.get('error_message') or ''}".strip(),
            file=stream,
        )


def run_evolve_worker_cli(
    host_adapter: HostEvolveAdapter,
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    extra_forbidden_env_keys: Sequence[str] = (),
    allowed_env_keys: Sequence[str] = (),
    default_upload_mode: Literal["base64", "multipart"] = "multipart",
    evolve_config: EvolveConfig | None = None,
    llm_router_factory: Any | None = None,
) -> int:
    """运行通用 EvolveWorker CLI 并返回语义化退出码（0/1/2/3/4）。"""
    parser = build_worker_app_cli_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return EXIT_CONFIG_OR_ENV_ERROR if exc.code not in (0, None) else EXIT_OK

    app = EvolveWorkerApp(
        host_adapter,
        default_upload_mode=default_upload_mode,
        extra_forbidden_env_keys=extra_forbidden_env_keys,
        allowed_env_keys=allowed_env_keys,
        evolve_config=evolve_config,
        llm_router_factory=llm_router_factory,
    )
    try:
        settings = app.load_settings(
            environ=environ,
            runtime_key=args.runtime_key,
            tenant_scope=args.tenant_scope,
            sample_per_set=args.sample_per_set,
            max_cases=args.max_cases,
        )
    except (ForbiddenEnvironmentError, ValueError) as exc:
        _emit_report(
            {"status": "config_error", "exit_code": EXIT_CONFIG_OR_ENV_ERROR, "error_message": str(exc)},
            as_json=args.json_report,
        )
        return EXIT_CONFIG_OR_ENV_ERROR

    if args.check_config:
        _emit_report(
            {
                "status": "ok",
                "exit_code": EXIT_OK,
                "check_config": True,
                "runtime_key": settings.runtime_key,
                "tenant_scope": settings.tenant_scope,
                "upload_mode": settings.upload_mode,
            },
            as_json=args.json_report,
        )
        return EXIT_OK

    try:
        report = asyncio.run(app.run(settings=settings, force_run=bool(args.force_run)))
    except EvolveStateConflictError as exc:
        _emit_report(
            {"status": "state_conflict", "exit_code": EXIT_STATE_CONFLICT, "error_message": str(exc)},
            as_json=args.json_report,
        )
        return EXIT_STATE_CONFLICT
    except BudgetExceededError as exc:
        _emit_report(
            {"status": "budget_exceeded", "exit_code": EXIT_BUDGET_EXCEEDED, "error_message": str(exc)},
            as_json=args.json_report,
        )
        return EXIT_BUDGET_EXCEEDED
    except (ForbiddenEnvironmentError, ValueError) as exc:
        _emit_report(
            {"status": "config_error", "exit_code": EXIT_CONFIG_OR_ENV_ERROR, "error_message": str(exc)},
            as_json=args.json_report,
        )
        return EXIT_CONFIG_OR_ENV_ERROR
    except Exception as exc:
        _emit_report(
            {"status": "failed", "exit_code": EXIT_RUN_FAILED, "error_message": str(exc)},
            as_json=args.json_report,
        )
        return EXIT_RUN_FAILED

    _emit_report(report, as_json=args.json_report)
    return int(report["exit_code"])


__all__ = [
    "EXIT_BUDGET_EXCEEDED",
    "EXIT_CONFIG_OR_ENV_ERROR",
    "EXIT_OK",
    "EXIT_RUN_FAILED",
    "EXIT_STATE_CONFLICT",
    "EvolveWorkerApp",
    "HostControlPlanePorts",
    "HostEvolveAdapter",
    "HostStoragePorts",
    "build_worker_app_cli_parser",
    "run_evolve_worker_cli",
]
